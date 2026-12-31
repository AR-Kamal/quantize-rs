//! Static INT8 activation quantization for selected Conv layers.

use super::{methods::ActivationType, ActivationEstimator, CalibrationDataset};
use crate::errors::Result;
use crate::onnx_utils::Activations;
use crate::{OnnxModel, QuantConfig, QuantizeError, Quantizer};
use std::collections::HashSet;

/// Options for [`quantize_static_with_options`] beyond [`QuantConfig`].
///
/// Construct with `StaticQuantizationOptions::default()` and the `with_*` methods.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct StaticQuantizationOptions {
    /// Integer type of the activation QDQ pairs. Defaults to UINT8.
    pub activation_type: ActivationType,
    /// Merge BatchNormalization into the selected Conv nodes. Defaults to `true`.
    ///
    /// Only applies when [`QuantConfig::per_channel`] is set. Merging scales each weight
    /// channel separately, which can ruin accuracy when all channels share one scale.
    pub fold_batch_norm: bool,
}

impl Default for StaticQuantizationOptions {
    fn default() -> Self {
        Self {
            activation_type: ActivationType::default(),
            fold_batch_norm: true,
        }
    }
}

impl StaticQuantizationOptions {
    /// Set the integer type of quantized activations.
    pub fn with_activation_type(mut self, activation_type: ActivationType) -> Self {
        self.activation_type = activation_type;
        self
    }

    /// Enable or disable merging BatchNormalization into per-channel Conv weights.
    pub fn with_fold_batch_norm(mut self, enabled: bool) -> Self {
        self.fold_batch_norm = enabled;
        self
    }
}

/// Quantize selected Conv weights and their input/output activation edges.
///
/// Requires an inline FP32 model at opset >= 13, one fixed NCHW input with
/// batch 1, and representative finite FP32 calibration samples. Only 8-bit
/// quantization is supported: INT8 weights and UINT8 activations. Use
/// [`quantize_static_with_options`] for INT8 activations. Other operators stay floating point. Exclusions and minimum
/// element counts apply to Conv weights; a shared activation can still carry
/// the quantized output of a selected upstream Conv. Activation ranges use the
/// 99.99th percentile unless `config.calibration_method` is set.
///
/// A ReLU or ReLU6 whose output is quantized next is removed, because quantizing from zero
/// upward cuts off the same values. Operators that share the input of a selected Conv read its
/// quantized value too, except AveragePool and Conv nodes that are not selected.
///
/// `QuantConfig::int8()` uses one scale per weight tensor. `with_per_channel(true)` is
/// recommended and is the default of the CLI and Python calibration: it ran faster on every
/// evaluated model. Per-channel weights are always symmetric, because ONNX Runtime cannot run integer Conv
/// otherwise. With per-channel weights, BatchNormalization that directly follows a selected Conv is
/// merged into it. Weights use their own ranges. Activation parameters are computed from
/// tensor-name-keyed statistics and saved as QuantizeLinear/DequantizeLinear
/// pairs. Input and output tensor names are preserved. Speed depends on the
/// deployment runtime and is not guaranteed.
pub fn quantize_static(
    input_path: &str,
    output_path: &str,
    dataset: &CalibrationDataset,
    config: QuantConfig,
) -> Result<()> {
    quantize_static_with_options(
        input_path,
        output_path,
        dataset,
        config,
        StaticQuantizationOptions::default(),
    )
}

/// [`quantize_static`] with additional [`StaticQuantizationOptions`].
pub fn quantize_static_with_options(
    input_path: &str,
    output_path: &str,
    dataset: &CalibrationDataset,
    mut config: QuantConfig,
    options: StaticQuantizationOptions,
) -> Result<()> {
    // ONNX Runtime's integer Conv rejects per-channel weights whose zero points differ,
    // so the saved model would not run.
    config.symmetric |= config.per_channel;
    let mut model = OnnxModel::load(input_path)?;
    let shape = model.calibration_sample_shape()?;
    let elements = shape
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .ok_or_else(|| QuantizeError::Calibration {
            reason: "sample shape overflows usize".into(),
        })?;
    if dataset.shape != shape
        || dataset.is_empty()
        || dataset
            .samples
            .iter()
            .any(|s| s.len() != elements || s.iter().any(|v| !v.is_finite()))
    {
        return Err(QuantizeError::Calibration {
            reason: format!(
                "expected nonempty finite FP32 calibration samples with shape {shape:?}"
            ),
        });
    }
    // Validate method values even when callers construct the enum directly.
    let method = config.calibration_method.unwrap_or_default();
    let _: super::methods::CalibrationMethod = method.to_string().parse()?;
    let (weights, _) = model.calibration_plan(&config)?;
    let selected = weights.into_iter().map(|w| w.name).collect();
    if options.fold_batch_norm && config.per_channel {
        model.fold_batch_norm(&selected);
    }
    let rectified = model.remove_redundant_relus(&selected);
    let (weights, edges) = model.calibration_plan(&config)?;
    let outputs = Quantizer::new(config).quantize_weights(&weights)?;
    if outputs
        .iter()
        .any(|o| o.qdq.scales.iter().any(|s| !s.is_finite() || *s <= 0.0))
    {
        return Err(QuantizeError::Calibration {
            reason: "weight quantization produced an invalid scale".into(),
        });
    }
    let weights: Vec<_> = outputs.into_iter().map(|o| o.qdq).collect();
    // Inference uses the source file. Merging keeps the names and values of all remaining
    // tensors, so the statistics apply to the merged model. A tensor that lost its ReLU gets
    // its values back when it is quantized.
    let mut estimator = ActivationEstimator::for_tensors(model, input_path, &edges)?;
    estimator.calibrate_quiet(dataset)?;
    let stats = estimator
        .get_layer_stats()
        .into_iter()
        .map(|(k, v)| (k, v.clone()))
        .collect();
    let mut model = estimator.into_model();
    let activations = Activations {
        stats: &stats,
        method,
        kind: options.activation_type,
        rectified,
        share: true,
    };
    model.save_calibrated(&weights, &activations, output_path)
}

/// Experimental activation QDQ for fixed-input MatMul/Gemm feed-forward graphs.
///
/// Requires one fixed FP32 `[1, K]` input and representative dataset samples of
/// shape `[K]` (`[samples, K]` in an NPY file). Only MatMul/Gemm with direct rank-2
/// FP32 weights, Add, Relu and Identity are accepted. Gemm supports both transpose
/// flags but requires alpha=beta=1 and an optional constant FP32 `[N]` bias.
///
/// Configure symmetric per-channel INT8 weights. Activations use scalar asymmetric
/// INT8 ranges from real tract inference; weights retain independent ranges.
/// Exclusions/minimum size select matrix weights; shared activation edges can
/// still affect excluded consumers. Output names and unselected tensors survive.
/// Token inputs, dynamic/batched inputs, indirect weights and Transformer
/// calibration are outside this prototype. Integer fusion depends on the runtime.
pub fn quantize_static_matrix(
    input_path: &str,
    output_path: &str,
    dataset: &CalibrationDataset,
    config: QuantConfig,
) -> Result<()> {
    let model = OnnxModel::load(input_path)?;
    let shape = model.matrix_calibration_sample_shape()?;
    if dataset.shape != shape
        || dataset.is_empty()
        || dataset
            .samples
            .iter()
            .any(|s| s.len() != shape[0] || s.iter().any(|v| !v.is_finite()))
    {
        return Err(QuantizeError::Calibration {
            reason: format!(
                "expected nonempty finite FP32 matrix calibration samples with shape {shape:?}"
            ),
        });
    }
    // Other defaults have not been evaluated for matrix graphs.
    let method = config
        .calibration_method
        .unwrap_or(super::methods::CalibrationMethod::MinMax);
    let _: super::methods::CalibrationMethod = method.to_string().parse()?;
    let (weights, edges) = model.matrix_calibration_plan(&config)?;
    let outputs = Quantizer::new(config).quantize_selected_weights(&weights)?;
    if outputs
        .iter()
        .any(|o| o.qdq.scales.iter().any(|s| !s.is_finite() || *s <= 0.0))
    {
        return Err(QuantizeError::Calibration {
            reason: "matrix weight quantization produced an invalid scale".into(),
        });
    }
    let weights: Vec<_> = outputs.into_iter().map(|o| o.qdq).collect();
    let mut estimator = ActivationEstimator::for_tensors(model, input_path, &edges)?;
    estimator.calibrate_quiet(dataset)?;
    let stats = estimator
        .get_layer_stats()
        .into_iter()
        .map(|(k, v)| (k, v.clone()))
        .collect();
    let mut model = estimator.into_model();
    // Unsigned activations, shared quantized inputs and removing ReLUs have not been evaluated
    // for matrix graphs.
    let activations = Activations {
        stats: &stats,
        method,
        kind: ActivationType::Int8,
        rectified: HashSet::new(),
        share: false,
    };
    model.save_calibrated_operators(&weights, &activations, output_path, &["MatMul", "Gemm"])
}
