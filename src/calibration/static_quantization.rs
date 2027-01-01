//! Static INT8 activation quantization for selected Conv layers.

use super::methods::{ActivationType, CalibrationMethod};
use super::{inference::Source, output_error::Reference, ActivationEstimator, CalibrationDataset};
use crate::errors::Result;
use crate::onnx_utils::Activations;
use crate::{OnnxModel, QdqWeightInput, QuantConfig, QuantizeError, Quantizer};
use std::collections::{HashMap, HashSet};

/// Methods to compare when none is configured. On 19 pretrained CNNs, clipping more than the last
/// one only helped two models, which were unusable with every method.
const CANDIDATES: [CalibrationMethod; 3] = [
    CalibrationMethod::MinMax,
    CalibrationMethod::Percentile(99.999),
    CalibrationMethod::Percentile(99.99),
];

/// Output error above which the user is warned. With the chosen method, 16 of the same 19 CNNs had
/// up to 0.2 and lost at most 1.5 points of top-1 accuracy. The others lost 4.5 points at 0.46, 66
/// at 0.79 and 26 at 0.82.
const HIGH_OUTPUT_ERROR: f64 = 0.3;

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

/// What [`quantize_static_with_report`] chose and measured.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CalibrationReport {
    /// Activation range method of the saved model.
    pub method: CalibrationMethod,
    /// Every method that was compared, with the relative difference between its outputs and
    /// those of the FP32 model on the calibration samples (0.05 is 5%).
    ///
    /// A method whose model fails is left out. Empty if [`QuantConfig::calibration_method`] is
    /// set, because nothing is compared then, or if the outputs cannot be compared.
    pub output_errors: Vec<(CalibrationMethod, f64)>,
}

/// Quantize selected Conv weights and their input/output activation edges.
///
/// Requires an inline FP32 model with one NCHW input and representative finite FP32
/// calibration samples. The batch size must be 1 or open. Other input sizes may be open too:
/// calibration uses those of the samples, and the saved model keeps them open. Models at opset 7
/// to 12 are converted to opset 13. Only 8-bit quantization is supported: INT8 weights and UINT8
/// activations. Use [`quantize_static_with_options`] for INT8 activations. Other operators stay
/// floating point. Exclusions and minimum element counts apply to Conv weights; a shared
/// activation can still carry the quantized output of a selected upstream Conv.
///
/// Unless `config.calibration_method` is set, several activation range methods are compared
/// and the one whose outputs are closest to the FP32 model is used. Call
/// [`quantize_static_with_report`] to see the result.
///
/// A ReLU, ReLU6 or other Clip whose output is quantized next is removed if quantization cuts off
/// the same values. Operators that share the input of a selected Conv read its quantized value if
/// that lets them, or the operator before them, run on integers, and the FP32 value otherwise. The
/// output of a MaxPool between quantized tensors gets the range of its input.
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
    config: QuantConfig,
    options: StaticQuantizationOptions,
) -> Result<()> {
    quantize_static_with_report(input_path, output_path, dataset, config, options).map(|_| ())
}

/// [`quantize_static_with_options`] that also returns the activation range method it used and
/// how close the compared methods came to the FP32 model.
pub fn quantize_static_with_report(
    input_path: &str,
    output_path: &str,
    dataset: &CalibrationDataset,
    mut config: QuantConfig,
    options: StaticQuantizationOptions,
) -> Result<CalibrationReport> {
    // ONNX Runtime's integer Conv rejects per-channel weights whose zero points differ,
    // so the saved model would not run.
    config.symmetric |= config.per_channel;
    let mut model = OnnxModel::load(input_path)?;
    check_samples(dataset, &model.calibration_input_sizes()?)?;
    // Validate method values even when callers construct the enum directly.
    let configured = config.calibration_method;
    if let Some(method) = configured {
        let _: CalibrationMethod = method.to_string().parse()?;
    }
    let converted = model.convert_for_calibration()?;
    let (weights, _) = model.calibration_plan(&config)?;
    // Merging keeps the names and values of all remaining tensors, so the statistics of the
    // unmerged model apply. A tensor that lost its ReLU gets its values back when it is quantized.
    let mut source = Source::file(input_path, Some([&[1], &dataset.shape[..]].concat()));
    source.converted = converted.then(|| model.encode());
    let selected = weights.into_iter().map(|w| w.name).collect();
    if options.fold_batch_norm && config.per_channel {
        model.fold_batch_norm(&selected);
    }
    let rectified = model.remove_redundant_relus(&selected);
    let (weights, edges) = model.calibration_plan(&config)?;
    let pooled = model.pooled_tensors(&edges, &rectified);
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
    let mut estimator = ActivationEstimator::for_tensors(model, &source, &edges)?;
    estimator.calibrate_quiet(dataset)?;
    let stats = estimator
        .get_layer_stats()
        .into_iter()
        .map(|(k, v)| (k, v.clone()))
        .collect();
    let mut model = estimator.into_model();
    let mut activations = Activations {
        stats: &stats,
        method: configured.unwrap_or_default(),
        kind: options.activation_type,
        rectified,
        pooled,
        share: true,
    };
    let mut output_errors = Vec::new();
    if configured.is_none() {
        match compare_methods(&model, &weights, &mut activations, &source, dataset) {
            Ok(errors) => output_errors = errors,
            Err(e) => log::warn!(
                "cannot choose the calibration method automatically, using {}: {e}",
                CalibrationMethod::default()
            ),
        }
        let best = output_errors.iter().min_by(|a, b| a.1.total_cmp(&b.1));
        // Without a comparison, the default method is used.
        activations.method = best.map_or_else(CalibrationMethod::default, |(method, _)| *method);
        if let Some((_, error)) = best.filter(|(_, error)| *error > HIGH_OUTPUT_ERROR) {
            log::warn!(
                "the outputs of the quantized model differ by {:.0}% from the FP32 model, so it \
                 may have lost much accuracy",
                100.0 * error
            );
        }
    }
    model.save_calibrated(&weights, &activations, output_path)?;
    Ok(CalibrationReport {
        method: activations.method,
        output_errors,
    })
}

/// Refuse samples that do not have the sizes of the model input. `None` stands for an open size.
fn check_samples(dataset: &CalibrationDataset, sizes: &[Option<usize>]) -> Result<()> {
    let shape = &dataset.shape;
    let elements = shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d));
    let fits = |(actual, size): (&usize, &Option<usize>)| size.is_none_or(|s| s == *actual);
    if shape.len() == sizes.len()
        && shape.iter().zip(sizes).all(fits)
        && !dataset.is_empty()
        && dataset
            .samples
            .iter()
            .all(|s| Some(s.len()) == elements && s.iter().all(|v| v.is_finite()))
    {
        return Ok(());
    }
    let sizes = sizes
        .iter()
        .map(|s| s.map_or("any".into(), |s| s.to_string()));
    Err(QuantizeError::Calibration {
        reason: format!(
            "expected nonempty finite FP32 calibration samples with shape [{}]",
            sizes.collect::<Vec<_>>().join(", ")
        ),
    })
}

/// Output error of each candidate method. Leaves the last one set in `activations`.
///
/// A method whose model fails is left out with a warning. Returns an error if none remains.
fn compare_methods(
    model: &OnnxModel,
    weights: &[QdqWeightInput],
    activations: &mut Activations,
    source: &Source,
    dataset: &CalibrationDataset,
) -> Result<Vec<(CalibrationMethod, f64)>> {
    let reference = Reference::new(source, dataset)?;
    let (mut errors, mut failures) = (Vec::new(), Vec::new());
    for method in CANDIDATES {
        activations.method = method;
        let candidate = model.encode_simulated(weights, activations)?;
        match reference.output_error(candidate) {
            Ok(error) => errors.push((method, error)),
            Err(e) => failures.push((method, e)),
        }
    }
    if errors.is_empty() {
        // Usually, all fail for the same reason.
        return Err(failures.swap_remove(0).1);
    }
    for (method, e) in failures {
        log::warn!("not using {method}: {e}");
    }
    Ok(errors)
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
        .unwrap_or(CalibrationMethod::MinMax);
    let _: CalibrationMethod = method.to_string().parse()?;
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
    let source = Source::file(input_path, None);
    let mut estimator = ActivationEstimator::for_tensors(model, &source, &edges)?;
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
        pooled: HashMap::new(),
        share: false,
    };
    model.save_calibrated_operators(&weights, &activations, output_path, &["MatMul", "Gemm"])
}
