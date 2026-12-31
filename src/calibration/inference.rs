// src/calibration/inference.rs
//! Real activation-based calibration using tract inference.
//!
//! Statistics are keyed by original ONNX tensor names, including input edges.
//! Use `quantize_static` to apply these ranges to activation QDQ pairs.
//! Weight ranges must always be computed from the weights themselves.

use crate::errors::{QuantizeError, Result};
use std::collections::{HashMap, HashSet};
use tract_onnx::pb;
use tract_onnx::prelude::*;

use crate::calibration::stats::ActivationStats;
use crate::calibration::CalibrationDataset;
use crate::onnx_utils::OnnxModel;

/// Newest opset that tract 0.21 is tested with.
const TRACT_OPSET: i64 = 18;

// ===========================================================================
// Public API
// ===========================================================================

/// Runs calibration samples through a model and collects activation statistics.
///
/// Usage:
/// ```ignore
/// let model = OnnxModel::load("model.onnx")?;
/// let mut estimator = ActivationEstimator::new(model, "model.onnx")?;
/// let dataset = CalibrationDataset::from_numpy("samples.npy")?;
/// estimator.calibrate(&dataset)?;
/// let stats = estimator.get_layer_stats();  // HashMap<tensor_name, &ActivationStats>
/// ```
pub struct ActivationEstimator {
    /// Original ONNX model (preserved for later use in quantization)
    model: OnnxModel,
    /// tract runnable model with all intermediate outputs exposed
    #[allow(clippy::type_complexity)]
    tract_model: SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>,
    /// Collected activation stats per ONNX tensor
    layer_stats: HashMap<String, ActivationStats>,
    /// Mapping from tract output index → layer name
    output_names: Vec<String>,
    /// Static quantization must not discard non-finite or non-FP32 activations.
    strict: bool,
}

impl std::fmt::Debug for ActivationEstimator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActivationEstimator")
            .field("model", &self.model)
            .field("layer_stats_count", &self.layer_stats.len())
            .field("output_names_count", &self.output_names.len())
            .finish()
    }
}

impl ActivationEstimator {
    /// Load model and prepare for calibration.
    ///
    /// This:
    ///   1. Reloads the ONNX file with tract (we need the filepath)
    ///   2. Exposes all layer outputs as model outputs
    ///   3. Optimizes the graph
    ///   4. Creates a runnable plan
    ///
    /// **Important:** The `model` parameter must have been loaded from a file
    /// on disk. We re-parse that file with tract. If the model was constructed
    /// programmatically or the file no longer exists, this will fail.
    pub fn from_path(model: OnnxModel, onnx_path: &str) -> Result<Self> {
        Self::prepare(model, &Source::file(onnx_path, None), None)
    }

    pub(super) fn for_tensors(model: OnnxModel, source: &Source, names: &[String]) -> Result<Self> {
        Self::prepare(model, source, Some(names))
    }

    fn prepare(model: OnnxModel, source: &Source, names: Option<&[String]>) -> Result<Self> {
        let opset = model.info().opset_version;
        if opset > TRACT_OPSET {
            log::warn!(
                "the model uses opset {opset}, but tract, which runs it for calibration, is only \
                 tested up to opset {TRACT_OPSET}. Compare the accuracy of the result with the \
                 original model"
            );
        }
        // --- Load with tract ---
        let mut tract_model = source.load().map_err(|e| QuantizeError::Calibration {
            reason: format!("tract failed to load ONNX model '{}': {e:#}", source.path),
        })?;

        // tract labels computational outputs but names sources by ONNX input
        // name. Give those input outlets explicit labels as well.
        for outlet in tract_model.inputs.clone() {
            let label = tract_model.nodes[outlet.node].name.clone();
            tract_model.set_outlet_label(outlet, label).map_err(|e| {
                QuantizeError::Calibration {
                    reason: format!("failed to label model input: {e:#}"),
                }
            })?;
        }
        // Resolve original ONNX tensor labels BEFORE optimization. Output slots
        // preserve their order across tract optimization, even when nodes fuse.
        let output_names = if let Some(names) = names {
            names.to_vec()
        } else {
            let mut labels: Vec<_> = tract_model.outlet_labels.values().cloned().collect();
            labels.sort();
            labels.dedup();
            labels
        };
        let outlets: Result<Vec<_>> = output_names
            .iter()
            .map(|name| {
                tract_model
                    .outlet_labels
                    .iter()
                    .find(|(_, label)| *label == name)
                    .map(|(outlet, _)| *outlet)
                    .ok_or_else(|| QuantizeError::Calibration {
                        reason: format!("tract could not resolve ONNX tensor '{name}'"),
                    })
            })
            .collect();
        tract_model
            .set_output_outlets(&outlets?)
            .map_err(|e| QuantizeError::Calibration {
                reason: format!("failed to expose activation tensors: {e:#}"),
            })?;
        let optimized_model =
            tract_model
                .into_optimized()
                .map_err(|e| QuantizeError::Calibration {
                    reason: format!("tract optimization failed: {e:#}"),
                })?;
        if optimized_model.outputs.len() != output_names.len() {
            return Err(QuantizeError::Calibration {
                reason: "tract changed the number of requested activation outputs".into(),
            });
        }

        let tract_model =
            optimized_model
                .into_runnable()
                .map_err(|e| QuantizeError::Calibration {
                    reason: format!("tract failed to create runnable plan: {e:#}"),
                })?;

        Ok(Self {
            model,
            tract_model,
            layer_stats: HashMap::new(),
            output_names,
            strict: names.is_some(),
        })
    }

    /// Convenience constructor when you have the model and its path.
    pub fn new(model: OnnxModel, onnx_path: &str) -> Result<Self> {
        Self::from_path(model, onnx_path)
    }

    /// Run calibration samples through the model and collect activation statistics.
    ///
    /// For each sample:
    ///   - Run inference
    ///   - Capture all intermediate tensors
    ///   - Update min/max/histogram for each layer
    ///
    /// Progress is printed every 10 batches.  Library consumers who want
    /// silent calibration (no `println!` on stdout) should call
    /// [`calibrate_quiet`](Self::calibrate_quiet) instead.
    pub fn calibrate(&mut self, dataset: &CalibrationDataset) -> Result<()> {
        self.calibrate_inner(dataset, /* quiet */ false)
    }

    /// Same as [`calibrate`](Self::calibrate) but emits no progress output.
    ///
    /// Useful for library consumers embedding quantize-rs in their own UI
    /// (Python bindings, web services, batch pipelines that already report
    /// progress at a higher level).
    pub fn calibrate_quiet(&mut self, dataset: &CalibrationDataset) -> Result<()> {
        self.calibrate_inner(dataset, /* quiet */ true)
    }

    fn calibrate_inner(&mut self, dataset: &CalibrationDataset, quiet: bool) -> Result<()> {
        if dataset.is_empty() {
            return Err(QuantizeError::Calibration {
                reason: "Calibration dataset is empty".into(),
            });
        }

        if !quiet {
            println!(
                "Running activation-based calibration on {} samples...",
                dataset.len()
            );
        }

        let num_samples = dataset.len();

        for (sample_idx, sample) in dataset.samples.iter().enumerate() {
            self.process_sample(sample, &dataset.shape)?;

            if !quiet
                && ((sample_idx + 1) % (num_samples / 10).max(1) == 0
                    || sample_idx == num_samples - 1)
            {
                println!("  Processed {}/{} samples", sample_idx + 1, num_samples);
            }
        }

        if !quiet {
            println!(
                "✓ Calibration complete: {} layers tracked",
                self.layer_stats.len()
            );
        }
        Ok(())
    }

    /// Process a single calibration sample.
    fn process_sample(&mut self, sample: &[f32], shape: &[usize]) -> Result<()> {
        // --- Prepare input tensor ---
        // tract expects shape [batch, channels, height, width] for images, or
        // [batch, ...] in general. Calibration samples are typically single
        // images without a batch dim, so we prepend batch=1.
        let mut input_shape = vec![1]; // batch size
        input_shape.extend_from_slice(shape);

        let input_tensor =
            tract_core::prelude::Tensor::from_shape(&input_shape, sample).map_err(|e| {
                QuantizeError::Calibration {
                    reason: format!("Failed to create input tensor from calibration sample: {e}"),
                }
            })?;

        // --- Run inference ---
        let outputs = self
            .tract_model
            .run(tvec!(input_tensor.into()))
            .map_err(|e| QuantizeError::Calibration {
                reason: format!("tract inference failed on calibration sample: {e:#}"),
            })?;

        // --- Update statistics for each output ---
        for (output_idx, tvalue) in outputs.iter().enumerate() {
            // Get the layer name for this output
            let layer_name = if output_idx < self.output_names.len() {
                &self.output_names[output_idx]
            } else {
                // Fallback: use index as name if mapping is incomplete
                // (shouldn't happen, but defensive)
                continue;
            };

            // Convert TValue to Tensor
            // into_tensor() consumes, so we clone first
            let tensor = tvalue.clone().into_tensor();

            // Extract f32 data from the tensor
            if self.strict && tensor.to_array_view::<f32>().is_err() {
                return Err(QuantizeError::Calibration {
                    reason: format!("activation '{layer_name}' is not FP32"),
                });
            }
            let data = extract_f32_data(&tensor)?;
            if self.strict && data.iter().any(|v| !v.is_finite()) {
                return Err(QuantizeError::Calibration {
                    reason: format!("activation '{layer_name}' contains non-finite values"),
                });
            }

            // Update or create ActivationStats
            self.layer_stats
                .entry(layer_name.clone())
                .and_modify(|stats| stats.update(&data))
                .or_insert_with(|| ActivationStats::from_data(&data));
        }

        Ok(())
    }

    /// Get collected activation statistics for all layers (borrowed).
    ///
    /// Returns a map from layer name → &ActivationStats. These stats include
    /// min/max (for range optimization) and histogram (for entropy/MSE methods).
    pub fn get_layer_stats(&self) -> HashMap<String, &ActivationStats> {
        self.layer_stats
            .iter()
            .map(|(name, stats)| (name.clone(), stats))
            .collect()
    }

    /// Consume and return owned activation statistics.
    ///
    /// Keys are original ONNX tensor names, not node or weight names.
    pub fn into_layer_stats(self) -> HashMap<String, ActivationStats> {
        self.layer_stats
    }

    /// Consume the estimator and return the original OnnxModel.
    ///
    /// Useful when you need the model back but have already extracted stats
    /// with `get_layer_stats()` (borrowed). For the typical quantization
    /// pipeline, use `into_layer_stats()` to get owned stats, then reload
    /// the model separately for quantization.
    pub fn into_model(self) -> OnnxModel {
        self.model
    }

    /// Borrow the original model.
    pub fn model(&self) -> &OnnxModel {
        &self.model
    }
}

// ===========================================================================
// Helpers
// ===========================================================================

/// The FP32 model that calibration runs.
pub(super) struct Source<'a> {
    pub(super) path: &'a str,
    /// The encoded model, if it had to be converted and therefore differs from the file.
    pub(super) converted: Option<Vec<u8>>,
    /// Input shape of the samples, for models that leave sizes open.
    pub(super) input_shape: Option<Vec<usize>>,
}

impl<'a> Source<'a> {
    pub(super) fn file(path: &'a str, input_shape: Option<Vec<usize>>) -> Self {
        Self {
            path,
            converted: None,
            input_shape,
        }
    }

    pub(super) fn load(&self) -> TractResult<InferenceModel> {
        let onnx = tract_onnx::onnx();
        let (proto, directory) = match &self.converted {
            Some(bytes) => (onnx.proto_model_for_read(&mut &bytes[..])?, None),
            None => {
                // The directory resolves external tensor files.
                let directory = std::path::Path::new(self.path).parent();
                (onnx.proto_model_for_path(self.path)?, directory)
            }
        };
        let directory = directory.and_then(|p| p.to_str());
        prepare_tract_model(proto, directory, self.input_shape.as_deref())
    }
}

/// Load a model for inference from its encoded bytes. Frees them early, as they can be large.
pub(super) fn decode_tract_model(
    bytes: Vec<u8>,
    input_shape: &[usize],
) -> TractResult<InferenceModel> {
    let proto = tract_onnx::onnx().proto_model_for_read(&mut &bytes[..])?;
    drop(bytes);
    prepare_tract_model(proto, None, Some(input_shape))
}

/// Like tract's `model_for_path`, but works around operator forms that tract 0.21 rejects or
/// misreads and gives open input sizes the values of `input_shape`.
fn prepare_tract_model(
    mut proto: pb::ModelProto,
    directory: Option<&str>,
    input_shape: Option<&[usize]>,
) -> TractResult<InferenceModel> {
    if let Some(shape) = input_shape {
        fix_input_shape(&mut proto, shape);
    }
    bypass_inference_dropout(&mut proto);
    adapt_operators(&mut proto);
    let mut onnx = tract_onnx::onnx();
    super::resize::register(&mut onnx.op_register);
    super::operators::register(&mut onnx.op_register);
    let parsed = onnx.parse(&proto, directory)?;
    if let Some(name) = parsed.unresolved_inputs.first() {
        tract_core::internal::bail!("could not resolve input '{name}'");
    }
    Ok(parsed.model)
}

/// Replace the sizes that the model input leaves open. Only the inference copy changes.
///
/// tract needs fixed sizes to resolve what models compute from them, such as the target of a
/// Reshape. Shapes recorded for other tensors may name the open sizes and would contradict the
/// fixed ones, so they are dropped. tract works them out again. Some models have such shapes even
/// though the size of their input was fixed later.
fn fix_input_shape(proto: &mut pb::ModelProto, shape: &[usize]) {
    use pb::{tensor_shape_proto::dimension::Value::DimValue, type_proto::Value::TensorType};
    let is_open =
        |dim: &pb::tensor_shape_proto::Dimension| !matches!(dim.value, Some(DimValue(n)) if n > 0);
    let Some(graph) = proto.graph.as_mut() else {
        return;
    };
    let initializers: HashSet<&str> = graph.initializer.iter().map(|t| t.name.as_str()).collect();
    let mut inputs = graph.input.iter_mut();
    let input = inputs.find(|i| !initializers.contains(i.name.as_str()));
    let Some(TensorType(tensor)) = input
        .and_then(|i| i.r#type.as_mut())
        .and_then(|t| t.value.as_mut())
    else {
        return;
    };
    let mut was_open = false;
    let dims = tensor.shape.iter_mut().flat_map(|s| &mut s.dim);
    for (dim, size) in dims.zip(shape) {
        if is_open(dim) {
            dim.value = Some(DimValue(*size as i64));
            was_open = true;
        }
    }
    let has_open_size = |value: &pb::ValueInfoProto| {
        let shape = match value.r#type.as_ref().and_then(|t| t.value.as_ref()) {
            Some(TensorType(tensor)) => tensor.shape.as_ref(),
            _ => None,
        };
        shape.is_some_and(|shape| shape.dim.iter().any(is_open))
    };
    graph
        .value_info
        .retain(|value| !was_open && !has_open_size(value));
}

/// Rewrite operators that tract 0.21 misreads. Only the inference copy changes.
fn adapt_operators(proto: &mut pb::ModelProto) {
    let mut opsets = proto.opset_import.iter();
    let default = opsets.find(|o| matches!(o.domain.as_str(), "" | "ai.onnx"));
    let opset = default.map_or(1, |o| o.version);
    let Some(graph) = proto.graph.as_mut() else {
        return;
    };
    let is_empty = |t: &pb::TensorProto| t.dims.contains(&0);
    let constants = graph.node.iter().filter(|n| {
        let mut values = n.attribute.iter().filter_map(|a| a.t.as_ref());
        n.op_type == "Constant" && values.any(is_empty)
    });
    let initializers = graph.initializer.iter().filter(|t| is_empty(t));
    let empty: HashSet<String> = constants
        .flat_map(|n| n.output.iter().cloned())
        .chain(initializers.map(|t| t.name.clone()))
        .collect();
    for node in &mut graph.node {
        let int = |name: &str| node.attribute.iter().find(|a| a.name == name).map(|a| a.i);
        match node.op_type.as_str() {
            // With ceil_mode, the last window may end outside the input. PyTorch averages over the
            // part inside. tract also counts the rest if count_include_pad is set. Without
            // padding, that attribute has no other effect. The saved model loses it as well.
            "AveragePool" if int("ceil_mode") == Some(1) => {
                let padded = |a: &pb::AttributeProto| match a.name.as_str() {
                    "pads" => a.ints.iter().any(|&pad| pad != 0),
                    "auto_pad" => !matches!(&a.s[..], b"" | b"NOTSET" | b"VALID"),
                    _ => false,
                };
                if !node.attribute.iter().any(padded) {
                    node.attribute.retain(|a| a.name != "count_include_pad");
                }
            }
            // PyTorch writes empty tensors for roi and scales up to opset 12, which requires these
            // inputs. In later opsets, tract then returns the input unchanged. An empty name says
            // the same.
            "Resize" if opset >= 13 => {
                for input in node.input.iter_mut().skip(1) {
                    if empty.contains(input) {
                        input.clear();
                    }
                }
            }
            _ => {}
        }
        // An empty name stands for an omitted input. tract counts those at the end as missing, for
        // example if a Pad does not set its value.
        while node.input.last().is_some_and(String::is_empty) {
            node.input.pop();
        }
    }
}

/// Turn Dropout nodes with a ratio or training-mode input into Identity.
///
/// From opset 12 these are inputs instead of attributes, which tract 0.21 rejects.
/// Dropout passes data through unless training mode is on. Nodes that may train or whose
/// mask is used stay unchanged. Only the inference copy changes, never the saved model.
fn bypass_inference_dropout(proto: &mut pb::ModelProto) -> usize {
    let Some(graph) = proto.graph.as_mut() else {
        return 0;
    };
    // Subgraphs can read outer tensors, so a named mask may be used there.
    let has_subgraphs = graph
        .node
        .iter()
        .flat_map(|n| &n.attribute)
        .any(|a| a.g.is_some() || !a.graphs.is_empty());
    let used: HashSet<String> = graph
        .node
        .iter()
        .flat_map(|n| n.input.iter().cloned())
        .chain(graph.output.iter().map(|o| o.name.clone()))
        .collect();
    let constants = graph.node.iter().filter(|n| n.op_type == "Constant");
    let disabled: HashSet<String> = graph
        .initializer
        .iter()
        .filter(|t| is_false(t))
        .map(|t| t.name.clone())
        .chain(constants.filter_map(|n| {
            let value = n.attribute.iter().find(|a| a.name == "value")?.t.as_ref()?;
            is_false(value).then(|| n.output.first().cloned())?
        }))
        .collect();
    let mut count = 0;
    for node in &mut graph.node {
        let default_domain = node.domain.is_empty() || node.domain == "ai.onnx";
        if node.op_type != "Dropout" || !default_domain || node.input.len() < 2 {
            continue;
        }
        let trains = node
            .input
            .get(2)
            .is_some_and(|name| !name.is_empty() && !disabled.contains(name));
        let mask_used = node
            .output
            .get(1)
            .is_some_and(|mask| !mask.is_empty() && (has_subgraphs || used.contains(mask)));
        if trains || mask_used {
            continue;
        }
        node.op_type = "Identity".into();
        node.input.truncate(1);
        node.output.truncate(1);
        node.attribute.clear();
        count += 1;
    }
    count
}

/// Whether a tensor is a single boolean `false`.
fn is_false(tensor: &pb::TensorProto) -> bool {
    tensor.data_type == pb::tensor_proto::DataType::Bool as i32
        && (tensor.raw_data == [0] || (tensor.raw_data.is_empty() && tensor.int32_data == [0]))
}

/// Extract f32 data from a tract tensor.
///
/// tract tensors can be various types (f32, f16, i32, etc.). For activation
/// statistics we only care about f32. If the tensor is another type, convert it.
fn extract_f32_data(tensor: &Tensor) -> Result<Vec<f32>> {
    // Try to access as f32 directly
    match tensor.to_array_view::<f32>() {
        Ok(view) => {
            // Success: already f32, just collect into Vec
            Ok(view.iter().copied().collect())
        }
        Err(_) => {
            // Not f32: try to cast
            let tensor_f32 = tensor
                .cast_to::<f32>()
                .map_err(|e| QuantizeError::Calibration {
                    reason: format!("Failed to cast tensor to f32 for activation statistics: {e}"),
                })?;

            let view =
                tensor_f32
                    .to_array_view::<f32>()
                    .map_err(|e| QuantizeError::Calibration {
                        reason: format!("Tensor cast succeeded but array view failed: {e}"),
                    })?;

            Ok(view.iter().copied().collect())
        }
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use pb::attribute_proto::AttributeType;

    #[test]
    fn dropout_is_bypassed_only_when_it_cannot_change_the_data() {
        let bool_tensor = |name: &str, value: u8| pb::TensorProto {
            name: name.into(),
            data_type: pb::tensor_proto::DataType::Bool as i32,
            raw_data: vec![value],
            ..Default::default()
        };
        for (inputs, outputs, mask_used, bypassed) in [
            (vec!["x", "ratio"], vec!["y"], false, 1),
            (vec!["x", "ratio"], vec!["y", "mask"], false, 1),
            (vec!["x", "ratio"], vec!["y", "mask"], true, 0),
            (vec!["x", "", "off"], vec!["y"], false, 1),
            (vec!["x", "ratio", "off_constant"], vec!["y"], false, 1),
            (vec!["x", "ratio", "on"], vec!["y"], false, 0),
            (vec!["x", "ratio", "computed"], vec!["y"], false, 0),
            // tract already accepts the attribute form.
            (vec!["x"], vec!["y"], false, 0),
        ] {
            let strings = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            let mut nodes = vec![
                pb::NodeProto {
                    op_type: "Constant".into(),
                    output: vec!["off_constant".into()],
                    attribute: vec![pb::AttributeProto {
                        name: "value".into(),
                        t: Some(bool_tensor("", 0)),
                        ..Default::default()
                    }],
                    ..Default::default()
                },
                pb::NodeProto {
                    op_type: "Dropout".into(),
                    input: strings(&inputs),
                    output: strings(&outputs),
                    ..Default::default()
                },
            ];
            if mask_used {
                nodes.push(pb::NodeProto {
                    op_type: "Not".into(),
                    input: vec!["mask".into()],
                    output: vec!["z".into()],
                    ..Default::default()
                });
            }
            let mut proto = pb::ModelProto {
                graph: Some(pb::GraphProto {
                    node: nodes,
                    initializer: vec![bool_tensor("off", 0), bool_tensor("on", 1)],
                    ..Default::default()
                }),
                ..Default::default()
            };
            assert_eq!(bypass_inference_dropout(&mut proto), bypassed, "{inputs:?}");
            let node = &proto.graph.unwrap().node[1];
            if bypassed == 1 {
                assert_eq!(node.op_type, "Identity");
                assert_eq!(
                    (&node.input[..], &node.output[..]),
                    (&strings(&["x"])[..], &strings(&["y"])[..])
                );
            } else {
                assert_eq!(
                    (&node.op_type[..], node.input.len()),
                    ("Dropout", inputs.len())
                );
            }
        }
    }

    pub(in crate::calibration) fn int(name: &str, i: i64) -> pb::AttributeProto {
        pb::AttributeProto {
            name: name.into(),
            r#type: AttributeType::Int as i32,
            i,
            ..Default::default()
        }
    }

    fn ints(name: &str, ints: &[i64]) -> pb::AttributeProto {
        pb::AttributeProto {
            name: name.into(),
            r#type: AttributeType::Ints as i32,
            ints: ints.to_vec(),
            ..Default::default()
        }
    }

    /// Run one operator with tract, as calibration does. It reads `x`.
    pub(in crate::calibration) fn run_node(
        version: i64,
        op: &str,
        inputs: &[&str],
        attributes: Vec<pb::AttributeProto>,
        initializer: Vec<pb::TensorProto>,
        x: Tensor,
    ) -> Tensor {
        let operator = node(op, inputs, "y", attributes);
        run_nodes(version, vec![operator], initializer, x)
    }

    pub(in crate::calibration) fn node(
        op: &str,
        inputs: &[&str],
        output: &str,
        attribute: Vec<pb::AttributeProto>,
    ) -> pb::NodeProto {
        pb::NodeProto {
            name: output.into(),
            op_type: op.into(),
            input: inputs.iter().map(|i| i.to_string()).collect(),
            output: vec![output.into()],
            attribute,
            ..Default::default()
        }
    }

    /// Compute `y` from `x` with several operators.
    pub(in crate::calibration) fn run_nodes(
        version: i64,
        node: Vec<pb::NodeProto>,
        initializer: Vec<pb::TensorProto>,
        x: Tensor,
    ) -> Tensor {
        let dims = |shape: &[usize]| {
            let dim = shape.iter().map(|&d| pb::tensor_shape_proto::Dimension {
                value: Some(pb::tensor_shape_proto::dimension::Value::DimValue(d as i64)),
                ..Default::default()
            });
            pb::TypeProto {
                value: Some(pb::type_proto::Value::TensorType(pb::type_proto::Tensor {
                    elem_type: pb::tensor_proto::DataType::Float as i32,
                    shape: Some(pb::TensorShapeProto { dim: dim.collect() }),
                })),
                ..Default::default()
            }
        };
        let proto = pb::ModelProto {
            opset_import: vec![pb::OperatorSetIdProto {
                // The same as an empty name.
                domain: "ai.onnx".into(),
                version,
            }],
            graph: Some(pb::GraphProto {
                input: vec![pb::ValueInfoProto {
                    name: "x".into(),
                    r#type: Some(dims(x.shape())),
                    ..Default::default()
                }],
                output: vec![pb::ValueInfoProto {
                    name: "y".into(),
                    ..Default::default()
                }],
                initializer,
                node,
                ..Default::default()
            }),
            ..Default::default()
        };
        let model = prepare_tract_model(proto, None, None).unwrap();
        let model = model.into_optimized().unwrap().into_runnable().unwrap();
        model.run(tvec!(x.into())).unwrap().remove(0).into_tensor()
    }

    #[test]
    fn windows_that_end_outside_the_input_average_the_part_inside() {
        // 1 to 9 in three rows. Windows cover four pixels, two, or one at the end. EfficientNet
        // from Hugging Face averages everything with one huge window.
        let x = Tensor::from_shape(&[1, 1, 3, 3], &[1f32, 2., 3., 4., 5., 6., 7., 8., 9.]).unwrap();
        for (opset, kernel, expected) in [
            (13, 2, vec![3.0, 4.5, 7.5, 9.0]),
            (19, 2, vec![3.0, 4.5, 7.5, 9.0]),
            (19, 1280, vec![5.0]),
        ] {
            let attributes = vec![
                ints("kernel_shape", &[kernel, kernel]),
                ints("strides", &[kernel, kernel]),
                ints("pads", &[0; 4]),
                int("ceil_mode", 1),
                int("count_include_pad", 1),
            ];
            let y = run_node(opset, "AveragePool", &["x"], attributes, vec![], x.clone());
            assert_eq!(y.as_slice::<f32>().unwrap(), expected, "opset {opset}");
        }
    }

    #[test]
    fn omitted_inputs_at_the_end_do_not_count() {
        // PyTorch writes `F.pad` like this. The missing value means zero.
        let pads = pb::TensorProto {
            name: "pads".into(),
            dims: vec![4],
            data_type: pb::tensor_proto::DataType::Int64 as i32,
            int64_data: vec![0, 1, 0, 0],
            ..Default::default()
        };
        let x = tensor2(&[[1f32, 2.0]]);
        for opset in [11, 13, 18] {
            let y = run_node(
                opset,
                "Pad",
                &["x", "pads", ""],
                vec![],
                vec![pads.clone()],
                x.clone(),
            );
            assert_eq!(y, tensor2(&[[0f32, 1.0, 2.0]]), "opset {opset}");
        }
    }

    #[test]
    #[ignore] // Requires ONNX model file on disk
    fn test_activation_estimator_real_inference() {
        // Run with: cargo test test_activation_estimator_real_inference -- --ignored --nocapture

        let model_paths = vec![
            "mnist.onnx",
            "test_models/mnist.onnx",
            "resnet18-v1-7.onnx",
            "test_models/resnet18-v1-7.onnx",
        ];

        let mut found_path = None;
        for path in model_paths {
            if std::path::Path::new(path).exists() {
                found_path = Some(path);
                break;
            }
        }

        let model_path = match found_path {
            Some(p) => p,
            None => {
                println!(
                    "No test model found. Place mnist.onnx or resnet18-v1-7.onnx in project root."
                );
                return;
            }
        };

        println!("Testing with model: {}", model_path);

        // Load model
        let model = OnnxModel::load(model_path).expect("Failed to load model");
        let info = model.info();
        println!("Model: {}, {} nodes", info.name, info.num_nodes);

        // Determine input shape (MNIST = [1, 28, 28], ResNet = [3, 224, 224])
        let input_shape = if model_path.contains("mnist") {
            vec![1, 28, 28]
        } else {
            vec![3, 224, 224]
        };

        // Create calibration dataset (just 5 samples for testing)
        let dataset = CalibrationDataset::random(input_shape, 5, (0.0, 1.0)).unwrap();

        // Run calibration
        let mut estimator = ActivationEstimator::new(model, model_path)
            .expect("Failed to create ActivationEstimator");

        estimator.calibrate(&dataset).expect("Calibration failed");

        // Verify we got stats
        let stats = estimator.get_layer_stats();
        assert!(!stats.is_empty(), "No activation statistics collected");

        println!("\nCollected stats for {} layers:", stats.len());
        for (name, stat) in stats.iter().take(5) {
            println!(
                "  {}: min={:.4}, max={:.4}, mean={:.4}",
                name,
                stat.min(),
                stat.max(),
                stat.mean()
            );
        }

        // Sanity check: activations should have reasonable ranges
        // (not all zeros, not all same value)
        for (name, stat) in stats.iter() {
            assert!(
                (stat.max() - stat.min()).abs() > 1e-6,
                "Layer {} has constant output (min={}, max={})",
                name,
                stat.min(),
                stat.max()
            );
        }
    }

    #[test]
    #[ignore]
    fn test_calibration_dataset_integration() {
        // This verifies the full pipeline: dataset → estimator → stats

        let model_path = "mnist.onnx";
        if !std::path::Path::new(model_path).exists() {
            println!("mnist.onnx not found, skipping integration test");
            return;
        }

        let model = OnnxModel::load(model_path).unwrap();
        let dataset = CalibrationDataset::random(vec![1, 28, 28], 10, (0.0, 1.0)).unwrap();
        let mut estimator = ActivationEstimator::new(model, model_path).unwrap();

        estimator.calibrate(&dataset).unwrap();

        let stats = estimator.get_layer_stats();
        assert!(!stats.is_empty());

        // All stats should have count = 10 samples
        for stat in stats.values() {
            // Each layer sees data from all samples (aggregated)
            assert!(stat.count() > 0);
        }
    }
}
