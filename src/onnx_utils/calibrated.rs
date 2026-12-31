//! Restricted static INT8 Conv quantization. All mutations happen on a candidate
//! model so validation or I/O errors leave the caller's model unchanged.

use super::{
    batch_norm::f32_values, graph_builder::QdqWeightInput, opset, replaced::producers, OnnxModel,
    WeightTensor,
};
use crate::calibration::{
    methods::{ActivationType, CalibrationMethod},
    stats::{calculate_optimal_range_from_stats, ActivationStats},
};
use crate::errors::{QuantizeError, Result};
use crate::onnx_proto::{
    tensor_proto, tensor_shape_proto, type_proto, GraphProto, NodeProto, TensorProto,
};
use crate::quantization::{QuantConfig, QuantParams};
use prost::Message;
use std::collections::{BTreeSet, HashMap, HashSet};

fn unsupported(reason: impl Into<String>) -> QuantizeError {
    QuantizeError::UnsupportedConfig {
        reason: reason.into(),
    }
}

/// Measured activations and how to quantize them.
pub(crate) struct Activations<'a> {
    pub(crate) stats: &'a HashMap<String, ActivationStats>,
    pub(crate) method: CalibrationMethod,
    pub(crate) kind: ActivationType,
    /// Tensors that lost their ReLU. Quantizing them from zero upward replaces it.
    pub(crate) rectified: HashSet<String>,
    /// Outputs of MaxPool nodes, with the quantized tensor whose range they take over.
    pub(crate) pooled: HashMap<String, String>,
    /// Whether other operators also read the quantized inputs of the selected ones. Runtimes
    /// can then run an Add on integers, and the operator before it as well.
    pub(crate) share: bool,
}

/// Opset of calibrated models, unless the source is newer. Per-channel weights need it.
const CALIBRATION_OPSET: i64 = 13;

impl OnnxModel {
    /// Sample shape for static Conv calibration (excluding batch).
    ///
    /// Requires one FP32 NCHW input with batch size 1 or an open batch size, and fixed positive
    /// sizes otherwise. A model that leaves other sizes open can be calibrated too, but only the
    /// samples decide their shape, so this returns an error.
    pub fn calibration_sample_shape(&self) -> Result<Vec<usize>> {
        let sizes: Option<Vec<usize>> = self.calibration_input_sizes()?.into_iter().collect();
        let shape = sizes.ok_or_else(|| {
            unsupported("the model accepts several image sizes, so it has no fixed sample shape")
        })?;
        shape
            .iter()
            .try_fold(1usize, |n, d| n.checked_mul(*d))
            .ok_or_else(|| unsupported("input shape overflows usize"))?;
        Ok(shape)
    }

    /// Channels, height and width of the model input, with `None` for a size it leaves open.
    pub(crate) fn calibration_input_sizes(&self) -> Result<Vec<Option<usize>>> {
        let graph = self
            .proto
            .graph
            .as_ref()
            .ok_or_else(|| unsupported("model has no graph"))?;
        let inputs: Vec<_> = graph
            .input
            .iter()
            .filter(|i| !graph.initializer.iter().any(|w| w.name == i.name))
            .collect();
        if inputs.len() != 1 {
            return Err(unsupported(
                "static Conv calibration requires exactly one FP32 NCHW input",
            ));
        }
        let tensor = match inputs[0].r#type.as_ref().and_then(|t| t.value.as_ref()) {
            Some(type_proto::Value::TensorType(t))
                if t.elem_type == tensor_proto::DataType::Float as i32 =>
            {
                t
            }
            _ => {
                return Err(unsupported(
                    "static Conv calibration requires an FP32 input",
                ))
            }
        };
        let dims = tensor
            .shape
            .as_ref()
            .ok_or_else(|| unsupported("calibration requires an NCHW input shape"))?;
        let mut sizes = Vec::new();
        for dim in &dims.dim {
            sizes.push(match dim.value {
                // ONNX Runtime and tract also read a negative size as open.
                Some(tensor_shape_proto::dimension::Value::DimValue(n)) if n >= 0 => Some(
                    usize::try_from(n).map_err(|_| unsupported("input size overflows usize"))?,
                ),
                _ => None,
            });
        }
        if sizes.len() != 4 || sizes[0].is_some_and(|batch| batch != 1) {
            return Err(unsupported(
                "static Conv calibration requires NCHW input with batch size 1 or an open batch size",
            ));
        }
        if sizes.contains(&Some(0)) {
            return Err(unsupported("the model input has a size of zero"));
        }
        // Many exports leave the number of channels open, but the first Conv determines it.
        if sizes[1].is_none() {
            let reads_input =
                |n: &&NodeProto| n.op_type == "Conv" && n.input.first() == Some(&inputs[0].name);
            let conv = graph.node.iter().find(reads_input);
            let weight = conv.and_then(|n| n.input.get(1));
            let weight = graph
                .initializer
                .iter()
                .find(|t| Some(&t.name) == weight)
                .and_then(|t| t.dims.get(1));
            let groups = conv
                .and_then(|n| n.attribute.iter().find(|a| a.name == "group"))
                .map_or(1, |a| a.i);
            sizes[1] = weight
                .and_then(|channels| channels.checked_mul(groups))
                .and_then(|channels| usize::try_from(channels).ok());
        }
        Ok(sizes.split_off(1))
    }

    /// Convert an older model to the opset that the rest of calibration expects. Returns whether
    /// it changed, so that inference has to use this model instead of its file.
    pub(crate) fn convert_for_calibration(&mut self) -> Result<bool> {
        let opset = opset::opset_version(&self.proto);
        if opset >= CALIBRATION_OPSET {
            return Ok(false);
        }
        if opset < opset::OLDEST_CONVERTIBLE {
            return Err(unsupported(format!(
                "static Conv calibration requires opset >= {}, but the model has {opset}; \
                 export it again at opset {CALIBRATION_OPSET} or newer",
                opset::OLDEST_CONVERTIBLE
            )));
        }
        opset::ensure_opset_version(&mut self.proto, CALIBRATION_OPSET)?;
        Ok(true)
    }

    /// Encode the model for inference.
    pub(crate) fn encode(&self) -> Vec<u8> {
        self.proto.encode_to_vec()
    }

    /// The Conv weights to quantize and the tensors to measure.
    ///
    /// Expects a model after [`Self::convert_for_calibration`].
    pub(crate) fn calibration_plan(
        &self,
        config: &QuantConfig,
    ) -> Result<(Vec<WeightTensor>, Vec<String>)> {
        self.calibration_input_sizes()?;
        if config.bits != 8 || config.layer_bits.values().any(|b| *b != 8) {
            return Err(unsupported("static activation quantization supports INT8 only; use quantize for INT4 or mixed precision"));
        }
        self.require_inline_tensors()?;
        if self.dropped.any() {
            return Err(unsupported("static calibration requires preserved ONNX sections (no local functions, sparse initializers or training_info)"));
        }
        let graph = self
            .proto
            .graph
            .as_ref()
            .ok_or_else(|| unsupported("model has no graph"))?;
        if graph.node.iter().any(|n| {
            (!n.domain.is_empty() && n.domain != "ai.onnx")
                || n.attribute
                    .iter()
                    .any(|a| a.g.is_some() || !a.graphs.is_empty())
                || matches!(n.op_type.as_str(), "QuantizeLinear" | "DequantizeLinear")
        }) {
            return Err(unsupported("static calibration does not support custom domains, subgraphs or already quantized models"));
        }
        let report = self.validate_connectivity();
        if !report.valid {
            return Err(unsupported(report.summary()));
        }
        let conv_weights: HashSet<_> = graph
            .node
            .iter()
            .filter(|n| n.op_type == "Conv")
            .filter_map(|n| n.input.get(1))
            .collect();
        let weights: Vec<_> = self
            .extract_weights()
            .into_iter()
            .filter(|w| {
                conv_weights.contains(&w.name) && config.should_quantize(&w.name, w.num_elements())
            })
            .collect();
        if weights.is_empty() {
            return Err(unsupported("no eligible Conv weights remain after excluded_layers / min_elements; static calibration supports inline FP32 Conv weights only"));
        }
        for weight in &weights {
            if weight.shape.len() != 4
                || weight.shape.contains(&0)
                || weight.data.iter().any(|v| !v.is_finite())
            {
                return Err(unsupported(format!(
                    "Conv weight '{}' must be a finite FP32 rank-4 tensor",
                    weight.name
                )));
            }
        }
        let mut defined: HashSet<String> = HashSet::new();
        for tensor in &graph.initializer {
            if !defined.insert(tensor.name.clone()) {
                return Err(unsupported(format!(
                    "duplicate initializer '{}'",
                    tensor.name
                )));
            }
        }
        defined.extend(graph.input.iter().map(|v| v.name.clone()));
        for node in &graph.node {
            for output in node.output.iter().filter(|n| !n.is_empty()) {
                if !defined.insert(output.clone()) {
                    return Err(unsupported(format!(
                        "duplicate tensor definition '{output}'"
                    )));
                }
            }
        }
        if graph.output.iter().any(|o| !defined.contains(&o.name)) {
            return Err(unsupported("graph output has no tensor definition"));
        }
        // The weight writer uses canonical names, so reject occupied names
        // before calibration rather than generating duplicate ONNX tensors.
        for weight in &weights {
            let generated =
                super::quantization_nodes::DequantLinearNames::from_original(&weight.name);
            for name in [
                generated.quantized_name,
                generated.scale_name,
                generated.zp_name,
            ] {
                if !defined.insert(name.clone()) {
                    return Err(unsupported(format!(
                        "weight QDQ name '{name}' already exists; rename it before calibration"
                    )));
                }
            }
            if graph.node.iter().any(|n| n.name == generated.node_name) {
                return Err(unsupported(format!(
                    "weight QDQ node name '{}' already exists",
                    generated.node_name
                )));
            }
        }
        let names: HashSet<_> = weights.iter().map(|w| &w.name).collect();
        // Shared initializers cannot safely be selected for a non-Conv use too.
        for node in &graph.node {
            for (slot, name) in node.input.iter().enumerate() {
                if names.contains(name) && !(node.op_type == "Conv" && slot == 1) {
                    return Err(unsupported(format!(
                        "Conv weight '{name}' is shared with an unsupported use"
                    )));
                }
            }
        }
        let mut edges = BTreeSet::new();
        for node in &graph.node {
            if node.op_type == "Conv" && node.input.get(1).is_some_and(|w| names.contains(w)) {
                if node.output.len() != 1 || node.output[0].is_empty() || node.input[0].is_empty() {
                    return Err(unsupported("Conv must have a data input and one output"));
                }
                edges.insert(node.input[0].clone());
                edges.insert(node.output[0].clone());
            }
        }
        Ok((weights, edges.into_iter().collect()))
    }

    /// Outputs of MaxPool nodes that need no range of their own, and the tensor in `quantized`
    /// that has the right one.
    ///
    /// A MaxPool only passes on some of its input values. Once these are quantized, the same
    /// range represents its output exactly, and runtimes can run the MaxPool on integers. A
    /// tensor that lost its ReLU after the MaxPool needs its own range, which replaces the ReLU.
    pub(crate) fn pooled_tensors(
        &self,
        quantized: &[String],
        rectified: &HashSet<String>,
    ) -> HashMap<String, String> {
        let mut pooled: HashMap<String, String> = HashMap::new();
        let nodes = self.proto.graph.iter().flat_map(|g| &g.node);
        for node in nodes.filter(|n| n.op_type == "MaxPool") {
            let (Some(input), Some(output)) = (node.input.first(), node.output.first()) else {
                continue;
            };
            // After another MaxPool, the range comes from the first one's input.
            let source = pooled
                .get(input)
                .or_else(|| quantized.iter().find(|name| *name == input));
            if let Some(source) = source.filter(|_| !rectified.contains(output)).cloned() {
                pooled.insert(output.clone(), source);
            }
        }
        pooled
    }

    pub(crate) fn save_calibrated(
        &mut self,
        weights: &[QdqWeightInput],
        activations: &Activations,
        path: &str,
    ) -> Result<()> {
        let mut weights = weights.to_vec();
        self.fit_conv_biases(&mut weights, activations)?;
        self.save_calibrated_operators(&weights, activations, path, &["Conv"])
    }

    /// The model that [`Self::save_calibrated`] would write, encoded for inference with tract.
    ///
    /// The Conv weights have the same rounded values but are stored as FP32, because tract 0.21
    /// uses the first scale of a per-channel DequantizeLinear for all channels.
    pub(crate) fn encode_simulated(
        &self,
        weights: &[QdqWeightInput],
        activations: &Activations,
    ) -> Result<Vec<u8>> {
        let mut weights = weights.to_vec();
        self.fit_conv_biases(&mut weights, activations)?;
        let mut candidate = self.with_activation_qdq(&weights, activations, &["Conv"])?;
        let weights: HashMap<&str, &QdqWeightInput> = weights
            .iter()
            .map(|w| (w.original_name.as_str(), w))
            .collect();
        for tensor in candidate
            .proto
            .graph
            .iter_mut()
            .flat_map(|g| &mut g.initializer)
        {
            if let Some(weight) = weights.get(tensor.name.as_str()) {
                tensor.float_data = dequantized_values(weight);
                tensor.raw_data.clear();
            }
        }
        Ok(candidate.proto.encode_to_vec())
    }

    /// Raise weight scales that are too small for the Conv bias.
    ///
    /// Runtimes store the bias of an integer Conv as INT32 in steps of
    /// `input scale * weight scale`. A channel with near-zero weights and a normal bias, such
    /// as a pruned channel after merging BatchNormalization, would overflow and lose its bias.
    /// Weights lose precision only where they are negligible compared to the bias.
    fn fit_conv_biases(
        &self,
        weights: &mut [QdqWeightInput],
        activations: &Activations,
    ) -> Result<()> {
        let Some(graph) = self.proto.graph.as_ref() else {
            return Ok(());
        };
        let initializers: HashMap<&str, &TensorProto> = graph
            .initializer
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect();
        let mut convs: HashMap<&str, Vec<&NodeProto>> = HashMap::new();
        for node in graph.node.iter().filter(|n| n.op_type == "Conv") {
            if let Some(weight) = node.input.get(1) {
                convs.entry(weight).or_default().push(node);
            }
        }
        for weight in weights {
            for node in convs
                .get(weight.original_name.as_str())
                .into_iter()
                .flatten()
            {
                let bias = node
                    .input
                    .get(2)
                    .and_then(|name| initializers.get(name.as_str()))
                    .and_then(|tensor| f32_values(tensor));
                if let Some(bias) = bias {
                    let input = activations.params(&node.input[0])?;
                    fit_bias(weight, &bias, input.scale());
                }
            }
        }
        Ok(())
    }

    pub(crate) fn save_calibrated_operators(
        &mut self,
        weights: &[QdqWeightInput],
        activations: &Activations,
        path: &str,
        operators: &[&str],
    ) -> Result<()> {
        let mut candidate = self.with_activation_qdq(weights, activations, operators)?;
        // Reuses the existing atomic writer and weight QDQ transform.
        candidate.save_quantized(weights, path)?;
        *self = candidate;
        Ok(())
    }

    /// A copy with QDQ pairs on the activations of the selected operators. Weights stay FP32.
    ///
    /// Callers can replace an initializer that is listed as a model input too. The measured
    /// ranges rule that out for everything they depend on, so those become plain constants. This
    /// includes the bias of each selected Conv, which ONNX Runtime 1.22 ignores in an integer
    /// Conv with symmetric weights unless it is a constant.
    fn with_activation_qdq(
        &self,
        weights: &[QdqWeightInput],
        activations: &Activations,
        operators: &[&str],
    ) -> Result<Self> {
        let mut candidate = Self {
            proto: self.proto.clone(),
            dropped: self.dropped.clone(),
        };
        let graph = candidate
            .proto
            .graph
            .as_mut()
            .ok_or_else(|| unsupported("model has no graph"))?;
        let weight_names: HashSet<_> = weights.iter().map(|w| w.original_name.as_str()).collect();
        let selected = |n: &NodeProto| {
            operators.contains(&n.op_type.as_str())
                && n.input
                    .get(1)
                    .is_some_and(|w| weight_names.contains(w.as_str()))
        };
        let selected_nodes = || graph.node.iter().filter(|n| selected(n));
        // The node that computes one of these writes to a new name, and DequantizeLinear takes
        // over the old one. All readers, including model outputs, then get the quantized value.
        let mut output_edges = activations.rectified.clone();
        output_edges.extend(selected_nodes().map(|n| n.output[0].clone()));
        // These keep their floating-point value under the old name.
        let mut input_edges: HashSet<_> = selected_nodes().map(|n| n.input[0].clone()).collect();
        input_edges.retain(|edge| !output_edges.contains(edge));
        let measured = sources(graph, output_edges.iter().chain(&input_edges));
        let defaults: HashSet<_> = graph.initializer.iter().map(|t| &t.name).collect();
        graph
            .input
            .retain(|i| !defaults.contains(&i.name) || !measured.contains(&i.name));
        let mut used: HashSet<String> = graph
            .initializer
            .iter()
            .map(|t| t.name.clone())
            .chain(
                graph
                    .input
                    .iter()
                    .chain(&graph.output)
                    .chain(&graph.value_info)
                    .map(|v| v.name.clone()),
            )
            .collect();
        for node in &graph.node {
            used.insert(node.name.clone());
            used.extend(node.input.iter().chain(&node.output).cloned());
        }
        for weight in weights {
            let names =
                super::quantization_nodes::DequantLinearNames::from_original(&weight.original_name);
            used.extend([
                names.quantized_name,
                names.scale_name,
                names.zp_name,
                names.node_name,
            ]);
        }
        let mut counter = 0;
        let mut dequantized: HashMap<String, String> = HashMap::new();
        let mut nodes = Vec::new();
        for mut node in std::mem::take(&mut graph.node) {
            let quantized_inputs = if selected(&node) {
                1
            } else if activations.share && !needs_float_input(&node) {
                node.input.len()
            } else {
                0
            };
            for input in node.input.iter_mut().take(quantized_inputs) {
                if !input_edges.contains(input) {
                    continue;
                }
                if !dequantized.contains_key(input) {
                    let names = fresh_names(&mut used, &mut counter);
                    append_qdq(
                        &mut nodes,
                        &mut graph.initializer,
                        activations,
                        input,
                        input,
                        &names[2],
                        &names,
                    )?;
                    dequantized.insert(input.clone(), names[2].clone());
                }
                input.clone_from(&dequantized[input.as_str()]);
            }
            let mut renamed = Vec::new();
            for output in &mut node.output {
                if output_edges.contains(output) {
                    let names = fresh_names(&mut used, &mut counter);
                    renamed.push((std::mem::replace(output, names[2].clone()), names));
                }
            }
            nodes.push(node);
            for (edge, names) in &renamed {
                append_qdq(
                    &mut nodes,
                    &mut graph.initializer,
                    activations,
                    edge,
                    &names[2],
                    edge,
                    names,
                )?;
            }
        }
        graph.node = nodes;
        let report = candidate.validate_connectivity();
        if !report.valid {
            return Err(unsupported(report.summary()));
        }
        Ok(candidate)
    }
}

/// The given tensors and all that they are computed from.
fn sources<'a>(graph: &GraphProto, tensors: impl Iterator<Item = &'a String>) -> HashSet<String> {
    let producers = producers(graph);
    let mut found = HashSet::new();
    let mut pending: Vec<&String> = tensors.collect();
    while let Some(name) = pending.pop() {
        if !name.is_empty() && found.insert(name.clone()) {
            let producer = producers.get(name.as_str());
            pending.extend(producer.into_iter().flat_map(|(_, node)| &node.input));
        }
    }
    found
}

/// Largest INT32 bias magnitude allowed by [`fit_bias`]. The other half of the INT32 range
/// stays free for the sum of weight and activation products.
const MAX_QUANTIZED_BIAS: f64 = (1u32 << 30) as f64;

/// Rescale Conv weight channels (axis 0) so that `bias / (input_scale * scale)` fits INT32.
fn fit_bias(weight: &mut QdqWeightInput, bias: &[f32], input_scale: f32) {
    let channels = weight.scales.len();
    if channels == 0 || weight.quantized_values.len() < channels {
        return;
    }
    let per_channel = weight.quantized_values.len() / channels;
    for (c, values) in weight
        .quantized_values
        .chunks_exact_mut(per_channel)
        .enumerate()
    {
        // One shared scale has to fit the largest bias.
        let own = if channels == bias.len() {
            &bias[c..=c]
        } else {
            bias
        };
        let largest = own.iter().fold(0.0f32, |m, b| m.max(b.abs()));
        let needed = (f64::from(largest) / (f64::from(input_scale) * MAX_QUANTIZED_BIAS)) as f32;
        let scale = weight.scales[c];
        if !needed.is_finite() || needed <= scale {
            continue;
        }
        let zero_point = f32::from(weight.zero_points[c]);
        for value in values {
            // Moves toward the zero point, so the result stays in range.
            let shrunk = (f32::from(*value) - zero_point) * (scale / needed);
            *value = (shrunk.round() + zero_point) as i8;
        }
        weight.scales[c] = needed;
    }
}

/// The FP32 values that the integers of a Conv weight (channel axis 0) stand for.
fn dequantized_values(weight: &QdqWeightInput) -> Vec<f32> {
    let per_scale = weight.quantized_values.len() / weight.scales.len();
    let parameters = weight.scales.iter().zip(&weight.zero_points);
    weight
        .quantized_values
        .chunks_exact(per_scale)
        .zip(parameters)
        .flat_map(|(values, (scale, zero_point))| {
            let zero_point = f32::from(*zero_point);
            values
                .iter()
                .map(move |v| (f32::from(*v) - zero_point) * scale)
        })
        .collect()
}

fn fresh_names(used: &mut HashSet<String>, counter: &mut usize) -> [String; 5] {
    loop {
        let prefix = format!("_quantize_rs_activation_{}", *counter);
        *counter += 1;
        let names = ["scale", "zp", "float", "q", "dq"].map(|suffix| format!("{prefix}_{suffix}"));
        if names.iter().all(|n| !used.contains(n)) {
            used.extend(names.iter().cloned());
            return names;
        }
    }
}

/// Whether an operator that is not quantized should keep the floating-point value of a tensor
/// that is quantized for others.
///
/// A Conv that was not selected keeps its precise input. AveragePool does because it was much
/// slower on integers in ONNX Runtime.
fn needs_float_input(node: &NodeProto) -> bool {
    matches!(node.op_type.as_str(), "Conv" | "AveragePool")
}

impl Activations<'_> {
    /// Quantization parameters of one tensor. Both integer types use this scale.
    fn params(&self, edge: &str) -> Result<QuantParams> {
        let edge = self.pooled.get(edge).map_or(edge, String::as_str);
        let stat = self.stats.get(edge).ok_or_else(|| {
            unsupported(format!("missing activation statistics for tensor '{edge}'"))
        })?;
        if stat.count() == 0 {
            return Err(unsupported(format!(
                "no finite activation samples for '{edge}'"
            )));
        }
        let (min, max) = calculate_optimal_range_from_stats(stat, self.method);
        if !min.is_finite() || !max.is_finite() || min > max {
            return Err(unsupported(format!(
                "invalid activation range for '{edge}'"
            )));
        }
        let (min, max) = if self.rectified.contains(edge) {
            // The lowest integer has to be zero. A range without width would be centered on
            // zero instead, so an activation that was always zero gets a tiny one.
            (0.0, max.max(1e-6))
        } else {
            // Include zero, including for positive-only and constant activations.
            (min.min(0.0), max.max(0.0))
        };
        let params = QuantParams::from_range(min, max);
        if !params.scale().is_finite() || params.scale() <= 0.0 {
            return Err(unsupported(format!(
                "activation scale overflow for '{edge}'"
            )));
        }
        Ok(params)
    }
}

/// Quantize `input` to `output` with the parameters measured for `edge`.
fn append_qdq(
    nodes: &mut Vec<NodeProto>,
    tensors: &mut Vec<TensorProto>,
    activations: &Activations,
    edge: &str,
    input: &str,
    output: &str,
    names: &[String; 5],
) -> Result<()> {
    let params = activations.params(edge)?;
    tensors.push(TensorProto {
        name: names[0].clone(),
        data_type: tensor_proto::DataType::Float as i32,
        float_data: vec![params.scale()],
        ..Default::default()
    });
    // Both types represent the same real values; UINT8 only shifts the integers by 128.
    let (data_type, zero_point) = match activations.kind {
        ActivationType::UInt8 => (
            tensor_proto::DataType::Uint8,
            (i16::from(params.zero_point()) + 128) as u8,
        ),
        ActivationType::Int8 => (tensor_proto::DataType::Int8, params.zero_point() as u8),
    };
    tensors.push(TensorProto {
        name: names[1].clone(),
        data_type: data_type as i32,
        raw_data: vec![zero_point],
        ..Default::default()
    });
    nodes.push(NodeProto {
        op_type: "QuantizeLinear".into(),
        name: names[3].clone(),
        input: vec![input.into(), names[0].clone(), names[1].clone()],
        output: vec![names[3].clone()],
        ..Default::default()
    });
    nodes.push(NodeProto {
        op_type: "DequantizeLinear".into(),
        name: names[4].clone(),
        input: vec![names[3].clone(), names[0].clone(), names[1].clone()],
        output: vec![output.into()],
        ..Default::default()
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weight(values: &[i8], scales: &[f32], zero_points: &[i8]) -> QdqWeightInput {
        QdqWeightInput {
            original_name: "W".into(),
            quantized_values: values.to_vec(),
            scales: scales.to_vec(),
            zero_points: zero_points.to_vec(),
            bits: 8,
            axis: (scales.len() > 1).then_some(0),
        }
    }

    #[test]
    fn only_channels_with_an_overflowing_bias_are_rescaled() {
        // Channel 0 is ordinary. Channel 1 would need a bias of 1e10 steps.
        let mut w = weight(&[127, -50, 127, -127], &[0.01, 1e-8], &[0, 0]);
        fit_bias(&mut w, &[1.0, 1.0], 0.01);
        assert_eq!(w.scales[0], 0.01);
        assert_eq!(w.quantized_values[..2], [127, -50]);
        let steps = 1.0 / (0.01 * f64::from(w.scales[1]));
        assert!((steps / MAX_QUANTIZED_BIAS - 1.0).abs() < 1e-6, "{steps}");
        // 127 * 1e-8 in steps of 9.3e-8.
        assert_eq!(w.quantized_values[2..], [14, -14]);
    }

    #[test]
    fn dequantized_weights_use_the_parameters_of_their_channel() {
        let per_channel = weight(&[1, -2, 3, -4], &[0.5, 2.0], &[0, 0]);
        assert_eq!(dequantized_values(&per_channel), [0.5, -1.0, 6.0, -8.0]);
        let per_tensor = weight(&[1, -2, 3, -4], &[0.5], &[-2]);
        assert_eq!(dequantized_values(&per_tensor), [1.5, 0.0, 2.5, -1.0]);
    }

    #[test]
    fn shared_scale_fits_the_largest_bias_and_keeps_the_zero_point() {
        let mut w = weight(&[127, -128, 100, 100], &[1e-8], &[100]);
        fit_bias(&mut w, &[0.0, -1.0], 0.01);
        assert!((w.scales[0] / 9.313_226e-8 - 1.0).abs() < 1e-5);
        assert_eq!(w.zero_points, [100]);
        // 27 and -228 steps from the zero point shrink by 9.31.
        assert_eq!(w.quantized_values, [103, 76, 100, 100]);
    }
}
