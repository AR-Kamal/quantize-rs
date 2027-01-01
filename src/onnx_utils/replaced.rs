//! Tells the nodes that static calibration replaced from nodes that are missing for another
//! reason, for `validate` and `benchmark`.

use super::{decode_scale_tensor, opset::constant_tensor, OnnxModel};
use crate::onnx_proto::{tensor_proto::DataType, GraphProto, NodeProto, TensorProto};
use std::collections::{HashMap, HashSet};

impl OnnxModel {
    /// Operators of the nodes in this model that static calibration replaced in `calibrated`.
    ///
    /// Calibration merges BatchNormalization into a Conv, and quantization cuts off the same
    /// values as a Relu or Clip. The operator before them is then quantized directly. Either its
    /// DequantizeLinear writes the output of the last replaced node, or QuantizeLinear reads the
    /// input of the first one.
    ///
    /// A Constant counts if only replaced nodes read it. It also does if it is an empty tensor
    /// that a Resize had to read until opset 12.
    ///
    /// Meant for the command-line tool and not part of the stable API.
    #[doc(hidden)]
    pub fn replaced_nodes(&self, calibrated: &Self) -> Vec<&str> {
        let (Some(before), Some(after)) = (&self.proto.graph, &calibrated.proto.graph) else {
            return Vec::new();
        };
        let replaced = replaced_by_quantization(before, after);
        let kept: HashSet<_> = after.node.iter().flat_map(|n| &n.output).collect();
        let is_empty = |name: &String| {
            constant_tensor(before, name).is_some_and(|tensor| tensor.dims.contains(&0))
        };
        let mut read: HashSet<_> = before.output.iter().map(|o| &o.name).collect();
        let mut released = HashSet::new();
        for (index, node) in before.node.iter().enumerate() {
            for input in &node.input {
                if replaced.contains(&index) || (node.op_type == "Resize" && is_empty(input)) {
                    released.insert(input);
                } else {
                    read.insert(input);
                }
            }
        }
        let is_released =
            |name: &String| released.contains(name) && !read.contains(name) && !kept.contains(name);
        let nodes = before.node.iter().enumerate().filter(|(index, node)| {
            let constant = node.op_type == "Constant";
            replaced.contains(index) || (constant && node.output.first().is_some_and(is_released))
        });
        nodes.map(|(_, node)| node.op_type.as_str()).collect()
    }
}

/// Positions of the BatchNormalization, Relu and Clip nodes in `before` that are replaced.
fn replaced_by_quantization(before: &GraphProto, after: &GraphProto) -> HashSet<usize> {
    let (old, new) = (producers(before), producers(after));
    let producer = |node: &NodeProto| Some(new.get(node.input.first()?.as_str())?.1);
    let mut replaced = HashSet::new();
    let nodes = after.node.iter();
    for dequantize in nodes.filter(|n| n.op_type == "DequantizeLinear") {
        let quantize = producer(dequantize).filter(|n| n.op_type == "QuantizeLinear");
        let Some(quantize) = quantize else {
            continue;
        };
        let Some(mut source) = quantize.input.first() else {
            continue;
        };
        let operator = producer(quantize);
        // This can be the quantized value of a tensor, under a new name.
        let is_new = !old.contains_key(source.as_str());
        if let Some(dequantize) = operator.filter(|n| is_new && n.op_type == "DequantizeLinear") {
            let first = producer(dequantize).filter(|n| n.op_type == "QuantizeLinear");
            source = first.and_then(|n| n.input.first()).unwrap_or(source);
        }
        replaced_after_source(before, after, quantize, source, &mut replaced);
        let Some(operator) = operator else {
            continue;
        };
        // Go back from the quantized tensor to the operator that now computes it.
        let mut tensor = dequantize.output.first();
        while let Some(&(index, node)) = tensor.and_then(|name| old.get(name.as_str())) {
            let is_replaced = match node.op_type.as_str() {
                op if op == operator.op_type => false,
                "BatchNormalization" => operator.op_type == "Conv",
                _ => makes_redundant(quantize, after, node, before),
            };
            if !is_replaced || !replaced.insert(index) {
                break;
            }
            tensor = node.input.first();
        }
    }
    replaced
}

/// Find the Relu and Clip nodes that `quantize` replaced behind the tensor that it reads.
fn replaced_after_source<'a>(
    before: &'a GraphProto,
    after: &GraphProto,
    quantize: &NodeProto,
    mut tensor: &'a String,
    replaced: &mut HashSet<usize>,
) {
    let reads = |graph: &GraphProto| {
        let inputs = graph.node.iter().flat_map(|n| &n.input);
        inputs.filter(|input| *input == tensor).count()
    };
    // Otherwise, a node reads this tensor that got a clipped value before. Or the tensor is new.
    if reads(after) > reads(before) {
        return;
    }
    let kept: HashSet<_> = after.node.iter().flat_map(|n| &n.output).collect();
    loop {
        let mut nodes = before.node.iter().enumerate();
        let next = nodes.find(|(index, node)| {
            node.input.first() == Some(tensor)
                && node.output.iter().all(|output| !kept.contains(output))
                && !replaced.contains(index)
                && makes_redundant(quantize, after, node, before)
        });
        let Some((index, node)) = next else {
            return;
        };
        replaced.insert(index);
        tensor = &node.output[0];
    }
}

/// The node that computes each tensor, and its position.
pub(super) fn producers(graph: &GraphProto) -> HashMap<&str, (usize, &NodeProto)> {
    let mut producers = HashMap::new();
    for (index, node) in graph.node.iter().enumerate() {
        producers.extend(node.output.iter().map(|o| (o.as_str(), (index, node))));
    }
    producers
}

/// The limits of a Relu or Clip. `None` for other operators, and if a limit is not a constant.
pub(super) fn limits(graph: &GraphProto, node: &NodeProto) -> Option<(f32, f32)> {
    let limit = |slot: usize, attribute: &str, missing: f32| match node.input.get(slot) {
        Some(name) if !name.is_empty() => {
            let values = decode_scale_tensor(constant_tensor(graph, name)?).ok()?;
            values.first().copied()
        }
        // Before opset 11, these were attributes.
        _ => {
            let attribute = node.attribute.iter().find(|a| a.name == attribute);
            Some(attribute.map_or(missing, |a| a.f))
        }
    };
    match node.op_type.as_str() {
        "Relu" => Some((0.0, f32::INFINITY)),
        "Clip" => Some((
            limit(1, "min", f32::NEG_INFINITY)?,
            limit(2, "max", f32::INFINITY)?,
        )),
        _ => None,
    }
}

/// Whether a Relu or Clip before this QuantizeLinear changes nothing, because its limits become
/// the lowest and the highest integer anyway.
///
/// The graphs hold the quantization parameters and the limits.
pub(super) fn makes_redundant(
    quantize: &NodeProto,
    parameters: &GraphProto,
    node: &NodeProto,
    constants: &GraphProto,
) -> bool {
    let tensor = |slot: usize| -> Option<&TensorProto> {
        let name = quantize.input.get(slot)?;
        parameters.initializer.iter().find(|t| t.name == *name)
    };
    let outermost = || {
        let (min, max) = limits(constants, node)?;
        let scale = *decode_scale_tensor(tensor(1)?).ok()?.first()?;
        let zero_point = tensor(2)?;
        let byte = *zero_point.raw_data.first()?;
        let (zero_point, lowest, highest) = if zero_point.data_type == DataType::Uint8 as i32 {
            (f32::from(byte), 0.0, 255.0)
        } else {
            (f32::from(byte as i8), -128.0, 127.0)
        };
        let integer = |value: f32| (value / scale).round_ties_even() + zero_point;
        Some(integer(min) <= lowest && integer(max) >= highest)
    };
    outermost().unwrap_or(false)
}
