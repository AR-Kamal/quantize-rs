//! Tells the nodes that static calibration replaced from nodes that are missing for another
//! reason, for `validate` and `benchmark`.

use super::OnnxModel;
use crate::onnx_proto::{tensor_proto::DataType, GraphProto, NodeProto};
use std::collections::{HashMap, HashSet};

impl OnnxModel {
    /// Operators of the nodes in this model that static calibration replaced in `calibrated`.
    ///
    /// Calibration merges BatchNormalization into a Conv, and quantizing from zero upward cuts
    /// off the same values as a Relu or Clip. The operator before them is then quantized
    /// directly, and its DequantizeLinear writes the output of the last replaced node. A
    /// Constant counts if only replaced nodes read it.
    ///
    /// Meant for the command-line tool and not part of the stable API.
    #[doc(hidden)]
    pub fn replaced_nodes(&self, calibrated: &Self) -> Vec<&str> {
        let (Some(before), Some(after)) = (&self.proto.graph, &calibrated.proto.graph) else {
            return Vec::new();
        };
        let replaced = replaced_by_quantization(before, after);
        let mut read: HashSet<_> = before.output.iter().map(|o| &o.name).collect();
        let mut released = HashSet::new();
        for (index, node) in before.node.iter().enumerate() {
            if replaced.contains(&index) {
                released.extend(&node.input);
            } else {
                read.extend(&node.input);
            }
        }
        let is_released = |name: &String| released.contains(name) && !read.contains(name);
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
        let Some(operator) = quantize.and_then(producer) else {
            continue;
        };
        // Go back from the quantized tensor to the operator that now computes it.
        let mut tensor = dequantize.output.first();
        while let Some(&(index, node)) = tensor.and_then(|name| old.get(name.as_str())) {
            let is_replaced = match node.op_type.as_str() {
                op if op == operator.op_type => false,
                "BatchNormalization" => operator.op_type == "Conv",
                "Relu" | "Clip" => starts_at_zero(after, dequantize),
                _ => false,
            };
            if !is_replaced || !replaced.insert(index) {
                break;
            }
            tensor = node.input.first();
        }
    }
    replaced
}

/// The node that computes each tensor, and its position.
pub(super) fn producers(graph: &GraphProto) -> HashMap<&str, (usize, &NodeProto)> {
    let mut producers = HashMap::new();
    for (index, node) in graph.node.iter().enumerate() {
        producers.extend(node.output.iter().map(|o| (o.as_str(), (index, node))));
    }
    producers
}

/// Whether the lowest integer of an activation stands for zero.
fn starts_at_zero(graph: &GraphProto, dequantize: &NodeProto) -> bool {
    let name = dequantize.input.get(2);
    let zero_point = graph.initializer.iter().find(|t| Some(&t.name) == name);
    zero_point.is_some_and(|t| {
        let unsigned = t.data_type == DataType::Uint8 as i32;
        t.raw_data == [if unsigned { 0 } else { i8::MIN as u8 }]
    })
}
