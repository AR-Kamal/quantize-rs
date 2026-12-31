//! Raises a model's opset without changing what the model computes.
//!
//! `DequantizeLinear` needs opset 10, per-channel weights need 13 and native INT4
//! needs 21. Runtimes read every node as the declared opset defines it, so nodes whose
//! operator changed on the way must be rewritten. This module covers the changes from
//! opset 7, the oldest that ONNX Runtime supports, to 21.
//! `eval/opset_upgrade_smoke_test.py` compares the results in ONNX Runtime and fails if
//! an operator that changed has no test.

use super::decode_scale_tensor;
use crate::errors::{QuantizeError, Result};
use crate::onnx_proto::{
    attribute_proto::AttributeType, tensor_proto::DataType, tensor_shape_proto::dimension,
    type_proto, AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto,
};
use std::collections::{HashMap, HashSet};

/// Attributes that became inputs: operator, opset, attribute, input position.
const ATTRIBUTES_NOW_INPUTS: &[(&str, i64, &str, usize)] = &[
    ("Upsample", 9, "scales", 1),
    ("Slice", 10, "starts", 1),
    ("Slice", 10, "ends", 2),
    ("Slice", 10, "axes", 3),
    ("TopK", 10, "k", 1),
    ("Clip", 11, "min", 1),
    ("Clip", 11, "max", 2),
    ("Pad", 11, "pads", 1),
    ("Pad", 11, "value", 2),
    ("Dropout", 12, "ratio", 1),
    ("ReduceSum", 13, "axes", 1),
    ("Split", 13, "split", 1),
    ("Squeeze", 13, "axes", 1),
    ("Unsqueeze", 13, "axes", 1),
    ("ReduceL1", 18, "axes", 1),
    ("ReduceL2", 18, "axes", 1),
    ("ReduceLogSum", 18, "axes", 1),
    ("ReduceLogSumExp", 18, "axes", 1),
    ("ReduceMax", 18, "axes", 1),
    ("ReduceMean", 18, "axes", 1),
    ("ReduceMin", 18, "axes", 1),
    ("ReduceProd", 18, "axes", 1),
    ("ReduceSumSquare", 18, "axes", 1),
    ("DFT", 20, "axis", 2),
];

/// From this IR version on, a weight that is listed as a model input is only a default that
/// callers can replace. Before, every weight had to be listed, but it was a constant.
const REPLACEABLE_DEFAULTS: i64 = 4;

/// Oldest opset that this module can convert.
#[cfg(feature = "calibration")]
pub(super) const OLDEST_CONVERTIBLE: i64 = 7;

/// Known dimensions per tensor name; `None` for a dynamic dimension.
type Shapes = HashMap<String, Vec<Option<i64>>>;

/// Ensure the default ONNX domain opset is at least `min_version`.
///
/// Converts the operators that changed on the way and raises `ir_version` to the
/// minimum for the opset. Weights that an older file had to list as inputs stay constant.
/// Returns an error and leaves the model unchanged if an operator cannot be converted.
pub(crate) fn ensure_opset_version(model: &mut ModelProto, min_version: i64) -> Result<()> {
    let old = opset_version(model);
    if old < min_version {
        if let Some(graph) = model.graph.as_mut() {
            let mut upgrade = Upgrade {
                old,
                new: min_version,
                ..Default::default()
            };
            upgrade.collect_names(graph);
            upgrade.check(graph)?;
            upgrade.convert(graph);
        }
        let mut opsets = model.opset_import.iter_mut();
        match opsets.find(|o| is_default_domain(&o.domain)) {
            Some(opset) => opset.version = min_version,
            None => model.opset_import.push(OperatorSetIdProto {
                domain: String::new(),
                version: min_version,
            }),
        }
    }
    // Only raise it: a newer IR is fine, but opset 21 with an older IR is out of spec.
    let min_ir = min_ir_version_for_opset(old.max(min_version));
    if model.ir_version < REPLACEABLE_DEFAULTS && min_ir >= REPLACEABLE_DEFAULTS {
        if let Some(graph) = model.graph.as_mut() {
            let weights: HashSet<_> = graph.initializer.iter().map(|t| &t.name).collect();
            graph.input.retain(|input| !weights.contains(&input.name));
        }
    }
    model.ir_version = model.ir_version.max(min_ir);
    Ok(())
}

/// Default-domain opset of the model (0 if it declares none).
pub(super) fn opset_version(model: &ModelProto) -> i64 {
    let mut opsets = model.opset_import.iter();
    opsets
        .find(|o| is_default_domain(&o.domain))
        .map_or(0, |o| o.version)
}

fn is_default_domain(domain: &str) -> bool {
    domain.is_empty() || domain == "ai.onnx"
}

/// Minimum ONNX IR version for a default-domain opset (`docs/Versioning.md` in ONNX).
fn min_ir_version_for_opset(opset: i64) -> i64 {
    match opset {
        ..=8 => 3,
        9 => 4,
        10 => 5,
        11 => 6,
        12..=14 => 7,
        15..=18 => 8,
        19..=20 => 9,
        21..=22 => 10,
        _ => 11, // opset 23+ → IR 11 (safe floor for anything newer)
    }
}

#[derive(Default)]
struct Upgrade {
    old: i64,
    new: i64,
    /// Every tensor name in the model, so that added tensors get a new one.
    names: HashSet<String>,
    /// Tensors that are a node input or a graph output.
    used: HashSet<String>,
    /// Tensors in the current graph that a converted node no longer reads.
    released: HashSet<String>,
}

impl Upgrade {
    /// Whether this upgrade passes the opset that introduced a change.
    fn crosses(&self, opset: i64) -> bool {
        self.old < opset && opset <= self.new
    }

    fn collect_names(&mut self, graph: &GraphProto) {
        let values = graph.input.iter().chain(&graph.output);
        self.names.extend(values.map(|v| v.name.clone()));
        let initializers = graph.initializer.iter();
        self.names.extend(initializers.map(|t| t.name.clone()));
        self.used
            .extend(graph.output.iter().map(|v| v.name.clone()));
        for node in &graph.node {
            self.names.extend(node.output.iter().cloned());
            self.used.extend(node.input.iter().cloned());
            for nested in nested_graphs(node) {
                self.collect_names(nested);
            }
        }
    }

    /// Reject nodes that cannot be converted.
    fn check(&self, graph: &GraphProto) -> Result<()> {
        for node in &graph.node {
            if let Some(problem) = self.problem(node) {
                let name = if node.name.is_empty() {
                    node.output.first()
                } else {
                    Some(&node.name)
                };
                return Err(QuantizeError::GraphTransform {
                    reason: format!(
                        "cannot raise the opset from {} to {}: {} node '{}' {problem}. \
                         Re-export the model at opset {} or newer. Per-tensor weights need \
                         opset 10, per-channel weights 13 and native INT4 21",
                        self.old,
                        self.new,
                        node.op_type,
                        name.map_or("", |n| n),
                        self.new
                    ),
                });
            }
            for nested in nested_graphs(node) {
                self.check(nested)?;
            }
        }
        Ok(())
    }

    /// Why a node cannot be written for the new opset, if it cannot.
    fn problem(&self, node: &NodeProto) -> Option<&'static str> {
        if !is_default_domain(&node.domain) {
            return None;
        }
        match node.op_type.as_str() {
            "Scan" if self.crosses(9) => Some("has a batch dimension, which opset 9 removed"),
            "BatchNormalization"
                if self.crosses(9) && find(node, "spatial").is_some_and(|a| a.i == 0) =>
            {
                Some("uses spatial=0, which opset 9 removed")
            }
            "BatchNormalization"
                if self.crosses(14) && node.output.iter().skip(1).any(|o| !o.is_empty()) =>
            {
                Some("is in training mode")
            }
            "Dropout" if self.crosses(10) || self.crosses(12) => {
                let mut mask = node.output.iter().skip(1).filter(|o| !o.is_empty());
                mask.any(|o| self.used.contains(o)).then_some(
                    "has a mask output that is used, which newer opsets fill differently",
                )
            }
            "GroupNormalization" if self.crosses(21) => {
                Some("has one scale per group, which opset 21 changed to one per channel")
            }
            _ => None,
        }
    }

    fn convert(&mut self, graph: &mut GraphProto) {
        let outer = std::mem::take(&mut self.released);
        let shapes = known_shapes(graph);
        for mut node in std::mem::take(&mut graph.node) {
            for attribute in &mut node.attribute {
                for nested in attribute.g.iter_mut().chain(&mut attribute.graphs) {
                    self.convert(nested);
                }
            }
            if is_default_domain(&node.domain) {
                self.convert_node(node, &shapes, graph);
            } else {
                graph.node.push(node);
            }
        }
        let released = std::mem::replace(&mut self.released, outer);
        if !released.is_empty() {
            remove_unused(graph, &released);
        }
    }

    /// Append the converted node, and any tensors and nodes it needs, to `graph`.
    fn convert_node(&mut self, mut node: NodeProto, shapes: &Shapes, graph: &mut GraphProto) {
        // Constants need no conversion, and neither does a malformed node.
        if node.input.is_empty() || node.output.is_empty() {
            graph.node.push(node);
            return;
        }
        let upsample = node.op_type == "Upsample";
        if node.op_type == "DFT" && self.crosses(20) && find(&node, "axis").is_none() {
            node.attribute.push(int_attribute("axis", 1)); // The default is now -2.
        }
        for &(op, opset, attribute, position) in ATTRIBUTES_NOW_INPUTS {
            if node.op_type == op && self.crosses(opset) {
                if let Some(value) = take(&mut node, attribute) {
                    let name = self.new_name(&node, attribute);
                    graph.initializer.push(constant(&name, op, value));
                    if node.input.len() <= position {
                        node.input.resize(position + 1, String::new());
                    }
                    node.input[position] = name;
                }
            }
        }
        match node.op_type.as_str() {
            "BatchNormalization" => {
                if self.crosses(9) {
                    take(&mut node, "spatial"); // Always 1 here, the only behavior left.
                }
                // Unnamed outputs mean nothing, but opset 14 allows fewer of them, and
                // ONNX Runtime can crash on them.
                while node.output.last().is_some_and(|o| o.is_empty()) {
                    node.output.pop();
                }
            }
            "Dropout" if self.crosses(10) => {
                // The mask is unused here. It is now a bool, so a declared type would be wrong.
                let mask = node.output.split_off(1);
                graph.value_info.retain(|v| !mask.contains(&v.name));
            }
            "Upsample" if self.crosses(10) => node.op_type = "Resize".to_string(),
            "Scatter" if self.crosses(11) => node.op_type = "ScatterElements".to_string(),
            "RoiAlign"
                if self.crosses(16) && find(&node, "coordinate_transformation_mode").is_none() =>
            {
                let mode = "coordinate_transformation_mode";
                let value = string_attribute(mode, "output_half_pixel"); // The default changed.
                node.attribute.push(value);
            }
            // Opset 11 and 12 require roi and scales, so models that give the sizes have empty
            // tensors there. They may now be omitted, but scales may not be given with sizes.
            "Resize" if self.crosses(13) && self.old >= 11 => {
                for input in node.input.iter_mut().skip(1).take(2) {
                    if constant_tensor(graph, input).is_some_and(|t| t.dims.contains(&0)) {
                        self.released.insert(std::mem::take(input));
                    }
                }
            }
            "Split" if self.crosses(18) && node.input.get(1).is_none_or(|s| s.is_empty()) => {
                let outputs = node.output.len() as i64;
                node.attribute.push(int_attribute("num_outputs", outputs));
            }
            "GridSample" if self.crosses(20) => {
                for mode in node.attribute.iter_mut().filter(|a| a.name == "mode") {
                    match mode.s.as_slice() {
                        b"bilinear" => mode.s = b"linear".to_vec(),
                        b"bicubic" => mode.s = b"cubic".to_vec(),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        match node.op_type.as_str() {
            "Resize" if self.crosses(11) => self.convert_resize(node, upsample, graph),
            "Softmax" | "LogSoftmax" | "Hardmax" if self.crosses(13) => {
                self.convert_softmax(node, shapes, graph)
            }
            _ => graph.node.push(node),
        }
    }

    /// Before opset 11, nearest-neighbor Resize rounded up on an axis that shrinks and down
    /// on others. A node now has one rounding mode, so split it if it may need both.
    fn convert_resize(&mut self, node: NodeProto, upsample: bool, graph: &mut GraphProto) {
        let [input, scales] = &node.input[..] else {
            graph.node.push(node); // Malformed.
            return;
        };
        let known = constant_values(graph, scales);
        let may = |test: fn(&f32) -> bool| known.as_ref().is_none_or(|s| s.iter().any(test));
        let nearest = find(&node, "mode").is_none_or(|a| a.s == b"nearest");
        let shrinks = nearest && !upsample && may(|&s| s < 1.0); // Upsample could only enlarge.
        let enlarges = may(|&s| s > 1.0);

        let resize = |input: &str, scales: &str, output: &str, rounding: &str| {
            let mut node = node.clone();
            // The new `roi` input may be empty from opset 13; no caller stops at 11 or 12.
            node.input = vec![input.to_string(), String::new(), scales.to_string()];
            node.output = vec![output.to_string()];
            node.attribute.extend([
                string_attribute("coordinate_transformation_mode", "asymmetric"),
                string_attribute("nearest_mode", rounding),
            ]);
            node
        };
        let output = &node.output[0];
        if !(shrinks && enlarges) {
            let rounding = if shrinks { "ceil" } else { "floor" };
            graph.node.push(resize(input, scales, output, rounding));
            return;
        }
        let one = self.new_name(&node, "one");
        let up = self.new_name(&node, "enlarge");
        let down = self.new_name(&node, "shrink");
        let larger = self.new_name(&node, "larger");
        let mut first = resize(input, &up, &larger, "floor");
        first.name.clear(); // The second node keeps the name.
        graph.node.extend([
            simple_node("Max", &[scales, &one], &up),
            simple_node("Min", &[scales, &one], &down),
            first,
            resize(&larger, &down, output, "ceil"),
        ]);
        graph.initializer.push(TensorProto {
            name: one,
            data_type: DataType::Float as i32,
            float_data: vec![1.0],
            ..Default::default()
        });
    }

    /// Before opset 13, Softmax normalized over all dimensions from `axis` on together.
    /// It now uses `axis` alone, so flatten those dimensions unless that is the same.
    fn convert_softmax(&mut self, mut node: NodeProto, shapes: &Shapes, graph: &mut GraphProto) {
        let axis = take(&mut node, "axis").map_or(1, |a| a.i);
        let mut names = node.input.iter().chain(&node.output);
        if only_ones_after(axis, names.find_map(|name| shapes.get(name))) {
            node.attribute.push(int_attribute("axis", axis));
            graph.node.push(node);
            return;
        }
        let shape = self.new_name(&node, "shape");
        let flat = self.new_name(&node, "flat");
        let result = self.new_name(&node, "result");
        let input = std::mem::replace(&mut node.input[0], flat.clone());
        let output = std::mem::replace(&mut node.output[0], result.clone());
        node.attribute.push(int_attribute("axis", -1));
        let mut flatten = simple_node("Flatten", &[&input], &flat);
        flatten.attribute.push(int_attribute("axis", axis));
        graph.node.extend([
            simple_node("Shape", &[&input], &shape),
            flatten,
            node,
            simple_node("Reshape", &[&result, &shape], &output),
        ]);
    }

    /// A tensor name that is not used anywhere in the model.
    fn new_name(&mut self, node: &NodeProto, purpose: &str) -> String {
        let output = node.output.iter().find(|o| !o.is_empty());
        let mut name = format!("_quantize_rs_{}_{purpose}", output.map_or("", |o| o));
        while !self.names.insert(name.clone()) {
            name.push('_');
        }
        name
    }
}

/// Remove those of the `tensors` that nothing in the graph reads.
fn remove_unused(graph: &mut GraphProto, tensors: &HashSet<String>) {
    let mut names = Upgrade::default();
    names.collect_names(graph);
    let unused = |name: &String| tensors.contains(name) && !names.used.contains(name);
    graph.initializer.retain(|t| !unused(&t.name));
    graph.input.retain(|v| !unused(&v.name));
    graph.value_info.retain(|v| !unused(&v.name));
    let nodes = &mut graph.node;
    nodes.retain(|n| n.op_type != "Constant" || !n.output.iter().any(unused));
}

/// FP32 values of an initializer or Constant node in this graph.
pub(super) fn constant_values(graph: &GraphProto, name: &str) -> Option<Vec<f32>> {
    decode_scale_tensor(constant_tensor(graph, name)?).ok()
}

/// An initializer or the value of a Constant node in this graph.
pub(super) fn constant_tensor<'a>(graph: &'a GraphProto, name: &str) -> Option<&'a TensorProto> {
    let initializer = graph.initializer.iter().find(|t| t.name == name);
    initializer.or_else(|| {
        let mut nodes = graph.node.iter().filter(|n| n.op_type == "Constant");
        let node = nodes.find(|n| n.output.iter().any(|o| o == name))?;
        find(node, "value")?.t.as_ref()
    })
}

/// Whether the dimensions after `axis` are all 1, so flattening them has no effect.
fn only_ones_after(axis: i64, shape: Option<&Vec<Option<i64>>>) -> bool {
    if axis == -1 {
        return true;
    }
    let Some(shape) = shape else { return false };
    let axis = if axis < 0 {
        axis + shape.len() as i64
    } else {
        axis
    };
    usize::try_from(axis)
        .ok()
        .and_then(|axis| shape.get(axis + 1..))
        .is_some_and(|rest| rest.iter().all(|&d| d == Some(1)))
}

fn known_shapes(graph: &GraphProto) -> Shapes {
    let values = graph.input.iter().chain(&graph.output);
    values
        .chain(&graph.value_info)
        .filter_map(|value| {
            let Some(type_proto::Value::TensorType(tensor)) = &value.r#type.as_ref()?.value else {
                return None;
            };
            let dims = tensor.shape.as_ref()?.dim.iter();
            let dims = dims.map(|d| match d.value {
                Some(dimension::Value::DimValue(size)) => Some(size),
                _ => None,
            });
            Some((value.name.clone(), dims.collect()))
        })
        .collect()
}

/// An attribute value as the initializer that replaces it.
fn constant(name: &str, op: &str, attribute: AttributeProto) -> TensorProto {
    let (data_type, dims, int64_data, float_data) = match AttributeType::try_from(attribute.r#type)
    {
        Ok(AttributeType::Ints) => {
            let dims = vec![attribute.ints.len() as i64];
            (DataType::Int64, dims, attribute.ints, vec![])
        }
        Ok(AttributeType::Int) => {
            // TopK needs a list with one value, DFT a scalar.
            let dims = if op == "TopK" { vec![1] } else { vec![] };
            (DataType::Int64, dims, vec![attribute.i], vec![])
        }
        Ok(AttributeType::Floats) => {
            let dims = vec![attribute.floats.len() as i64];
            (DataType::Float, dims, vec![], attribute.floats)
        }
        _ => (DataType::Float, vec![], vec![], vec![attribute.f]),
    };
    TensorProto {
        name: name.to_string(),
        data_type: data_type as i32,
        dims,
        int64_data,
        float_data,
        ..Default::default()
    }
}

fn nested_graphs(node: &NodeProto) -> impl Iterator<Item = &GraphProto> {
    let attributes = node.attribute.iter();
    attributes.flat_map(|a| a.g.iter().chain(&a.graphs))
}

fn simple_node(op: &str, inputs: &[&str], output: &str) -> NodeProto {
    NodeProto {
        op_type: op.to_string(),
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: vec![output.to_string()],
        ..Default::default()
    }
}

fn find<'a>(node: &'a NodeProto, name: &str) -> Option<&'a AttributeProto> {
    node.attribute.iter().find(|a| a.name == name)
}

fn take(node: &mut NodeProto, name: &str) -> Option<AttributeProto> {
    let index = node.attribute.iter().position(|a| a.name == name)?;
    Some(node.attribute.remove(index))
}

fn int_attribute(name: &str, value: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: AttributeType::Int as i32,
        i: value,
        ..Default::default()
    }
}

fn string_attribute(name: &str, value: &str) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: AttributeType::String as i32,
        s: value.as_bytes().to_vec(),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx_proto::{tensor_shape_proto, TensorShapeProto, TypeProto, ValueInfoProto};

    fn node(op: &str, inputs: &[&str], attributes: Vec<AttributeProto>) -> NodeProto {
        NodeProto {
            op_type: op.to_string(),
            input: inputs.iter().map(|s| s.to_string()).collect(),
            output: vec!["y".to_string()],
            attribute: attributes,
            ..Default::default()
        }
    }

    fn ints(name: &str, values: &[i64]) -> AttributeProto {
        AttributeProto {
            name: name.to_string(),
            r#type: AttributeType::Ints as i32,
            ints: values.to_vec(),
            ..Default::default()
        }
    }

    fn float(name: &str, value: f32) -> AttributeProto {
        AttributeProto {
            name: name.to_string(),
            r#type: AttributeType::Float as i32,
            f: value,
            ..Default::default()
        }
    }

    fn floats(name: &str, values: &[f32]) -> TensorProto {
        TensorProto {
            name: name.to_string(),
            data_type: DataType::Float as i32,
            dims: vec![values.len() as i64],
            float_data: values.to_vec(),
            ..Default::default()
        }
    }

    fn shape_of(name: &str, dims: &[Option<i64>]) -> ValueInfoProto {
        let dim = dims.iter().map(|d| tensor_shape_proto::Dimension {
            value: d.map(dimension::Value::DimValue),
            ..Default::default()
        });
        ValueInfoProto {
            name: name.to_string(),
            r#type: Some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: DataType::Float as i32,
                    shape: Some(TensorShapeProto { dim: dim.collect() }),
                })),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn model(opset: i64, graph: GraphProto) -> ModelProto {
        ModelProto {
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: opset,
            }],
            graph: Some(graph),
            ..Default::default()
        }
    }

    fn with_node(node: NodeProto) -> GraphProto {
        GraphProto {
            node: vec![node],
            ..Default::default()
        }
    }

    /// Raise a one-node model and return the resulting graph.
    fn raise(node: NodeProto, old: i64, new: i64) -> GraphProto {
        let mut model = model(old, with_node(node));
        ensure_opset_version(&mut model, new).unwrap();
        assert_eq!(opset_version(&model), new);
        model.graph.unwrap()
    }

    fn operators(graph: &GraphProto) -> Vec<&str> {
        graph.node.iter().map(|n| n.op_type.as_str()).collect()
    }

    fn text(node: &NodeProto, name: &str) -> String {
        String::from_utf8(find(node, name).unwrap().s.clone()).unwrap()
    }

    #[test]
    fn raises_a_low_opset_only() {
        for (old, min, expected) in [(10, 13, 13), (17, 13, 17), (15, 10, 15)] {
            let mut model = model(old, GraphProto::default());
            ensure_opset_version(&mut model, min).unwrap();
            assert_eq!(opset_version(&model), expected);
        }
        let mut empty = ModelProto::default();
        ensure_opset_version(&mut empty, 13).unwrap();
        assert_eq!(empty.opset_import.len(), 1);
        assert_eq!(opset_version(&empty), 13);

        // "ai.onnx" is another name for the default domain, not a second one.
        let mut alias = model(12, GraphProto::default());
        alias.opset_import[0].domain = "ai.onnx".to_string();
        ensure_opset_version(&mut alias, 21).unwrap();
        assert_eq!(alias.opset_import.len(), 1);
        assert_eq!(alias.opset_import[0].version, 21);
    }

    #[test]
    fn raises_the_ir_version_with_the_opset_and_never_lowers_it() {
        for (ir, old, min, expected) in [(8, 13, 21, 10), (10, 17, 13, 10), (3, 8, 13, 7)] {
            let mut model = model(old, GraphProto::default());
            model.ir_version = ir;
            ensure_opset_version(&mut model, min).unwrap();
            assert_eq!(model.ir_version, expected);
        }
    }

    #[test]
    fn listed_weights_of_old_files_stay_constant() {
        // Up to IR version 3 they had to be listed. Later, that lets callers replace them.
        let listed = GraphProto {
            input: vec![shape_of("x", &[]), shape_of("w", &[])],
            initializer: vec![floats("w", &[1.0])],
            ..Default::default()
        };
        for (ir, opset, expected) in [(3, 8, 1), (3, 13, 1), (4, 8, 2), (8, 13, 2)] {
            let mut model = model(opset, listed.clone());
            model.ir_version = ir;
            ensure_opset_version(&mut model, 13).unwrap();
            let graph = model.graph.unwrap();
            assert_eq!(graph.input.len(), expected, "IR version {ir}");
            assert_eq!(graph.input[0].name, "x");
            assert_eq!(graph.initializer.len(), 1);
        }
    }

    #[test]
    fn attributes_become_inputs() {
        // The reported case: native INT4 on a model that uses ReduceMean.
        let mean = |keepdims| {
            let axes = ints("axes", &[2, 3]);
            node("ReduceMean", &["x"], vec![axes, keepdims])
        };
        let graph = raise(mean(int_attribute("keepdims", 0)), 17, 21);
        assert_eq!(graph.node[0].input, ["x", "_quantize_rs_y_axes"]);
        assert_eq!(
            graph.node[0].attribute,
            [int_attribute("keepdims", 0)],
            "only axes moves"
        );
        let axes = &graph.initializer[0];
        assert_eq!(axes.name, "_quantize_rs_y_axes");
        assert_eq!(axes.data_type, DataType::Int64 as i32);
        assert_eq!(
            (&axes.dims[..], &axes.int64_data[..]),
            (&[2][..], &[2, 3][..])
        );

        // Below opset 18 the attribute is still correct.
        let graph = raise(mean(int_attribute("keepdims", 0)), 12, 13);
        assert_eq!(graph.node[0], mean(int_attribute("keepdims", 0)));
        assert!(graph.initializer.is_empty());

        // An earlier optional input that is absent stays empty.
        let graph = raise(node("Clip", &["x"], vec![float("max", 6.0)]), 10, 13);
        assert_eq!(graph.node[0].input, ["x", "", "_quantize_rs_y_max"]);
        assert_eq!(graph.initializer[0].float_data, [6.0]);
        assert!(graph.initializer[0].dims.is_empty(), "limits are scalars");

        let starts_ends = vec![ints("starts", &[1]), ints("ends", &[3])];
        let graph = raise(node("Slice", &["x"], starts_ends), 9, 10);
        let expected = ["x", "_quantize_rs_y_starts", "_quantize_rs_y_ends"];
        assert_eq!(graph.node[0].input, expected);

        let graph = raise(node("TopK", &["x"], vec![int_attribute("k", 5)]), 9, 10);
        assert_eq!(graph.initializer[0].dims, [1], "TopK needs a list");

        // DFT also changed its default axis, so the old one must be written out.
        let graph = raise(node("DFT", &["x"], vec![]), 17, 21);
        assert_eq!(graph.node[0].input, ["x", "", "_quantize_rs_y_axis"]);
        assert_eq!(graph.initializer[0].int64_data, [1]);
        assert!(graph.initializer[0].dims.is_empty(), "DFT needs a scalar");
    }

    #[test]
    fn every_moved_attribute_is_handled_at_its_opset() {
        for &(op, opset, attribute, position) in ATTRIBUTES_NOW_INPUTS {
            let source = node(op, &["x"], vec![ints(attribute, &[1])]);
            let before = raise(source.clone(), opset - 2, opset - 1);
            assert!(find(&before.node[0], attribute).is_some(), "{op} too early");
            let after = raise(source, opset - 1, opset);
            assert!(
                find(&after.node[0], attribute).is_none(),
                "{op} {attribute}"
            );
            assert_eq!(after.node[0].input[position], after.initializer[0].name);
        }
    }

    #[test]
    fn softmax_is_flattened_unless_that_changes_nothing() {
        let softmax = |axis: Option<i64>| {
            let axis = axis.map(|a| int_attribute("axis", a));
            node("Softmax", &["x"], axis.into_iter().collect())
        };
        let flattened = ["Shape", "Flatten", "Softmax", "Reshape"];
        let image = [Some(2), Some(10), Some(4), Some(4)];
        let pooled = [None, Some(10), Some(1), Some(1)];
        let classes = [None, Some(10)];
        for (axis, dims, expected) in [
            (None, None, &flattened[..]),
            (Some(3), None, &flattened),
            (Some(-1), None, &["Softmax"]),
            (None, Some(&image[..]), &flattened),
            (Some(-2), Some(&image), &flattened),
            (Some(3), Some(&image), &["Softmax"]),
            (None, Some(&classes), &["Softmax"]),
            (None, Some(&pooled), &["Softmax"]),
        ] {
            let mut model = model(12, with_node(softmax(axis)));
            if let Some(dims) = dims {
                model.graph.as_mut().unwrap().output = vec![shape_of("y", dims)];
            }
            ensure_opset_version(&mut model, 13).unwrap();
            let graph = model.graph.unwrap();
            assert_eq!(operators(&graph), expected, "axis {axis:?}, shape {dims:?}");
            let softmax = graph.node.iter().find(|n| n.op_type == "Softmax").unwrap();
            let new_axis = find(softmax, "axis").unwrap().i;
            if expected.len() == 1 {
                assert_eq!(
                    new_axis,
                    axis.unwrap_or(1),
                    "the old default is written out"
                );
            } else {
                assert_eq!(new_axis, -1);
                assert_eq!(find(&graph.node[1], "axis").unwrap().i, axis.unwrap_or(1));
                assert_eq!(graph.node[3].output, ["y"], "the output keeps its name");
            }
            let report = super::super::graph_builder::validate_graph_connectivity(&GraphProto {
                input: vec![shape_of("x", &[])],
                ..graph
            });
            assert!(report.valid, "{:?}", report.broken_refs);
        }
        // Already at opset 13: Softmax has its new meaning and must not change.
        assert_eq!(raise(softmax(None), 13, 21).node[0], softmax(None));
    }

    #[test]
    fn upsample_and_resize_keep_their_rounding() {
        let resize = |scales: &str| node("Resize", &["x", scales], vec![]);
        for (scales, rounding) in [([1.0, 2.0], "floor"), ([1.0, 0.5], "ceil")] {
            let mut graph = with_node(resize("s"));
            graph.initializer = vec![floats("s", &scales)];
            let mut from_initializer = model(10, graph);
            ensure_opset_version(&mut from_initializer, 13).unwrap();

            let mut value = float("value", 0.0);
            value.t = Some(floats("", &scales));
            let mut source = node("Constant", &[], vec![value]);
            source.output = vec!["s".to_string()];
            let mut graph = with_node(source);
            graph.node.push(resize("s"));
            let mut from_node = model(10, graph);
            ensure_opset_version(&mut from_node, 13).unwrap();

            for model in [from_initializer, from_node] {
                let graph = model.graph.unwrap();
                let resize = graph.node.last().unwrap();
                assert_eq!(resize.input, ["x", "", "s"]);
                assert_eq!(text(resize, "nearest_mode"), rounding);
                assert_eq!(text(resize, "coordinate_transformation_mode"), "asymmetric");
            }
        }

        // One that may shrink one axis and enlarge another needs both rounding modes.
        let mut mixed = with_node(resize("s"));
        mixed.initializer = vec![floats("s", &[2.0, 0.5])];
        for graph in [mixed, with_node(resize("computed"))] {
            let scales = graph.node[0].input[1].clone();
            let mut model = model(10, graph);
            ensure_opset_version(&mut model, 13).unwrap();
            let graph = model.graph.unwrap();
            assert_eq!(operators(&graph), ["Max", "Min", "Resize", "Resize"]);
            assert_eq!(graph.node[0].input, [&scales, "_quantize_rs_y_one"]);
            let (enlarge, shrink) = (&graph.node[2], &graph.node[3]);
            assert_eq!(enlarge.input, ["x", "", "_quantize_rs_y_enlarge"]);
            assert_eq!(text(enlarge, "nearest_mode"), "floor");
            let expected = ["_quantize_rs_y_larger", "", "_quantize_rs_y_shrink"];
            assert_eq!(shrink.input, expected);
            assert_eq!(text(shrink, "nearest_mode"), "ceil");
            assert_eq!(shrink.output, ["y"], "the output keeps its name");
        }
        // Rounding does not matter for linear interpolation, and Upsample never shrinks.
        let mut linear = resize("computed");
        linear.attribute.push(string_attribute("mode", "linear"));
        assert_eq!(operators(&raise(linear, 10, 13)), ["Resize"]);
        let upsample = node("Upsample", &["x", "computed"], vec![]);
        assert_eq!(operators(&raise(upsample, 9, 13)), ["Resize"]);

        let mut scales = float("scales", 0.0);
        scales.r#type = AttributeType::Floats as i32;
        scales.floats = vec![1.0, 2.0];
        let graph = raise(node("Upsample", &["x"], vec![scales]), 8, 13);
        assert_eq!(operators(&graph), ["Resize"]);
        assert_eq!(graph.node[0].input, ["x", "", "_quantize_rs_y_scales"]);
        assert_eq!(graph.initializer[0].float_data, [1.0, 2.0]);
    }

    #[test]
    fn empty_resize_inputs_are_omitted() {
        // Opset 11 and 12 require all of them, even if the sizes decide. ONNX Runtime refuses
        // scales and sizes together unless it knows that one of them is empty.
        let mut value = float("value", 0.0);
        value.t = Some(floats("", &[]));
        let mut roi = node("Constant", &[], vec![value]);
        roi.output = vec!["roi".to_string()];
        let resize = node("Resize", &["x", "roi", "none", "sizes"], vec![]);
        let mut graph = with_node(roi);
        graph.node.push(resize.clone());
        graph.initializer = vec![floats("none", &[]), floats("sizes", &[4.0])];
        graph.input = vec![shape_of("x", &[]), shape_of("none", &[Some(0)])];
        let raise_newer_ir = |opset: i64, graph: &GraphProto| {
            let mut model = model(opset, graph.clone());
            model.ir_version = 8; // Listed weights are not removed anyway.
            ensure_opset_version(&mut model, opset.max(12) + 1).unwrap();
            model.graph.unwrap()
        };
        for opset in [11, 12] {
            let graph = raise_newer_ir(opset, &graph);
            assert_eq!(operators(&graph), ["Resize"]);
            assert_eq!(graph.node[0].input, ["x", "", "", "sizes"]);
            assert_eq!(graph.initializer, [floats("sizes", &[4.0])]);
            assert_eq!(graph.input, [shape_of("x", &[])]);
        }
        // Another reader still needs the tensor.
        graph.node.push(node("Shape", &["none"], vec![]));
        let shared = raise_newer_ir(11, &graph);
        assert_eq!(operators(&shared), ["Resize", "Shape"]);
        assert_eq!(shared.initializer.len(), 2);
        assert_eq!(shared.input.len(), 2);
        // Scales that are given stay, and so do models at opset 13.
        let mut scaled = with_node(node("Resize", &["x", "roi", "scales"], vec![]));
        scaled.initializer = vec![floats("roi", &[]), floats("scales", &[2.0])];
        let scaled = raise_newer_ir(11, &scaled);
        assert_eq!(scaled.node[0].input, ["x", "", "scales"]);
        assert_eq!(raise_newer_ir(13, &graph).node[1], resize);
    }

    #[test]
    fn renamed_operators_values_and_defaults() {
        let graph = raise(node("Scatter", &["x", "i", "u"], vec![]), 10, 13);
        assert_eq!(operators(&graph), ["ScatterElements"]);

        let mut split = node("Split", &["x"], vec![]);
        split.output.push("z".to_string());
        let graph = raise(split.clone(), 13, 21);
        assert_eq!(graph.node[0].attribute, [int_attribute("num_outputs", 2)]);
        split.input.push("sizes".to_string());
        assert_eq!(raise(split.clone(), 13, 21).node[0], split);

        for (old, new) in [
            ("bilinear", "linear"),
            ("bicubic", "cubic"),
            ("nearest", "nearest"),
        ] {
            let sample = node(
                "GridSample",
                &["x", "g"],
                vec![string_attribute("mode", old)],
            );
            assert_eq!(text(&raise(sample, 16, 21).node[0], "mode"), new);
        }

        let mode = "coordinate_transformation_mode";
        let graph = raise(node("RoiAlign", &["x", "r", "b"], vec![]), 15, 21);
        assert_eq!(text(&graph.node[0], mode), "output_half_pixel");
        let explicit = vec![string_attribute(mode, "half_pixel")];
        let explicit = node("RoiAlign", &["x", "r", "b"], explicit);
        assert_eq!(raise(explicit.clone(), 16, 21).node[0], explicit);

        let spatial = vec![float("epsilon", 1e-5), int_attribute("spatial", 1)];
        let inputs = ["x", "s", "b", "m", "v"];
        let graph = raise(node("BatchNormalization", &inputs, spatial), 8, 13);
        assert_eq!(graph.node[0].attribute, [float("epsilon", 1e-5)]);
    }

    #[test]
    fn drops_unused_outputs_that_are_no_longer_valid() {
        let mut norm = node("BatchNormalization", &["x", "s", "b", "m", "v"], vec![]);
        norm.output.resize(5, String::new());
        for (old, new) in [(9, 10), (13, 21)] {
            assert_eq!(raise(norm.clone(), old, new).node[0].output, ["y"]);
        }
        // An unnamed Split output still counts as a part.
        let mut split = node("Split", &["x"], vec![]);
        split.output.push(String::new());
        let graph = raise(split.clone(), 13, 21);
        assert_eq!(graph.node[0].output, split.output);
        assert_eq!(graph.node[0].attribute, [int_attribute("num_outputs", 2)]);

        // Opset 10 changed the mask from float to bool, so its declared type goes too.
        let mut dropout = node("Dropout", &["x"], vec![]);
        dropout.output.push("mask".to_string());
        let mut graph = with_node(dropout.clone());
        graph.value_info = vec![shape_of("y", &[None]), shape_of("mask", &[None])];
        let mut model = model(9, graph);
        ensure_opset_version(&mut model, 10).unwrap();
        let graph = model.graph.unwrap();
        assert_eq!(graph.node[0].output, ["y"]);
        assert_eq!(graph.value_info, [shape_of("y", &[None])]);
        assert_eq!(raise(dropout.clone(), 10, 13).node[0], dropout);
    }

    #[test]
    fn converts_nested_graphs_with_new_names() {
        let mean = || node("ReduceMean", &["x"], vec![ints("axes", &[1])]);
        let mut branch = int_attribute("then_branch", 0);
        branch.g = Some(with_node(mean()));
        let mut graph = with_node(node("If", &["c"], vec![branch]));
        graph.node.push(mean());
        graph.initializer = vec![floats("_quantize_rs_y_axes", &[0.0])]; // Name is taken.
        let mut model = model(17, graph);
        ensure_opset_version(&mut model, 21).unwrap();
        let graph = model.graph.unwrap();
        let nested = graph.node[0].attribute[0].g.as_ref().unwrap();
        assert_eq!(nested.node[0].input[1], "_quantize_rs_y_axes_");
        assert_eq!(nested.initializer[0].name, "_quantize_rs_y_axes_");
        assert_eq!(graph.node[1].input[1], "_quantize_rs_y_axes__");
        assert_eq!(graph.initializer[1].name, "_quantize_rs_y_axes__");
    }

    #[test]
    fn leaves_custom_and_malformed_nodes_alone() {
        let mut custom = node("ReduceMean", &["x"], vec![ints("axes", &[1])]);
        custom.domain = "com.example".to_string();
        assert_eq!(raise(custom.clone(), 9, 21).node[0], custom);
        for op in ["Resize", "Softmax", "ReduceMean", "Split", "Scatter"] {
            let empty = node(op, &[], vec![]);
            assert_eq!(raise(empty.clone(), 9, 21).node[0], empty);
        }
    }

    #[test]
    fn refuses_what_it_cannot_convert_without_changing_the_model() {
        let inputs = ["x", "s", "b", "m", "v"];
        let mut training = node("BatchNormalization", &inputs, vec![]);
        training.output.push("mean".to_string());
        let spatial = vec![int_attribute("spatial", 0)];
        let mut dropout = node("Dropout", &["x"], vec![]);
        dropout.output = vec!["d".to_string(), "y".to_string()]; // "y" is a graph output.
        for (node, old, new) in [
            (node("Scan", &["", "s", "x"], vec![]), 8, 10),
            (node("BatchNormalization", &inputs, spatial), 8, 10),
            (training, 13, 21),
            (node("GroupNormalization", &["x", "s", "b"], vec![]), 18, 21),
            (dropout.clone(), 9, 10),
            (dropout, 11, 13),
        ] {
            let mut graph = with_node(node.clone());
            graph.output = vec![shape_of("y", &[])];
            let mut model = model(old, graph);
            let before = model.clone();
            let error = ensure_opset_version(&mut model, new).unwrap_err();
            assert!(matches!(error, QuantizeError::GraphTransform { .. }));
            let message = error.to_string();
            let name = format!("{} node '{}'", node.op_type, node.output[0]);
            assert!(message.contains(&name), "{message}");
            assert_eq!(model, before);
        }
    }
}
