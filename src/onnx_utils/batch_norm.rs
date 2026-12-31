//! Merges BatchNormalization into the preceding Conv before static calibration.

use super::OnnxModel;
use crate::onnx_proto::{tensor_proto::DataType, GraphProto, NodeProto, TensorProto};
use std::collections::{HashMap, HashSet};

/// Replacement values for one Conv and its BatchNormalization.
struct Fold {
    conv: usize,
    batch_norm: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl OnnxModel {
    /// Merge inference-mode BatchNormalization nodes into the listed Conv weights.
    ///
    /// The Conv takes over the BatchNormalization output name, so tensor names that
    /// remain in the graph keep their meaning. Pairs that cannot be merged exactly are
    /// left unchanged: shared weights, a Conv output with other consumers, training mode,
    /// or parameters that are not matching FP32 initializers. Returns the merged count.
    ///
    /// Expects a graph accepted by `calibration_plan` (no subgraphs or duplicate names).
    pub(crate) fn fold_batch_norm(&mut self, conv_weights: &HashSet<String>) -> usize {
        let Some(graph) = self.proto.graph.as_mut() else {
            return 0;
        };
        let uses = count_uses(graph);
        let folds = plan(graph, conv_weights, &uses);
        let mut names: HashSet<String> = graph
            .initializer
            .iter()
            .map(|t| t.name.clone())
            .chain(graph.input.iter().map(|v| v.name.clone()))
            .chain(graph.node.iter().flat_map(|n| n.output.iter().cloned()))
            .collect();
        let mut released: HashSet<String> = HashSet::new();
        for fold in &folds {
            let weight_name = graph.node[fold.conv].input[1].clone();
            if let Some(tensor) = graph.initializer.iter_mut().find(|t| t.name == weight_name) {
                set_f32(tensor, &fold.weight);
            }
            // A new tensor, because the old bias may be shared with other nodes.
            let mut bias_name = format!("{weight_name}_bn_bias");
            while !names.insert(bias_name.clone()) {
                bias_name.push('_');
            }
            let mut bias = TensorProto {
                name: bias_name.clone(),
                dims: vec![fold.bias.len() as i64],
                data_type: DataType::Float as i32,
                ..Default::default()
            };
            set_f32(&mut bias, &fold.bias);
            graph.initializer.push(bias);

            let batch_norm = &graph.node[fold.batch_norm];
            released.extend(batch_norm.input[1..].iter().cloned());
            let output = batch_norm.output[0].clone();
            let conv = &mut graph.node[fold.conv];
            released.extend(conv.input.drain(2..));
            conv.input.push(bias_name);
            released.insert(std::mem::replace(&mut conv.output[0], output));
        }
        let batch_norms = folds.iter().map(|f| f.batch_norm).collect();
        remove_nodes(graph, &batch_norms, released);
        folds.len()
    }
}

/// Remove nodes by index, and those of the `released` tensors that nothing uses anymore.
pub(super) fn remove_nodes(
    graph: &mut GraphProto,
    nodes: &HashSet<usize>,
    mut released: HashSet<String>,
) {
    let mut index = 0;
    graph.node.retain(|_| {
        index += 1;
        !nodes.contains(&(index - 1))
    });
    // Callers can no longer replace these values, even if another node still reads them.
    graph.input.retain(|v| !released.contains(&v.name));
    let uses = count_uses(graph);
    released.retain(|name| !uses.contains_key(name));
    graph.node.retain(|n| {
        n.op_type != "Constant" || !n.output.iter().any(|output| released.contains(output))
    });
    graph.initializer.retain(|t| !released.contains(&t.name));
    graph.value_info.retain(|v| !released.contains(&v.name));
}

pub(super) fn count_uses(graph: &GraphProto) -> HashMap<String, usize> {
    let mut uses = HashMap::new();
    let outputs = graph.output.iter().map(|o| &o.name);
    for name in graph.node.iter().flat_map(|n| &n.input).chain(outputs) {
        *uses.entry(name.clone()).or_insert(0) += 1;
    }
    uses
}

fn plan(
    graph: &GraphProto,
    conv_weights: &HashSet<String>,
    uses: &HashMap<String, usize>,
) -> Vec<Fold> {
    let tensors: HashMap<&str, &TensorProto> = graph
        .initializer
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();
    let convs: HashMap<&str, usize> = graph
        .node
        .iter()
        .enumerate()
        .filter(|(_, n)| n.op_type == "Conv" && n.output.len() == 1)
        .map(|(i, n)| (n.output[0].as_str(), i))
        .collect();
    let vector = |name: &str, channels: usize| {
        let tensor = tensors.get(name)?;
        (tensor.dims == [channels as i64]).then(|| f32_values(tensor))?
    };
    let try_fold = |batch_norm: usize, node: &NodeProto| -> Option<Fold> {
        if !is_inference_batch_norm(node) {
            return None;
        }
        let conv = *convs.get(node.input[0].as_str())?;
        let conv_node = &graph.node[conv];
        let weight_name = conv_node.input.get(1)?;
        if !conv_weights.contains(weight_name)
            || uses.get(weight_name) != Some(&1)
            || uses.get(&conv_node.output[0]) != Some(&1)
        {
            return None;
        }
        let weight_tensor = tensors.get(weight_name.as_str())?;
        let mut weight = f32_values(weight_tensor)?;
        let channels = usize::try_from(*weight_tensor.dims.first()?).ok()?;
        if channels == 0 || weight.is_empty() {
            return None;
        }
        let scale = vector(&node.input[1], channels)?;
        let offset = vector(&node.input[2], channels)?;
        let mean = vector(&node.input[3], channels)?;
        let variance = vector(&node.input[4], channels)?;
        let mut bias = match conv_node.input.get(2).filter(|n| !n.is_empty()) {
            Some(name) => vector(name, channels)?,
            None => vec![0.0; channels],
        };
        let epsilon = node
            .attribute
            .iter()
            .find(|a| a.name == "epsilon")
            .map_or(1e-5, |a| a.f);
        let per_channel = weight.len() / channels;
        for (c, values) in weight.chunks_exact_mut(per_channel).enumerate() {
            let factor = f64::from(scale[c]) / (f64::from(variance[c]) + f64::from(epsilon)).sqrt();
            for value in values {
                *value = (f64::from(*value) * factor) as f32;
            }
            bias[c] =
                ((f64::from(bias[c]) - f64::from(mean[c])) * factor + f64::from(offset[c])) as f32;
        }
        weight
            .iter()
            .chain(&bias)
            .all(|v| v.is_finite())
            .then_some(Fold {
                conv,
                batch_norm,
                weight,
                bias,
            })
    };
    graph
        .node
        .iter()
        .enumerate()
        .filter_map(|(i, n)| try_fold(i, n))
        .collect()
}

fn is_inference_batch_norm(node: &NodeProto) -> bool {
    node.op_type == "BatchNormalization"
        && node.input.len() == 5
        && node.output.first().is_some_and(|o| !o.is_empty())
        && node.output[1..].iter().all(String::is_empty)
        && !node
            .attribute
            .iter()
            .any(|a| a.name == "training_mode" && a.i != 0)
}

/// Inline FP32 values, or `None` if the type or payload does not match the shape.
pub(super) fn f32_values(tensor: &TensorProto) -> Option<Vec<f32>> {
    if tensor.data_type != DataType::Float as i32 {
        return None;
    }
    let count = tensor.dims.iter().try_fold(1usize, |n, &d| {
        usize::try_from(d).ok().and_then(|d| n.checked_mul(d))
    })?;
    let values: Vec<f32> = if tensor.raw_data.is_empty() {
        tensor.float_data.clone()
    } else {
        let (chunks, rest) = tensor.raw_data.as_chunks::<4>();
        if !rest.is_empty() {
            return None;
        }
        chunks.iter().copied().map(f32::from_le_bytes).collect()
    };
    (values.len() == count).then_some(values)
}

fn set_f32(tensor: &mut TensorProto, values: &[f32]) {
    tensor.float_data.clear();
    tensor.raw_data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::onnx_proto::{AttributeProto, ModelProto, ValueInfoProto};

    pub(in super::super) fn tensor(name: &str, dims: &[i64], values: &[f32]) -> TensorProto {
        TensorProto {
            name: name.into(),
            dims: dims.to_vec(),
            data_type: DataType::Float as i32,
            float_data: values.to_vec(),
            ..Default::default()
        }
    }

    pub(in super::super) fn node(op: &str, inputs: &[&str], output: &str) -> NodeProto {
        NodeProto {
            op_type: op.into(),
            input: inputs.iter().map(|s| s.to_string()).collect(),
            output: vec![output.into()],
            ..Default::default()
        }
    }

    pub(in super::super) fn info(name: &str) -> ValueInfoProto {
        ValueInfoProto {
            name: name.into(),
            ..Default::default()
        }
    }

    /// X -> Conv(W, bias) -> C -> BatchNormalization -> Y, two output channels.
    fn graph() -> GraphProto {
        GraphProto {
            // Older exports also list initializers as inputs.
            input: ["X", "W", "scale", "offset", "mean", "var"]
                .map(info)
                .into(),
            output: vec![info("Y")],
            value_info: vec![info("C")],
            initializer: vec![
                tensor("W", &[2, 1, 1, 2], &[1.0, 2.0, 3.0, -4.0]),
                tensor("bias", &[2], &[0.5, -1.0]),
                tensor("scale", &[2], &[2.0, 3.0]),
                tensor("offset", &[2], &[0.25, 1.0]),
                tensor("mean", &[2], &[1.5, -2.0]),
                tensor("var", &[2], &[3.0, 8.0]),
            ],
            node: vec![
                node("Conv", &["X", "W", "bias"], "C"),
                NodeProto {
                    attribute: vec![AttributeProto {
                        name: "epsilon".into(),
                        f: 1.0,
                        ..Default::default()
                    }],
                    ..node(
                        "BatchNormalization",
                        &["C", "scale", "offset", "mean", "var"],
                        "Y",
                    )
                },
            ],
            ..Default::default()
        }
    }

    fn fold(graph: GraphProto) -> (usize, GraphProto) {
        let mut model = OnnxModel {
            proto: ModelProto {
                graph: Some(graph),
                ..Default::default()
            },
            dropped: Default::default(),
        };
        let count = model.fold_batch_norm(&HashSet::from(["W".to_string()]));
        (count, model.proto.graph.unwrap())
    }

    #[test]
    fn merges_weights_bias_and_names() {
        let (count, g) = fold(graph());
        assert_eq!(count, 1);
        assert_eq!(g.node.len(), 1);
        assert_eq!(g.node[0].input, ["X", "W", "W_bn_bias"]);
        assert_eq!(g.node[0].output, ["Y"]);
        // Factors are 2/sqrt(3+1) = 1 and 3/sqrt(8+1) = 1.
        let values = |name: &str| {
            f32_values(g.initializer.iter().find(|t| t.name == name).unwrap()).unwrap()
        };
        assert_eq!(values("W"), [1.0, 2.0, 3.0, -4.0]);
        // (0.5 - 1.5) * 1 + 0.25 and (-1 + 2) * 1 + 1.
        assert_eq!(values("W_bn_bias"), [-0.75, 2.0]);
        assert_eq!(g.initializer.len(), 2);
        let inputs: Vec<_> = g.input.iter().map(|v| v.name.as_str()).collect();
        assert_eq!(inputs, ["X", "W"]);
        assert!(g.value_info.is_empty());
    }

    #[test]
    fn scales_each_channel_and_handles_a_missing_bias() {
        let mut g = graph();
        g.node[0].input.truncate(2);
        g.initializer[2].float_data = vec![4.0, -1.5];
        let (count, g) = fold(g);
        assert_eq!(count, 1);
        // Factors are 4/2 = 2 and -1.5/3 = -0.5.
        assert_eq!(
            f32_values(&g.initializer[0]).unwrap(),
            [2.0, 4.0, -1.5, 2.0]
        );
        let bias = g.initializer.iter().find(|t| t.name == "W_bn_bias");
        assert_eq!(f32_values(bias.unwrap()).unwrap(), [-2.75, 0.0]);
    }

    #[test]
    fn keeps_shared_parameters_and_avoids_name_collisions() {
        let mut g = graph();
        g.node.push(node("Add", &["bias", "mean"], "Z"));
        g.output.push(info("Z"));
        g.initializer.push(tensor("W_bn_bias", &[1], &[42.0]));
        let (count, g) = fold(g);
        assert_eq!(count, 1);
        assert_eq!(g.node[0].input[2], "W_bn_bias_");
        for (name, values) in [
            ("bias", vec![0.5, -1.0]),
            ("mean", vec![1.5, -2.0]),
            ("W_bn_bias", vec![42.0]),
        ] {
            let t = g.initializer.iter().find(|t| t.name == name).unwrap();
            assert_eq!(f32_values(t).unwrap(), values);
        }
    }

    #[test]
    fn leaves_unsafe_pairs_unchanged() {
        type Change = fn(&mut GraphProto);
        let changes: [(&str, Change); 9] = [
            ("Conv output is public", |g| g.output.push(info("C"))),
            ("Conv output has another consumer", |g| {
                g.node.push(node("Relu", &["C"], "Z"))
            }),
            ("weight is shared", |g| {
                g.node.push(node("Conv", &["X", "W"], "Z"))
            }),
            ("weight is not selected", |g| {
                g.initializer[0].name = "V".into();
                g.node[0].input[1] = "V".into();
            }),
            ("training mode", |g| {
                g.node[1].attribute.push(AttributeProto {
                    name: "training_mode".into(),
                    i: 1,
                    ..Default::default()
                })
            }),
            ("training outputs", |g| {
                g.node[1].output.push("running".into())
            }),
            ("computed parameter", |g| {
                g.initializer.retain(|t| t.name != "scale");
            }),
            ("wrong channel count", |g| {
                g.initializer[4] = tensor("mean", &[1], &[1.0]);
            }),
            ("non-finite result", |g| {
                g.initializer[5].float_data[0] = -5.0
            }),
        ];
        for (reason, change) in changes {
            let mut g = graph();
            change(&mut g);
            assert_eq!(fold(g.clone()), (0, g), "{reason}");
        }
    }
}
