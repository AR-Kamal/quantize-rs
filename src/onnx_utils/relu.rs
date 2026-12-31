//! Removes ReLU nodes that the activation quantization after them makes redundant.

use super::{
    batch_norm::{count_uses, remove_nodes},
    opset::constant_values,
    OnnxModel,
};
use crate::onnx_proto::{GraphProto, NodeProto};
use std::collections::{HashMap, HashSet};

/// One ReLU and the node output that replaces it.
struct Removal {
    relu: usize,
    producer: usize,
    slot: usize,
}

impl OnnxModel {
    /// Remove Relu and ReLU6 nodes whose output is quantized next, and return the output names.
    ///
    /// Integers that represent zero to at most the ReLU6 limit cut off the same values, and
    /// runtimes run a Conv on integers only if its output is quantized directly. The node before
    /// the ReLU takes over the output name, so tensor names that remain keep their meaning
    /// once the caller has quantized every returned tensor with a range that starts at zero.
    ///
    /// A ReLU stays if its input has other consumers or is a model output, or if its output is
    /// read by AveragePool, which should not run on integers. After a node other than a
    /// selected Conv it also stays if its output has to remain floating point.
    ///
    /// Expects a graph accepted by `calibration_plan` (no subgraphs or duplicate names).
    pub(crate) fn remove_redundant_relus(
        &mut self,
        conv_weights: &HashSet<String>,
    ) -> HashSet<String> {
        let Some(graph) = self.proto.graph.as_mut() else {
            return HashSet::new();
        };
        let removals = plan(graph, conv_weights);
        let mut rectified = HashSet::new();
        let mut released = HashSet::new();
        for removal in &removals {
            let relu = &graph.node[removal.relu];
            released.extend(relu.input.iter().cloned());
            let output = relu.output[0].clone();
            graph.node[removal.producer].output[removal.slot].clone_from(&output);
            rectified.insert(output);
        }
        let relus = removals.iter().map(|r| r.relu).collect();
        remove_nodes(graph, &relus, released);
        rectified
    }
}

fn plan(graph: &GraphProto, conv_weights: &HashSet<String>) -> Vec<Removal> {
    let selected = |n: &NodeProto| {
        n.op_type == "Conv" && n.input.get(1).is_some_and(|w| conv_weights.contains(w))
    };
    let uses = count_uses(graph);
    let mut producers = HashMap::new();
    let mut quantized = HashSet::new();
    let mut averaged = HashSet::new();
    let mut float: HashSet<&str> = graph.output.iter().map(|o| o.name.as_str()).collect();
    for (index, node) in graph.node.iter().enumerate() {
        for (slot, output) in node.output.iter().enumerate() {
            producers.insert(output.as_str(), (index, slot));
        }
        let inputs = node.input.iter().map(String::as_str);
        match node.op_type.as_str() {
            "Conv" if selected(node) => quantized.extend(inputs.take(1)),
            "Conv" => float.extend(inputs),
            "AveragePool" => averaged.extend(inputs),
            _ => {}
        }
    }
    let removal = |relu: usize, node: &NodeProto| {
        let (input, output) = (node.input.first()?, node.output.first()?.as_str());
        if !is_relu(graph, node) || uses.get(input) != Some(&1) {
            return None;
        }
        let &(producer, slot) = producers.get(input.as_str())?;
        let before = &graph.node[producer];
        let replaced = selected(before) || (quantized.contains(output) && !float.contains(output));
        // In a chain of ReLUs, only the first one can go: the others read its quantized output.
        let chained = matches!(before.op_type.as_str(), "Relu" | "Clip");
        (replaced && !chained && !averaged.contains(output)).then_some(Removal {
            relu,
            producer,
            slot,
        })
    };
    let nodes = graph.node.iter().enumerate();
    nodes.filter_map(|(i, n)| removal(i, n)).collect()
}

/// Relu, or a Clip from zero to a constant limit such as ReLU6.
fn is_relu(graph: &GraphProto, node: &NodeProto) -> bool {
    // No values if the limit is absent, None if it is not a constant.
    let limit = |slot: usize| match node.input.get(slot) {
        Some(name) if !name.is_empty() => constant_values(graph, name),
        _ => Some(vec![]),
    };
    match node.op_type.as_str() {
        "Relu" => true,
        "Clip" => {
            limit(1).is_some_and(|min| min == [0.0])
                && limit(2).is_some_and(|max| max.iter().all(|&value| value > 0.0))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::super::batch_norm::tests::{info, node, tensor};
    use super::*;
    use crate::onnx_proto::{AttributeProto, ModelProto};

    /// X -> Conv(W) -> C -> Relu -> R -> Conv(V) -> Y
    fn graph() -> GraphProto {
        GraphProto {
            input: vec![info("X")],
            output: vec![info("Y")],
            value_info: vec![info("C"), info("R")],
            initializer: ["W", "V", "U"].map(|w| tensor(w, &[1; 4], &[1.0])).into(),
            node: vec![
                node("Conv", &["X", "W"], "C"),
                node("Relu", &["C"], "R"),
                node("Conv", &["R", "V"], "Y"),
            ],
            ..Default::default()
        }
    }

    /// Clip with `zero` from a Constant node and `six` from an initializer.
    fn relu6_graph() -> GraphProto {
        let mut g = graph();
        g.initializer.push(tensor("six", &[], &[6.0]));
        g.node[1] = node("Clip", &["C", "zero", "six"], "R");
        let zero = NodeProto {
            attribute: vec![AttributeProto {
                name: "value".into(),
                t: Some(tensor("", &[], &[0.0])),
                ..Default::default()
            }],
            ..node("Constant", &[], "zero")
        };
        g.node.insert(1, zero);
        g
    }

    /// Names of the tensors that lost their ReLU, with the Conv weights W and V selected.
    fn remove(graph: GraphProto) -> (Vec<String>, GraphProto) {
        remove_for(graph, &["W", "V"])
    }

    fn remove_for(graph: GraphProto, weights: &[&str]) -> (Vec<String>, GraphProto) {
        let mut model = OnnxModel {
            proto: ModelProto {
                graph: Some(graph),
                ..Default::default()
            },
            dropped: Default::default(),
        };
        let weights = weights.iter().map(|w| w.to_string()).collect();
        let mut names: Vec<_> = model.remove_redundant_relus(&weights).into_iter().collect();
        names.sort();
        (names, model.proto.graph.unwrap())
    }

    #[test]
    fn the_node_before_takes_over_the_output() {
        let conv = [
            node("Conv", &["X", "W"], "R"),
            node("Conv", &["R", "V"], "Y"),
        ];
        let (names, g) = remove(graph());
        assert_eq!(names, ["R"]);
        assert_eq!(g.node, conv);
        assert_eq!(g.value_info, [info("R")]);
        // A Clip goes together with its constants.
        let (names, g) = remove(relu6_graph());
        assert_eq!(names, ["R"]);
        assert_eq!(g.node, conv);
        assert!(g.initializer.iter().all(|t| t.name != "six"));
        // Without an upper limit it is a plain ReLU.
        let mut no_limit = relu6_graph();
        no_limit.node[2].input.truncate(2);
        assert_eq!(remove(no_limit).0, ["R"]);
    }

    #[test]
    fn relus_after_other_operators_go_if_a_selected_conv_reads_them() {
        let mut g = graph();
        g.node[0] = node("Add", &["X", "X"], "C");
        g.node.push(node("Mul", &["R", "R"], "Z"));
        let (names, after) = remove(g.clone());
        assert_eq!(names, ["R"]);
        assert_eq!(after.node[0], node("Add", &["X", "X"], "R"));
        // Without that Conv nothing quantizes the output, so the ReLU is needed.
        assert_eq!(remove_for(g.clone(), &["W"]), (vec![], g));
    }

    #[test]
    fn a_quantized_conv_does_not_keep_its_relu_for_other_readers() {
        // These read a quantized value with or without the ReLU.
        let mut g = graph();
        g.output.push(info("R"));
        g.node.push(node("Conv", &["R", "U"], "Z"));
        g.node.push(node("GlobalAveragePool", &["R"], "P"));
        assert_eq!(remove(g).0, ["R"]);
    }

    #[test]
    fn shared_constants_and_later_relus_stay() {
        let mut g = relu6_graph();
        g.node.push(node("Clip", &["Y", "zero", "six"], "Z"));
        g.output.push(info("Y"));
        let (names, g) = remove(g);
        assert_eq!(names, ["R"]);
        let operators: Vec<_> = g.node.iter().map(|n| n.op_type.as_str()).collect();
        assert_eq!(operators, ["Conv", "Constant", "Conv", "Clip"]);
        assert!(g.initializer.iter().any(|t| t.name == "six"));

        let mut chain = graph();
        chain.node[2].input[0] = "S".into();
        chain.node.insert(2, node("Relu", &["R"], "S"));
        let (names, g) = remove(chain);
        assert_eq!(names, ["R"]);
        assert_eq!(g.node[1], node("Relu", &["R"], "S"));
    }

    #[test]
    fn keeps_relus_that_are_still_needed() {
        type Change = fn(&mut GraphProto);
        let changes: [(&str, Change); 10] = [
            ("the value before it is a model output", |g| {
                g.output.push(info("C"))
            }),
            ("the value before it has another reader", |g| {
                g.node.push(node("Add", &["C", "X"], "Z"))
            }),
            ("AveragePool reads the result", |g| {
                g.node.push(node("AveragePool", &["R"], "Z"))
            }),
            ("it follows the model input", |g| {
                g.node.remove(0);
                g.node[1].input[0] = "X".into();
            }),
            ("a model output needs the floating-point value", |g| {
                g.node[0].input[1] = "U".into();
                g.output.push(info("R"));
            }),
            ("an excluded Conv needs the floating-point value", |g| {
                g.node[0].input[1] = "U".into();
                g.node.push(node("Conv", &["R", "U"], "Z"));
            }),
            ("Clip has no lower limit", |g| {
                g.node[2].input[1].clear();
            }),
            ("Clip starts below zero", |g| {
                let zero = g.node[1].attribute[0].t.as_mut().unwrap();
                zero.float_data[0] = -1.0;
            }),
            ("the Clip limit is computed", |g| {
                g.node[2].input[2] = "X".into();
            }),
            ("the Clip limit is not positive", |g| {
                g.initializer[3].float_data[0] = 0.0;
            }),
        ];
        for (reason, change) in changes {
            let mut g = relu6_graph();
            change(&mut g);
            assert_eq!(remove(g.clone()), (vec![], g), "{reason}");
        }
    }
}
