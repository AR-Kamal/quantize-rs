//! Removes ReLU and Clip nodes that the activation quantization after them makes redundant.

use super::{
    batch_norm::{count_uses, remove_nodes},
    readers::{averaging_nodes, QuantizedEdges},
    replaced::{limits, makes_redundant, producers},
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
    /// A ReLU stays if its input has other consumers or is a model output, or if AveragePool
    /// averages its output, which should not run on integers. After a node other than a selected
    /// Conv it also stays if [`QuantizedEdges`] lets something read the FP32 value of its output.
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
    let mut removals = candidates(graph);
    // Without its ReLU, a tensor only has its quantized value. Each ReLU that has to stay can
    // change what is right for the others.
    loop {
        let after = without_relus(graph, &removals);
        let edges = QuantizedEdges::new(&after, selected, &HashSet::new(), true);
        let mut precise: HashSet<&String> = after.output.iter().map(|o| &o.name).collect();
        for (index, node) in after.node.iter().enumerate() {
            let inputs = node.input.iter().enumerate();
            let reads = inputs.filter(|(slot, _)| !edges.reads.contains(&(index, *slot)));
            precise.extend(reads.map(|(_, input)| input));
        }
        let before = removals.len();
        removals.retain(|removal| {
            let output = &graph.node[removal.relu].output[0];
            let replaced = edges.inputs.contains(output) && !precise.contains(output);
            edges.outputs.contains(output) || replaced
        });
        if removals.len() == before {
            return removals;
        }
    }
}

/// ReLUs that could be removed if their output is quantized.
fn candidates(graph: &GraphProto) -> Vec<Removal> {
    let uses = count_uses(graph);
    let mut producers = HashMap::new();
    for (index, node) in graph.node.iter().enumerate() {
        for (slot, output) in node.output.iter().enumerate() {
            producers.insert(output, (index, slot));
        }
    }
    let averaging = averaging_nodes(graph);
    let averaged: HashSet<_> = averaging.iter().map(|&i| &graph.node[i].input[0]).collect();
    let candidate = |relu: usize, node: &NodeProto| {
        let (input, output) = (node.input.first()?, node.output.first()?);
        if !is_relu(graph, node) || uses.get(input) != Some(&1) || averaged.contains(output) {
            return None;
        }
        let &(producer, slot) = producers.get(input)?;
        // In a chain of ReLUs, only the first one can go: the others read its quantized output.
        let chained = matches!(graph.node[producer].op_type.as_str(), "Relu" | "Clip");
        (!chained).then_some(Removal {
            relu,
            producer,
            slot,
        })
    };
    let nodes = graph.node.iter().enumerate();
    nodes.filter_map(|(i, n)| candidate(i, n)).collect()
}

/// Outline of the graph after the removals, without attributes and tensors.
fn without_relus(graph: &GraphProto, removals: &[Removal]) -> GraphProto {
    let outline = |node: &NodeProto| NodeProto {
        op_type: node.op_type.clone(),
        input: node.input.clone(),
        output: node.output.clone(),
        ..Default::default()
    };
    let mut nodes: Vec<_> = graph.node.iter().map(outline).collect();
    for removal in removals {
        let relu = std::mem::take(&mut nodes[removal.relu]);
        nodes[removal.producer].output[removal.slot].clone_from(&relu.output[0]);
    }
    GraphProto {
        node: nodes,
        output: graph.output.clone(),
        ..Default::default()
    }
}

/// Relu, or a Clip from zero to a constant limit such as ReLU6.
fn is_relu(graph: &GraphProto, node: &NodeProto) -> bool {
    limits(graph, node).is_some_and(|(min, max)| min == 0.0 && max > 0.0)
}

/// Let QuantizeLinear read the value before the Clip and Relu nodes that it makes redundant, and
/// remove those nodes.
///
/// ONNX Runtime does the same, but version 1.22 often cannot open the model afterwards: if a Clip
/// reads a model input, and after an operator that runs on integers if there are several such nodes
/// or if a limit lies less than half a step inside the range. A single Relu is safe and stays.
pub(super) fn remove_redundant_clips(graph: &mut GraphProto) {
    let uses = count_uses(graph);
    let producers = producers(graph);
    let mut sources = Vec::new();
    let mut nodes = HashSet::new();
    let mut released = HashSet::new();
    for (index, quantize) in graph.node.iter().enumerate() {
        if quantize.op_type != "QuantizeLinear" {
            continue;
        }
        let mut tensor = &quantize.input[0];
        let mut between = Vec::new();
        while let Some(&(position, node)) = producers.get(tensor.as_str()) {
            let read_once = uses.get(tensor) == Some(&1);
            if !read_once || !makes_redundant(quantize, graph, node, graph) {
                break;
            }
            between.push((position, node));
            tensor = &node.input[0];
        }
        let has_clip = between.iter().any(|(_, node)| node.op_type == "Clip");
        if has_clip || between.len() > 1 {
            sources.push((index, tensor.clone()));
            for (position, node) in between {
                nodes.insert(position);
                released.extend(node.output.iter().chain(&node.input[1..]).cloned());
            }
        }
    }
    if nodes.is_empty() {
        return;
    }
    for (index, source) in sources {
        graph.node[index].input[0] = source;
    }
    remove_nodes(graph, &nodes, released);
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
        let (names, after) = remove(g.clone());
        assert_eq!(names, ["R"]);
        assert_eq!(after.node[0], node("Add", &["X", "X"], "R"));
        // Without that Conv nothing quantizes the output, so the ReLU is needed.
        assert_eq!(remove_for(g.clone(), &["W"]), (vec![], g));
    }

    #[test]
    fn a_relu_stays_if_that_keeps_another_reader_precise() {
        // Only the Conv gains from a quantized value, so the Mul would lose precision for nothing.
        let mut g = graph();
        g.node[0] = node("Sub", &["X", "mean"], "C");
        g.node.push(node("Mul", &["R", "R"], "Z"));
        assert_eq!(remove(g.clone()), (vec![], g));
        // In ResNet, all readers of a sum get the quantized value, so that Add runs on integers.
        let mut resnet = graph();
        let block = |shortcut: &str, sum: &str, result: &str| {
            let [a, b] = [format!("{sum}_a"), format!("{sum}_b")];
            vec![
                node("Conv", &[shortcut, "W"], &a),
                node("Conv", &[&a, "V"], &b),
                node("Add", &[shortcut, &b], sum),
                node("Relu", &[sum], result),
            ]
        };
        let blocks = [block("R", "S", "T"), block("T", "U", "V1")].concat();
        resnet.node.splice(2.., blocks);
        resnet.node.push(node("GlobalAveragePool", &["V1"], "Y"));
        let mut names = remove(resnet.clone()).0;
        assert_eq!(names, ["R", "T"], "nothing quantizes the last result");
        resnet.node.push(node("Conv", &["V1", "W"], "Z"));
        names = remove(resnet.clone()).0;
        assert_eq!(names, ["R", "T", "V1"]);
        resnet.node.push(node("Log", &["T"], "L"));
        names = remove(resnet).0;
        assert_eq!(names, ["R", "V1"]);
    }

    #[test]
    fn relus_that_depend_on_each_other_stay_together() {
        // The Add gains from the quantized `T` only if its own ReLU goes as well.
        let mut g = graph();
        g.node = vec![
            node("Sub", &["X", "mean"], "C"),
            node("Relu", &["C"], "T"),
            node("Conv", &["T", "W"], "a"),
            node("Add", &["T", "a"], "S"),
            node("Relu", &["S"], "R"),
            node("Conv", &["R", "V"], "Y"),
        ];
        assert_eq!(remove(g.clone()).0, ["R", "T"]);
        g.node.push(node("Log", &["R"], "L"));
        assert_eq!(remove(g.clone()), (vec![], g));
    }

    #[test]
    fn a_quantized_conv_does_not_keep_its_relu_for_other_readers() {
        // These read a quantized value with or without the ReLU.
        let mut g = graph();
        g.output.push(info("R"));
        g.node.push(node("Conv", &["R", "U"], "Z"));
        g.node.push(node("GlobalAveragePool", &["R"], "P"));
        g.node.push(node("Log", &["R"], "L"));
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
        let changes: [(&str, Change); 13] = [
            ("the value before it is a model output", |g| {
                g.output.push(info("C"))
            }),
            ("the value before it has another reader", |g| {
                g.node.push(node("Add", &["C", "X"], "Z"))
            }),
            ("AveragePool reads the result", |g| {
                g.node.push(node("AveragePool", &["R"], "Z"))
            }),
            ("AveragePool reads the result behind Dropout", |g| {
                g.node.push(node("Dropout", &["R"], "D"));
                g.node.push(node("AveragePool", &["D"], "Z"));
            }),
            ("AveragePool reads the result behind MaxPool", |g| {
                g.node.push(node("Identity", &["R"], "I"));
                g.node.push(node("MaxPool", &["I"], "M"));
                g.node.push(node("AveragePool", &["M"], "Z"));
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
            ("a logarithm needs the floating-point value", |g| {
                g.node[0].input[1] = "U".into();
                g.node.push(node("Log", &["R"], "Z"));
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
