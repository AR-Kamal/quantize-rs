//! Decides which operators read the quantized value of a tensor, and which its FP32 value.
//!
//! Rounding costs precision, so it has to gain something: an operator only reads a quantized
//! value if that lets it, or the operator before it, run on integers.

use super::batch_norm::count_uses;
use crate::onnx_proto::{GraphProto, NodeProto};
use std::collections::HashSet;

/// The tensors that get a QDQ pair around the selected operators, and their readers.
pub(super) struct QuantizedEdges {
    /// Only the quantized value exists: DequantizeLinear takes over the name of the tensor. All
    /// readers get it, including the model outputs.
    pub(super) outputs: HashSet<String>,
    /// These keep their FP32 value under the old name.
    pub(super) inputs: HashSet<String>,
    /// Node inputs, as node and input position, that read the quantized value of `inputs`.
    pub(super) reads: HashSet<(usize, usize)>,
}

impl QuantizedEdges {
    /// `rectified` tensors lost their ReLU, so only their quantized value is right. Without
    /// `share`, nothing but the selected operators reads the quantized value of their inputs.
    pub(super) fn new(
        graph: &GraphProto,
        selected: impl Fn(&NodeProto) -> bool,
        rectified: &HashSet<String>,
        share: bool,
    ) -> Self {
        let selected_nodes = || graph.node.iter().filter(|n| selected(n));
        let mut outputs = rectified.clone();
        outputs.extend(selected_nodes().map(|n| n.output[0].clone()));
        let mut inputs: HashSet<_> = selected_nodes().map(|n| n.input[0].clone()).collect();
        inputs.retain(|edge| !outputs.contains(edge));
        let mut edges = Self {
            outputs,
            inputs,
            reads: HashSet::new(),
        };
        edges.reads = edges.quantized_reads(graph, selected, share);
        edges
    }

    fn quantized_reads(
        &self,
        graph: &GraphProto,
        selected: impl Fn(&NodeProto) -> bool,
        share: bool,
    ) -> HashSet<(usize, usize)> {
        let integer = self.integer_nodes(graph, &selected);
        let averaging = averaging_nodes(graph);
        // A Conv that was not selected keeps its precise input.
        let needs_float = |index: usize, slot: usize| {
            let node = &graph.node[index];
            !selected(node)
                && (node.op_type == "Conv"
                    || averaging.contains(&index)
                    || is_sensitive(node, slot))
        };
        let nodes = || graph.node.iter().enumerate();
        let reads = || {
            nodes().flat_map(|(index, node)| {
                let inputs = node.input.iter().enumerate();
                inputs.map(move |(slot, input)| (index, slot, input))
            })
        };
        // Results of integer operators, as long as nothing needs the FP32 value.
        let mut integer_results: HashSet<&String> = nodes()
            .filter(|(index, _)| integer.contains(index))
            .flat_map(|(_, node)| &node.output)
            .collect();
        for output in &graph.output {
            integer_results.remove(&output.name);
        }
        for (index, slot, input) in reads() {
            if needs_float(index, slot) {
                integer_results.remove(input);
            }
        }
        reads()
            .filter(|(_, _, input)| self.inputs.contains(*input))
            .filter(|&(index, slot, input)| {
                if selected(&graph.node[index]) {
                    return slot == 0;
                }
                let gains = integer.contains(&index) || integer_results.contains(input);
                share && gains && !needs_float(index, slot)
            })
            .map(|(index, slot, _)| (index, slot))
            .collect()
    }

    /// Nodes that ONNX Runtime can run on integers.
    fn integer_nodes(
        &self,
        graph: &GraphProto,
        selected: impl Fn(&NodeProto) -> bool,
    ) -> HashSet<usize> {
        let quantized = |name| self.inputs.contains(name) || self.outputs.contains(name);
        // Tensors that only passes_on operators separate from the quantized one before them.
        let mut before: HashSet<&String> = HashSet::new();
        for node in graph.node.iter().filter(|n| passes_on(n)) {
            let mut data = data_inputs(node).iter();
            if data.any(|input| quantized(input) || before.contains(input)) {
                before.extend(&node.output);
            }
        }
        // The same for the quantized tensor after them.
        let mut after: HashSet<&String> = HashSet::new();
        let mut nodes = HashSet::new();
        for (index, node) in graph.node.iter().enumerate().rev() {
            let data = data_inputs(node);
            let mut results = node.output.iter();
            let has_result = results.any(|o| quantized(o) || after.contains(o));
            let has_data = data.iter().all(|i| quantized(i) || before.contains(i));
            if selected(node) || (has_integer_version(node) && has_data && has_result) {
                nodes.insert(index);
                after.extend(data);
            } else if passes_on(node) && has_result {
                after.extend(data);
            }
        }
        nodes
    }
}

/// Whether ONNX Runtime moves a QDQ pair from one side of this operator to the other, or removes
/// the operator when it loads the model.
fn passes_on(node: &NodeProto) -> bool {
    matches!(
        node.op_type.as_str(),
        "Dropout" | "Identity" | "MaxPool" | "Reshape" | "Squeeze" | "Transpose" | "Unsqueeze"
    )
}

/// Whether ONNX Runtime runs this operator on integers if its data and its result are quantized.
/// AveragePool is missing on purpose: see [`averaging_nodes`].
fn has_integer_version(node: &NodeProto) -> bool {
    let arithmetic = matches!(
        node.op_type.as_str(),
        "Add" | "GlobalAveragePool" | "LeakyRelu" | "Mul" | "Sigmoid" | "Softmax"
    );
    let selection = matches!(
        node.op_type.as_str(),
        "Concat" | "Gather" | "Resize" | "Split"
    );
    passes_on(node) || arithmetic || selection
}

/// The inputs that have to be quantized for an integer version. The others are settings.
fn data_inputs(node: &NodeProto) -> &[String] {
    match node.op_type.as_str() {
        "Add" | "Concat" | "Mul" => &node.input,
        _ => node.input.get(..1).unwrap_or_default(),
    }
}

/// Whether rounding a small value, above all to zero, can change the result completely.
fn is_sensitive(node: &NodeProto, slot: usize) -> bool {
    match node.op_type.as_str() {
        "Equal" | "Greater" | "GreaterOrEqual" | "Less" | "LessOrEqual" => true,
        "Log" | "Pow" | "Reciprocal" => true,
        "Div" => slot == 1,
        _ => false,
    }
}

/// AveragePool nodes and those that hand their data to one.
///
/// The integer AveragePool of ONNX Runtime is much slower than the FP32 one, so none of these
/// may read a quantized value. ONNX Runtime removes Dropout and Identity, and moves integers
/// through a MaxPool if nothing else reads its result.
pub(super) fn averaging_nodes(graph: &GraphProto) -> HashSet<usize> {
    let uses = count_uses(graph);
    let mut averaged: HashSet<&String> = HashSet::new();
    let mut nodes = HashSet::new();
    for (index, node) in graph.node.iter().enumerate().rev() {
        let (Some(input), Some(output)) = (node.input.first(), node.output.first()) else {
            continue;
        };
        let averages = match node.op_type.as_str() {
            "AveragePool" => true,
            "Dropout" | "Identity" => averaged.contains(output),
            "MaxPool" => averaged.contains(output) && uses.get(output) == Some(&1),
            _ => false,
        };
        if averages {
            averaged.insert(input);
            nodes.insert(index);
        }
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::super::batch_norm::tests::{info, node};
    use super::*;

    /// Which of the `nodes` read the quantized value of a tensor that also has an FP32 value. The
    /// Conv nodes with the weight `W` are selected, and `outputs` are the outputs of the model.
    fn readers(nodes: Vec<NodeProto>, outputs: &[&str]) -> Vec<String> {
        let graph = GraphProto {
            input: vec![info("X")],
            output: outputs.iter().map(|o| info(o)).collect(),
            node: nodes,
            ..Default::default()
        };
        let selected = |n: &NodeProto| n.op_type == "Conv" && n.input[1] == "W";
        let names = |share: bool| {
            let edges = QuantizedEdges::new(&graph, selected, &HashSet::new(), share);
            let mut names: Vec<_> = edges
                .reads
                .into_iter()
                .map(|(index, slot)| format!("{}.{slot}", graph.node[index].output[0]))
                .collect();
            names.sort();
            names
        };
        let mut only_selected = names(false);
        only_selected.retain(|read| !names(true).contains(read));
        assert_eq!(only_selected, [""; 0]);
        names(true)
    }

    fn conv(input: &str, output: &str) -> NodeProto {
        node("Conv", &[input, "W"], output)
    }

    #[test]
    fn a_skip_connection_reads_integers_only_if_it_runs_on_them() {
        // MobileNetV2: the sum is quantized for the next Conv, so Add runs on integers.
        let block = |second: &str| {
            vec![
                conv("X", "a"),
                conv("a", "b"),
                node("Add", &["a", "b"], "s"),
                conv("s", "c"),
                node("Add", &["s", second], "t"),
                conv("t", "Y"),
            ]
        };
        assert_eq!(readers(block("c"), &["Y"]), ["Y.0", "a.0", "c.0", "t.0"]);
        // The other summand stays FP32, so the second Add cannot. But the first one could not
        // either if the second one read its FP32 value.
        let mut nodes = block("n");
        nodes.insert(4, node("LayerNormalization", &["c"], "n"));
        let first_add_runs_on_integers = ["Y.0", "a.0", "c.0", "t.0"];
        assert_eq!(readers(nodes.clone(), &["Y"]), first_add_runs_on_integers);
        // Like that everywhere, as in ConvNeXt, no Add gains anything.
        nodes[2].input[1] = "f".into();
        nodes.insert(2, node("LayerNormalization", &["b"], "f"));
        assert_eq!(readers(nodes, &["Y"]), ["Y.0", "a.0", "c.0"]);
    }

    #[test]
    fn a_skip_connection_from_the_model_input_stays_precise() {
        let network = |last: NodeProto| vec![conv("X", "a"), conv("a", "b"), last];
        // Networks that remove noise or enlarge images end like this.
        for last in [
            node("Add", &["X", "b"], "Y"),
            node("Sub", &["X", "b"], "Y"),
            node("Concat", &["X", "b"], "Y"),
        ] {
            assert_eq!(readers(network(last), &["Y"]), ["a.0"]);
        }
        // Here, Concat runs on integers because a Conv follows.
        let mut nodes = network(node("Concat", &["X", "b"], "c"));
        nodes.push(conv("c", "Y"));
        assert_eq!(readers(nodes.clone(), &["Y"]), ["Y.0", "a.0", "c.0"]);
        // It also does if only the shape changes in between, on either side.
        nodes[2].input[0] = "r".into();
        nodes.insert(2, node("Reshape", &["X", "shape"], "r"));
        nodes[4].input[0] = "d".into();
        nodes.insert(4, node("MaxPool", &["c"], "d"));
        assert_eq!(readers(nodes, &["Y"]), ["Y.0", "a.0", "r.0"]);
    }

    #[test]
    fn one_reader_that_needs_the_precise_value_frees_the_others() {
        // The result of the Add is quantized for a Conv and read twice more.
        let network = |last: NodeProto| {
            vec![
                conv("X", "a"),
                conv("a", "b"),
                node("Add", &["a", "b"], "s"),
                conv("s", "Y"),
                node("Tanh", &["s"], "Z"),
                last,
            ]
        };
        let outputs = ["Y", "Z", "V"];
        let shared = readers(network(node("Exp", &["s"], "V")), &outputs);
        assert_eq!(shared, ["V.0", "Y.0", "Z.0", "a.0"]);
        for last in [
            node("Log", &["s"], "V"),
            node("Div", &["b", "s"], "V"),
            node("Greater", &["s", "limit"], "V"),
            node("AveragePool", &["s"], "V"),
            node("Conv", &["s", "excluded"], "V"),
        ] {
            let context = last.op_type.clone();
            let precise = readers(network(last), &outputs);
            assert_eq!(precise, ["Y.0", "a.0"], "{context}");
        }
        // Dividing the value itself is harmless.
        let numerator = readers(network(node("Div", &["s", "b"], "V")), &outputs);
        assert_eq!(numerator, shared);
        // A model output is FP32 as well.
        let last = node("Exp", &["s"], "V");
        assert_eq!(
            readers(network(last), &["Y", "Z", "V", "s"]),
            ["Y.0", "a.0"]
        );
    }

    #[test]
    fn data_for_average_pool_stays_fp32() {
        let network = |middle: &str, pooled: &str| GraphProto {
            output: vec![info("Y")],
            node: vec![
                node(middle, &["X"], "m"),
                node("AveragePool", &["m"], "Y"),
                node("Conv", &[pooled, "W"], "Z"),
            ],
            ..Default::default()
        };
        let nodes = |graph: GraphProto| {
            let mut nodes: Vec<_> = averaging_nodes(&graph).into_iter().collect();
            nodes.sort();
            nodes
        };
        for middle in ["Dropout", "Identity"] {
            assert_eq!(nodes(network(middle, "X")), [0, 1], "{middle}");
            assert_eq!(nodes(network(middle, "m")), [0, 1], "{middle}");
        }
        assert_eq!(nodes(network("MaxPool", "X")), [0, 1]);
        // With another reader, as in Inception v3, ONNX Runtime does not move the integers.
        assert_eq!(nodes(network("MaxPool", "m")), [1]);
        assert_eq!(nodes(network("Relu", "X")), [1]);
    }
}
