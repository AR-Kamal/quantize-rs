#![cfg(feature = "calibration")]
//! Real tract inference and graph serialization; no downloaded model needed.
use prost::Message;
use quantize_rs::calibration::methods::{ActivationType, CalibrationMethod};
use quantize_rs::onnx_proto::{self as pb, tensor_proto::DataType};
use quantize_rs::{
    quantize_static, quantize_static_with_options, quantize_static_with_report, CalibrationDataset,
    CalibrationReport, OnnxModel, QuantConfig, Quantizer, StaticQuantizationOptions,
};

fn value(name: &str, dims: &[i64]) -> pb::ValueInfoProto {
    pb::ValueInfoProto {
        name: name.into(),
        r#type: Some(pb::TypeProto {
            value: Some(pb::type_proto::Value::TensorType(pb::type_proto::Tensor {
                elem_type: DataType::Float as i32,
                shape: Some(pb::TensorShapeProto {
                    dim: dims
                        .iter()
                        .map(|d| pb::tensor_shape_proto::Dimension {
                            value: Some(pb::tensor_shape_proto::dimension::Value::DimValue(*d)),
                            ..Default::default()
                        })
                        .collect(),
                }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn model() -> pb::ModelProto {
    pb::ModelProto {
        ir_version: 8,
        opset_import: vec![pb::OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        graph: Some(pb::GraphProto {
            name: "calibration_regression".into(),
            input: vec![value("X", &[1, 1, 2, 2])],
            output: vec![value("Y", &[1, 2, 2, 2])],
            initializer: vec![pb::TensorProto {
                name: "conv.weight".into(),
                dims: vec![2, 1, 1, 1],
                data_type: DataType::Float as i32,
                float_data: vec![-0.1, 0.2],
                ..Default::default()
            }],
            node: vec![pb::NodeProto {
                name: "unrelated_node_name".into(),
                op_type: "Conv".into(),
                input: vec!["X".into(), "conv.weight".into()],
                output: vec!["Y".into()],
                attribute: vec![pb::AttributeProto {
                    name: "kernel_shape".into(),
                    r#type: pb::attribute_proto::AttributeType::Ints as i32,
                    ints: vec![1, 1],
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn data(magnitude: f32) -> CalibrationDataset {
    CalibrationDataset::from_samples(
        vec![vec![-magnitude, magnitude, 0.0, magnitude / 2.0]],
        vec![1, 2, 2],
    )
    .unwrap()
}

#[test]
fn test_real_calibration_changes_activations_not_weights() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("source.onnx");
    std::fs::write(&src, model().encode_to_vec()).unwrap();
    for per_channel in [false, true] {
        let cfg = QuantConfig::int8()
            .with_per_channel(per_channel)
            .with_symmetric(true)
            .with_calibration(CalibrationMethod::Percentile(99.99));
        let weight_only = Quantizer::new(cfg.clone())
            .quantize_model(&OnnxModel::load(&src).unwrap())
            .unwrap();
        let mut scales = Vec::new();
        for magnitude in [0.01, 100.0] {
            let dst = dir.path().join("calibrated.onnx");
            quantize_static(
                src.to_str().unwrap(),
                dst.to_str().unwrap(),
                &data(magnitude),
                cfg.clone(),
            )
            .unwrap();
            let loaded = OnnxModel::load(&dst).unwrap();
            assert!(loaded.validate_connectivity().valid);
            assert_eq!(loaded.info().inputs, vec!["X"]);
            assert_eq!(loaded.info().outputs, vec!["Y"]);
            assert_eq!(
                loaded.load_quantized_info()[0].scales,
                weight_only[0].qdq.scales
            );
            let output = pb::ModelProto::decode(std::fs::read(dst).unwrap().as_slice()).unwrap();
            let graph = output.graph.unwrap();
            assert_eq!(
                graph
                    .node
                    .iter()
                    .filter(|n| n.op_type == "QuantizeLinear")
                    .count(),
                2
            );
            let weight = graph
                .initializer
                .iter()
                .find(|t| t.name == "conv.weight_quantized")
                .unwrap();
            assert_eq!(
                weight.raw_data,
                weight_only[0]
                    .qdq
                    .quantized_values
                    .iter()
                    .map(|v| *v as u8)
                    .collect::<Vec<_>>()
            );
            let q = graph
                .node
                .iter()
                .find(|n| n.op_type == "QuantizeLinear" && n.input[0] == "X")
                .unwrap();
            let scale = graph
                .initializer
                .iter()
                .find(|t| t.name == q.input[1])
                .unwrap();
            let zp = graph
                .initializer
                .iter()
                .find(|t| t.name == q.input[2])
                .unwrap();
            assert_eq!(zp.data_type, DataType::Uint8 as i32);
            assert!(scale.dims.is_empty());
            scales.push(scale.float_data[0]);
        }
        assert!((scales[1] / scales[0] - 10_000.0).abs() < 1.0);
    }
}

/// Scale of the QuantizeLinear node that consumes the model input `X`.
fn input_scale(path: &std::path::Path) -> f32 {
    let graph = pb::ModelProto::decode(std::fs::read(path).unwrap().as_slice())
        .unwrap()
        .graph
        .unwrap();
    let node = graph
        .node
        .iter()
        .find(|n| n.op_type == "QuantizeLinear" && n.input[0] == "X")
        .unwrap();
    let scale = graph.initializer.iter().find(|t| t.name == node.input[1]);
    scale.unwrap().float_data[0]
}

#[test]
fn test_activation_types_differ_only_in_zero_points() {
    let dir = tempfile::tempdir().unwrap();
    let (src, dst) = (dir.path().join("source.onnx"), dir.path().join("out.onnx"));
    std::fs::write(&src, model().encode_to_vec()).unwrap();
    // Negative-only, positive-only and mixed inputs put the zero point at both ends and between.
    for (values, zero) in [
        (vec![-3.0, -1.0, 0.0, -2.0], 255),
        (vec![3.0, 1.0, 0.0, 2.0], 0),
        (vec![-1.0, 3.0, 0.0, 2.0], 64),
    ] {
        let dataset = CalibrationDataset::from_samples(vec![values], vec![1, 2, 2]).unwrap();
        let run = |kind| {
            quantize_static_with_options(
                src.to_str().unwrap(),
                dst.to_str().unwrap(),
                &dataset,
                QuantConfig::int8().with_calibration(CalibrationMethod::MinMax),
                StaticQuantizationOptions::default().with_activation_type(kind),
            )
            .unwrap();
            pb::ModelProto::decode(std::fs::read(&dst).unwrap().as_slice())
                .unwrap()
                .graph
                .unwrap()
        };
        let (unsigned, signed) = (run(ActivationType::UInt8), run(ActivationType::Int8));
        assert_eq!(unsigned.node, signed.node);
        let mut zero_points = Vec::new();
        for (u, s) in unsigned.initializer.iter().zip(&signed.initializer) {
            if u.name.starts_with("_quantize_rs_activation_") && u.name.ends_with("_zp") {
                assert_eq!(u.data_type, DataType::Uint8 as i32);
                assert_eq!(s.data_type, DataType::Int8 as i32);
                assert_eq!(
                    i32::from(u.raw_data[0]),
                    i32::from(s.raw_data[0] as i8) + 128
                );
                zero_points.push(u.raw_data[0]);
            } else {
                assert_eq!(u, s);
            }
        }
        assert_eq!(zero_points.len(), 2);
        assert_eq!(zero_points[0], zero);
    }
}

#[test]
fn test_batch_norm_is_merged_only_for_selected_per_channel_weights() {
    let dir = tempfile::tempdir().unwrap();
    let (src, dst) = (dir.path().join("source.onnx"), dir.path().join("out.onnx"));
    let mut m = model();
    let g = m.graph.as_mut().unwrap();
    g.node[0].output[0] = "C".into();
    let parameters = [
        ("scale", [2.0, 0.5]),
        ("offset", [0.5, -0.5]),
        ("mean", [0.1, -0.2]),
        ("var", [1.0, 4.0]),
    ];
    for (name, values) in parameters {
        g.initializer.push(pb::TensorProto {
            name: name.into(),
            dims: vec![2],
            data_type: DataType::Float as i32,
            float_data: values.to_vec(),
            ..Default::default()
        });
    }
    g.node.push(pb::NodeProto {
        op_type: "BatchNormalization".into(),
        input: ["C", "scale", "offset", "mean", "var"]
            .map(String::from)
            .to_vec(),
        output: vec!["Y".into()],
        ..Default::default()
    });
    // A second Conv stays selected when the first one is excluded.
    let mut weight = g.initializer[0].clone();
    weight.name = "second.weight".into();
    g.initializer.push(weight);
    let mut conv = g.node[0].clone();
    conv.name = "second".into();
    conv.input[1] = "second.weight".into();
    conv.output[0] = "Z".into();
    g.node.push(conv);
    g.output.push(value("Z", &[1, 2, 2, 2]));
    std::fs::write(&src, m.encode_to_vec()).unwrap();

    for (per_channel, fold, excluded, merged) in [
        (true, true, false, true),
        (true, false, false, false),
        (false, true, false, false),
        (true, true, true, false),
    ] {
        let mut config = QuantConfig::int8()
            .with_per_channel(per_channel)
            .with_symmetric(true);
        if excluded {
            config.excluded_layers.push("conv.weight".into());
        }
        quantize_static_with_options(
            src.to_str().unwrap(),
            dst.to_str().unwrap(),
            &data(1.0),
            config,
            StaticQuantizationOptions::default().with_fold_batch_norm(fold),
        )
        .unwrap();
        let loaded = OnnxModel::load(&dst).unwrap();
        assert!(loaded.validate_connectivity().valid);
        assert_eq!(loaded.info().outputs, vec!["Y", "Z"]);
        let g = pb::ModelProto::decode(std::fs::read(&dst).unwrap().as_slice())
            .unwrap()
            .graph
            .unwrap();
        let has = |name: &str| g.initializer.iter().any(|t| t.name == name);
        let norms = g.node.iter().filter(|n| n.op_type == "BatchNormalization");
        assert_eq!(norms.count(), usize::from(!merged));
        assert_eq!(has("var"), !merged);
        assert_eq!(has("conv.weight"), excluded);
        if merged {
            let info = loaded.try_load_quantized_info().unwrap();
            let weight = info.iter().find(|w| w.name == "conv.weight").unwrap();
            // |W| * scale / sqrt(var + 1e-5) / 127 for each channel.
            for (actual, expected) in weight.scales.iter().zip([0.2 / 127.0, 0.05 / 127.0]) {
                assert!(
                    (actual / expected - 1.0).abs() < 0.01,
                    "{:?}",
                    weight.scales
                );
            }
        }
    }
}

fn node(op: &str, inputs: &[&str], output: &str) -> pb::NodeProto {
    pb::NodeProto {
        op_type: op.into(),
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: vec![output.into()],
        ..Default::default()
    }
}

/// `model()` with other nodes. Each Conv `weight` is a 1x1 kernel with these values.
fn graph_model(
    nodes: Vec<pb::NodeProto>,
    weights: &[(&str, [i64; 2], &[f32])],
    outputs: Vec<pb::ValueInfoProto>,
) -> pb::ModelProto {
    let mut m = model();
    let g = m.graph.as_mut().unwrap();
    let weight = |(name, dims, values): &(&str, [i64; 2], &[f32])| pb::TensorProto {
        name: name.to_string(),
        dims: vec![dims[0], dims[1], 1, 1],
        data_type: DataType::Float as i32,
        float_data: values.to_vec(),
        ..Default::default()
    };
    g.initializer = weights.iter().map(weight).collect();
    g.node = nodes;
    g.output = outputs;
    m
}

/// Calibrate with `minmax` and return the saved graph.
fn calibrated(
    model: &pb::ModelProto,
    sample: [f32; 4],
    kind: ActivationType,
    excluded: &[&str],
) -> pb::GraphProto {
    let dir = tempfile::tempdir().unwrap();
    let (src, dst) = (dir.path().join("source.onnx"), dir.path().join("out.onnx"));
    std::fs::write(&src, model.encode_to_vec()).unwrap();
    let mut config = QuantConfig::int8()
        .with_per_channel(true)
        .with_calibration(CalibrationMethod::MinMax);
    config.excluded_layers = excluded.iter().map(|s| s.to_string()).collect();
    quantize_static_with_options(
        src.to_str().unwrap(),
        dst.to_str().unwrap(),
        &CalibrationDataset::from_samples(vec![sample.to_vec()], vec![1, 2, 2]).unwrap(),
        config,
        StaticQuantizationOptions::default().with_activation_type(kind),
    )
    .unwrap();
    let loaded = OnnxModel::load(&dst).unwrap();
    assert!(loaded.validate_connectivity().valid);
    pb::ModelProto::decode(std::fs::read(&dst).unwrap().as_slice())
        .unwrap()
        .graph
        .unwrap()
}

/// The node that computes a tensor.
fn producer<'a>(graph: &'a pb::GraphProto, name: &str) -> &'a pb::NodeProto {
    let mut nodes = graph.node.iter();
    nodes.find(|n| n.output.iter().any(|o| o == name)).unwrap()
}

/// For a dequantized tensor: the tensor that was quantized, the scale and the raw zero point.
fn quantization<'a>(graph: &'a pb::GraphProto, name: &str) -> (&'a str, f32, u8) {
    let dq = producer(graph, name);
    assert_eq!(dq.op_type, "DequantizeLinear", "{name}");
    let q = producer(graph, &dq.input[0]);
    assert_eq!(q.op_type, "QuantizeLinear", "{name}");
    assert_eq!(q.input[1..], dq.input[1..]);
    let tensor = |name: &String| graph.initializer.iter().find(|t| t.name == *name).unwrap();
    let zero_point = tensor(&q.input[2]).raw_data[0];
    (&q.input[0], tensor(&q.input[1]).float_data[0], zero_point)
}

#[test]
fn test_relus_are_replaced_by_quantization_from_zero() {
    // A residual block: the ReLUs after the Conv and after the Add both feed another Conv.
    let mut m = graph_model(
        vec![
            node("Conv", &["X", "first"], "c"),
            node("Relu", &["c"], "r"),
            node("Conv", &["r", "second"], "s"),
            node("Add", &["s", "r"], "a"),
            node("Clip", &["a", "zero", "six"], "b"),
            node("Conv", &["b", "third"], "Y"),
        ],
        &[
            ("first", [2, 1], &[1.0, -2.0]),
            ("second", [2, 2], &[1.0, 0.5, -1.0, 1.0]),
            ("third", [1, 2], &[1.0, 1.0]),
        ],
        vec![value("Y", &[1, 1, 2, 2]), value("r", &[1, 2, 2, 2])],
    );
    for (name, number) in [("zero", 0.0), ("six", 6.0)] {
        m.graph.as_mut().unwrap().initializer.push(pb::TensorProto {
            name: name.into(),
            data_type: DataType::Float as i32,
            float_data: vec![number],
            ..Default::default()
        });
    }
    for (kind, lowest) in [(ActivationType::UInt8, 0), (ActivationType::Int8, 128)] {
        let g = calibrated(&m, [-1.0, 2.0, 0.5, -4.0], kind, &[]);
        let count = |op: &str| g.node.iter().filter(|n| n.op_type == op).count();
        assert_eq!((count("Relu"), count("Clip")), (0, 0));
        // The first ReLU output is also a model output and keeps its name.
        assert_eq!(g.output, m.graph.as_ref().unwrap().output);
        // X, r, s, b and Y. The values before the ReLUs are not quantized.
        assert_eq!(count("QuantizeLinear"), 5);
        assert!(g.initializer.iter().all(|t| t.name != "six"));
        // The largest values are 8 after the first ReLU, and 6 after the Clip.
        for (name, operator, largest) in [("r", "Conv", 8.0), ("b", "Add", 6.0)] {
            let (before, scale, zero_point) = quantization(&g, name);
            assert_eq!(producer(&g, before).op_type, operator);
            assert!(
                (scale * 255.0 / largest - 1.0).abs() < 1e-6,
                "{name}: {scale}"
            );
            assert_eq!(zero_point, lowest, "{name}");
        }
        // The Add reads quantized values only, so a runtime can run it on integers.
        let add = g.node.iter().find(|n| n.op_type == "Add").unwrap();
        for input in &add.input {
            quantization(&g, input);
        }
    }
}

/// Clip the model input to `limits`, and use the result in a Conv and in `last`.
fn clipped_input(limits: [f32; 2], last: Vec<pb::NodeProto>) -> pb::ModelProto {
    let mut nodes = vec![
        node("Clip", &["X", "low", "high"], "z"),
        node("Conv", &["z", "w"], "c"),
    ];
    nodes.extend(last);
    let output = nodes.last().unwrap().output[0].clone();
    let output = vec![value(&output, &[1, 1, 2, 2])];
    let mut m = graph_model(nodes, &[("w", [1, 1], &[1.0])], output);
    for (name, limit) in ["low", "high"].iter().zip(limits) {
        m.graph.as_mut().unwrap().initializer.push(pb::TensorProto {
            name: name.to_string(),
            data_type: DataType::Float as i32,
            float_data: vec![limit],
            ..Default::default()
        });
    }
    m
}

#[test]
fn test_a_clip_of_the_model_input_goes_if_quantization_cuts_off_the_same() {
    // ONNX Runtime 1.22 cannot open a model in which it would remove such a Clip.
    let operators = |g: &pb::GraphProto| -> Vec<String> {
        let nodes = g.node.iter().map(|n| n.op_type.clone());
        let quantization = ["QuantizeLinear", "DequantizeLinear"];
        nodes
            .filter(|op| !quantization.contains(&&op[..]))
            .collect()
    };
    let input_scale = |g: &pb::GraphProto| {
        let mut nodes = g.node.iter();
        let quantize = nodes.find(|n| n.op_type == "QuantizeLinear" && n.input[0] == "X")?;
        let scale = g.initializer.iter().find(|t| t.name == quantize.input[1]);
        Some(scale.unwrap().float_data[0])
    };
    let (wide, narrow) = ([-3.0, 0.5, 2.0, 0.25], [-0.5, 0.5, 0.25, 0.0]);
    for kind in [ActivationType::UInt8, ActivationType::Int8] {
        for (limits, sample, relu) in [
            ([0.0, 1.0], wide, false),
            ([0.0, 1.0], wide, true),
            ([-1.0, 1.0], narrow, false),
        ] {
            let mut m = clipped_input(limits, vec![]);
            if relu {
                let g = m.graph.as_mut().unwrap();
                g.node.insert(1, node("Relu", &["z"], "r"));
                g.node[2].input[0] = "r".into();
            }
            let g = calibrated(&m, sample, kind, &[]);
            assert_eq!(operators(&g), ["Conv"], "{limits:?}");
            assert_eq!(input_scale(&g), Some(1.0 / 255.0));
            // The limits are gone as well.
            let tensors: Vec<_> = g.initializer.iter().map(|t| t.name.as_str()).collect();
            assert!(!tensors.contains(&"low") && !tensors.contains(&"high"));
            assert_eq!(g.input, m.graph.unwrap().input);
        }
    }
    let unchanged = |m: &pb::ModelProto| {
        let g = calibrated(m, wide, ActivationType::UInt8, &[]);
        assert_eq!(operators(&g), operators(m.graph.as_ref().unwrap()));
        assert_eq!(input_scale(&g), None);
    };
    // Something else needs the clipped FP32 value, or it is a model output.
    unchanged(&clipped_input(
        [0.0, 1.0],
        vec![node("Sub", &["z", "c"], "Y")],
    ));
    let mut output = clipped_input([0.0, 1.0], vec![]);
    let outputs = &mut output.graph.as_mut().unwrap().output;
    outputs.push(value("z", &[1, 1, 2, 2]));
    unchanged(&output);
    // The quantized range always includes zero, but this Clip returns 0.5 or more.
    unchanged(&clipped_input([0.5, 1.0], vec![]));
    // The lowest integer stands for -1.004, because zero has to be an integer as well.
    unchanged(&clipped_input([-1.0, 1.0], vec![]));
}

/// Operators in `source` that calibration replaced in the graph `g`.
fn replaced(source: &pb::ModelProto, g: &pb::GraphProto) -> Vec<String> {
    let calibrated = pb::ModelProto {
        graph: Some(g.clone()),
        ..source.clone()
    };
    let load = |m: &pb::ModelProto| OnnxModel::from_bytes(&m.encode_to_vec()).unwrap();
    let (source, calibrated) = (load(source), load(&calibrated));
    let nodes = source.replaced_nodes(&calibrated).into_iter();
    nodes.map(String::from).collect()
}

#[test]
fn test_quantization_replaces_what_limits_a_sum() {
    // ONNX Runtime 1.22 cannot open a model in which one of these follows an operator that runs on
    // integers, unless it is a single Relu.
    let model = |between: &[&str], last: Vec<pb::NodeProto>| {
        let mut nodes = vec![
            node("Conv", &["X", "w"], "a"),
            node("Conv", &["X", "half"], "b"),
            node("Add", &["a", "b"], "s"),
        ];
        let mut tensor = String::from("s");
        for (index, op) in between.iter().enumerate() {
            let output = format!("t{index}");
            nodes.push(match *op {
                "Clip" => node(op, &[&tensor, "low", "high"], &output),
                _ => node(op, &[&tensor], &output),
            });
            tensor = output;
        }
        nodes.push(node("Conv", &[&tensor, "w"], "Y"));
        nodes.extend(last);
        let weights: [(&str, [i64; 2], &[f32]); 2] =
            [("w", [1, 1], &[1.0]), ("half", [1, 1], &[0.5])];
        let mut m = graph_model(nodes, &weights, vec![value("Y", &[1, 1, 2, 2])]);
        let limits = clipped_input([-1.0, 1.0], vec![])
            .graph
            .unwrap()
            .initializer;
        let limits = limits.into_iter().filter(|t| t.name != "w");
        m.graph.as_mut().unwrap().initializer.extend(limits);
        m
    };
    // The sum lies between -0.8 and 3, so the highest integer stands for 1.002 after the Clip.
    let sample = [-1.6 / 3.0, 0.5, 2.0, 0.25];
    // The operator before the QDQ pair before the last Conv.
    let source_of_y = |g: &pb::GraphProto| {
        let conv = producer(g, quantization(g, "Y").0);
        let source = quantization(g, &conv.input[0]).0;
        producer(g, source).op_type.clone()
    };
    for (between, removed) in [
        (vec!["Clip"], vec!["Clip"]),
        (vec!["Clip", "Clip"], vec!["Clip", "Clip"]),
        (vec!["Relu", "Relu"], vec!["Relu", "Relu"]),
        (vec!["Relu", "Clip"], vec!["Relu", "Clip"]),
        (vec!["Relu"], vec!["Relu"]),
    ] {
        let m = model(&between, vec![]);
        let g = calibrated(&m, sample, ActivationType::UInt8, &[]);
        assert_eq!(source_of_y(&g), "Add", "{between:?}");
        assert_eq!(replaced(&m, &g), removed);
        // The FP32 values before the limits can have other readers.
        let mut m = model(&between, vec![node("Tanh", &["s"], "Z")]);
        let outputs = &mut m.graph.as_mut().unwrap().output;
        outputs.push(value("Z", &[1, 1, 2, 2]));
        let g = calibrated(&m, sample, ActivationType::UInt8, &[]);
        let stays = between == ["Relu"];
        assert_eq!(source_of_y(&g), if stays { "Relu" } else { "Add" });
        assert_eq!(replaced(&m, &g).is_empty(), stays, "{between:?}");
        // If another Conv reads them, so that the Add runs on integers, the first limit gets their
        // quantized value.
        let mut m = model(&between, vec![node("Conv", &["s", "w"], "Z")]);
        let outputs = &mut m.graph.as_mut().unwrap().output;
        outputs.push(value("Z", &[1, 1, 2, 2]));
        let g = calibrated(&m, sample, ActivationType::UInt8, &[]);
        let source = if stays { "Relu" } else { "DequantizeLinear" };
        assert_eq!(source_of_y(&g), source, "{between:?}");
        assert_eq!(replaced(&m, &g).is_empty(), stays, "{between:?}");
    }
    // Something else needs the limited FP32 value.
    let m = model(&["Clip"], vec![node("Sub", &["t0", "X"], "Z")]);
    let mut g = calibrated(&m, sample, ActivationType::UInt8, &[]);
    assert_eq!(source_of_y(&g), "Clip");
    assert!(replaced(&m, &g).is_empty());
    // A broken file is no reason to panic.
    for node in &mut g.node {
        node.input.clear();
    }
    assert!(replaced(&m, &g).is_empty());
}

#[test]
fn test_a_replaced_clip_is_told_from_a_lost_one() {
    let calibrate = |m| calibrated(m, [-3.0, 0.5, 2.0, 0.25], ActivationType::UInt8, &[]);
    let m = clipped_input([0.0, 1.0], vec![]);
    let g = calibrate(&m);
    assert_eq!(replaced(&m, &g), ["Clip"]);
    // These limits would cut off more than the quantization does.
    assert!(replaced(&clipped_input([0.5, 1.0], vec![]), &g).is_empty());
    assert!(replaced(&clipped_input([0.0, 0.5], vec![]), &g).is_empty());
    // Here, the Sub would read the model input without its Clip.
    let m = clipped_input([0.0, 1.0], vec![node("Sub", &["z", "c"], "Y")]);
    let mut g = calibrate(&m);
    assert!(replaced(&m, &g).is_empty());
    g.node.retain(|n| n.op_type != "Clip");
    for input in g.node.iter_mut().flat_map(|n| &mut n.input) {
        if input == "z" {
            *input = "X".into();
        }
    }
    assert!(replaced(&m, &g).is_empty());
}

#[test]
fn test_replaced_nodes_are_told_from_lost_ones() {
    let constant = |name: &str, number: f32| pb::NodeProto {
        attribute: vec![pb::AttributeProto {
            name: "value".into(),
            r#type: pb::attribute_proto::AttributeType::Tensor as i32,
            t: Some(pb::TensorProto {
                data_type: DataType::Float as i32,
                float_data: vec![number],
                ..Default::default()
            }),
            ..Default::default()
        }],
        ..node("Constant", &[], name)
    };
    let mut m = graph_model(
        vec![
            constant("zero", 0.0),
            constant("six", 6.0),
            node("Conv", &["X", "first"], "c"),
            node(
                "BatchNormalization",
                &["c", "scale", "offset", "mean", "var"],
                "n",
            ),
            node("Relu", &["n"], "r"),
            node("Conv", &["r", "second"], "s"),
            node("Clip", &["s", "zero", "six"], "b"),
            node("Conv", &["b", "third"], "t"),
            // This ReLU stays, because the Add needs the value before it. So does "zero".
            node("Relu", &["t"], "u"),
            node("Add", &["t", "u"], "v"),
            node("Max", &["v", "zero"], "Y"),
        ],
        &[
            ("first", [2, 1], &[1.0, -2.0]),
            ("second", [2, 2], &[1.0, 0.5, -1.0, 1.0]),
            ("third", [1, 2], &[1.0, -1.0]),
        ],
        vec![value("Y", &[1, 1, 2, 2])],
    );
    let g = m.graph.as_mut().unwrap();
    for (name, values) in [
        ("scale", [2.0, 0.5]),
        ("offset", [0.5, 0.25]),
        ("mean", [0.1, -0.2]),
        ("var", [1.0, 4.0]),
    ] {
        g.initializer.push(pb::TensorProto {
            name: name.into(),
            dims: vec![2],
            data_type: DataType::Float as i32,
            float_data: values.to_vec(),
            ..Default::default()
        });
    }
    let dir = tempfile::tempdir().unwrap();
    let (src, dst) = (dir.path().join("source.onnx"), dir.path().join("out.onnx"));
    std::fs::write(&src, m.encode_to_vec()).unwrap();
    let source = OnnxModel::load(&src).unwrap();
    let replaced = |calibrated: &pb::ModelProto| -> Vec<String> {
        let calibrated = OnnxModel::from_bytes(&calibrated.encode_to_vec()).unwrap();
        let nodes = source.replaced_nodes(&calibrated).into_iter();
        nodes.map(String::from).collect()
    };
    for (per_channel, kind) in [
        (true, ActivationType::UInt8),
        (true, ActivationType::Int8),
        (false, ActivationType::UInt8),
    ] {
        let mut expected = vec!["Constant", "BatchNormalization", "Relu", "Clip"];
        if !per_channel {
            expected.remove(1); // It stays and takes over the output of the ReLU.
        }
        let config = QuantConfig::int8()
            .with_per_channel(per_channel)
            .with_calibration(CalibrationMethod::MinMax);
        quantize_static_with_options(
            src.to_str().unwrap(),
            dst.to_str().unwrap(),
            &CalibrationDataset::from_samples(vec![vec![-1.0, 2.0, 0.5, -4.0]], vec![1, 2, 2])
                .unwrap(),
            config,
            StaticQuantizationOptions::default().with_activation_type(kind),
        )
        .unwrap();
        let mut calibrated = pb::ModelProto::decode(&std::fs::read(&dst).unwrap()[..]).unwrap();
        assert_eq!(replaced(&calibrated), expected);
        let g = calibrated.graph.as_mut().unwrap();
        let kept = g.node.iter().filter(|n| {
            let op = n.op_type.as_str();
            !matches!(op, "QuantizeLinear" | "DequantizeLinear")
        });
        assert_eq!(kept.count() + expected.len(), 11);
        // Losing the ReLU that has to stay does not make it a replaced one.
        g.node.retain(|n| n.op_type != "Relu");
        assert_eq!(replaced(&calibrated), expected);
        // With negative values in the range, the quantization does not replace the ReLU.
        let g = calibrated.graph.as_mut().unwrap();
        let zero_point = producer(g, "r").input[2].clone();
        let mut tensors = g.initializer.iter_mut();
        tensors.find(|t| t.name == zero_point).unwrap().raw_data = vec![5];
        assert_eq!(replaced(&calibrated), ["Constant", "Clip"]);
    }
    // Weight-only quantization replaces nothing.
    let mut model = OnnxModel::load(&src).unwrap();
    let outputs = Quantizer::new(QuantConfig::int8())
        .quantize_model(&model)
        .unwrap();
    let weights: Vec<_> = outputs.into_iter().map(|o| o.qdq).collect();
    model.save_quantized(&weights, &dst).unwrap();
    let mut quantized = pb::ModelProto::decode(&std::fs::read(&dst).unwrap()[..]).unwrap();
    let g = quantized.graph.as_mut().unwrap();
    g.node
        .retain(|n| !matches!(n.op_type.as_str(), "Relu" | "Clip" | "Constant"));
    assert!(replaced(&quantized).is_empty());
}

#[test]
fn test_readers_of_a_quantized_input() {
    // "a" is quantized because the Conv with "selected" reads it.
    let pool = pb::NodeProto {
        attribute: vec![pb::AttributeProto {
            name: "kernel_shape".into(),
            r#type: pb::attribute_proto::AttributeType::Ints as i32,
            ints: vec![1, 1],
            ..Default::default()
        }],
        ..node("AveragePool", &["a"], "pool")
    };
    let outputs = ["exp", "conv", "after", "pool", "excluded", "a"];
    let m = graph_model(
        vec![
            node("Add", &["X", "X"], "before"),
            node("Relu", &["before"], "a"),
            // Read "a" before the first Conv does.
            node("Exp", &["a"], "exp"),
            node("Mul", &["a", "a"], "mul"),
            node("Conv", &["a", "selected"], "conv"),
            node("Conv", &["mul", "selected"], "after"),
            pool,
            node("Conv", &["a", "sensitive"], "excluded"),
        ],
        &[("selected", [1, 1], &[1.0]), ("sensitive", [1, 1], &[1.0])],
        outputs.map(|name| value(name, &[1, 1, 2, 2])).into(),
    );
    let g = calibrated(
        &m,
        [-1.0, 2.0, 0.5, -4.0],
        ActivationType::UInt8,
        &["sensitive"],
    );
    assert_eq!(
        g.output.iter().map(|o| &o.name).collect::<Vec<_>>(),
        outputs
    );
    // The model output, AveragePool and the excluded Conv keep the precise value and its ReLU.
    assert_eq!(producer(&g, "a").op_type, "Relu");
    assert_eq!(producer(&g, "pool").input[0], "a");
    assert_eq!(producer(&g, "excluded").input[0], "a");
    // So does Exp, which cannot run on integers.
    assert_eq!(producer(&g, "exp").input[0], "a");
    // Mul can, because its result is quantized too.
    let mul = producer(&g, "mul");
    assert_eq!(quantization(&g, &mul.input[0]).0, "a");
    assert_eq!(mul.input[0], mul.input[1]);
    let conv = producer(&g, quantization(&g, "conv").0);
    assert_eq!(conv.input[0], mul.input[0]);
}

/// A MaxPool that only keeps the first of four values, so its own range is usually smaller.
fn first_value(input: &str, output: &str) -> pb::NodeProto {
    let attribute = |name: &str, size: i64| pb::AttributeProto {
        name: name.into(),
        r#type: pb::attribute_proto::AttributeType::Ints as i32,
        ints: vec![size, size],
        ..Default::default()
    };
    pb::NodeProto {
        attribute: vec![attribute("kernel_shape", 1), attribute("strides", 2)],
        ..node("MaxPool", &[input], output)
    }
}

#[test]
fn test_max_pool_passes_on_the_range_of_its_input() {
    let conv = |input: &str, output: &str| node("Conv", &[input, "weight"], output);
    let relu = |input: &str, output: &str| node("Relu", &[input], output);
    let double = node("Add", &["X", "X"], "a");
    // Nodes before the Conv that computes Y, and the lowest and highest value of its input.
    let cases = [
        (
            "after a Conv",
            vec![conv("X", "c"), first_value("c", "p")],
            (-4.0, 3.0),
        ),
        (
            "after a ReLU that is removed",
            vec![conv("X", "c"), relu("c", "r"), first_value("r", "p")],
            (0.0, 3.0),
        ),
        (
            "after a tensor that another Conv reads",
            vec![double.clone(), conv("a", "Z"), first_value("a", "p")],
            (-8.0, 6.0),
        ),
        (
            "after another MaxPool",
            vec![conv("X", "c"), first_value("c", "q"), first_value("q", "p")],
            (-4.0, 3.0),
        ),
        (
            "after a tensor that is not quantized",
            vec![double, first_value("a", "p")],
            (0.0, 2.0),
        ),
        // The range has to replace the ReLU, so it must start at zero.
        (
            "before a ReLU that is removed",
            vec![conv("X", "c"), first_value("c", "m"), relu("m", "p")],
            (0.0, 1.0),
        ),
    ];
    for (place, mut nodes, (lowest, highest)) in cases {
        nodes.push(conv("p", "Y"));
        let mut outputs = vec![value("Y", &[1, 1, 1, 1])];
        if nodes.iter().any(|n| n.output[0] == "Z") {
            outputs.push(value("Z", &[1, 1, 2, 2]));
        }
        let m = graph_model(nodes, &[("weight", [1, 1], &[1.0])], outputs);
        for (kind, offset) in [(ActivationType::UInt8, 0.0), (ActivationType::Int8, -128.0)] {
            let g = calibrated(&m, [1.0, -2.0, 3.0, -4.0], kind, &[]);
            assert!(g.node.iter().all(|n| n.op_type != "Relu"), "{place}");
            let last = producer(&g, quantization(&g, "Y").0);
            let (pooled, scale, zero_point) = quantization(&g, &last.input[0]);
            assert_eq!(producer(&g, pooled).op_type, "MaxPool", "{place}");
            let expected: f32 = (highest - lowest) / 255.0;
            assert!((scale / expected - 1.0).abs() < 1e-6, "{place}: {scale}");
            let zero = (-lowest / expected).round() + offset;
            assert_eq!(zero_point, zero as i32 as u8, "{place}");
        }
    }
}

#[test]
fn test_a_relu6_after_max_pool_keeps_its_limit() {
    let mut m = graph_model(
        vec![
            node("Conv", &["X", "weight"], "c"),
            node("Relu", &["c"], "r"),
            first_value("r", "m"),
            node("Clip", &["m", "zero", "six"], "p"),
            node("Conv", &["p", "weight"], "Y"),
        ],
        &[("weight", [1, 1], &[1.0])],
        vec![value("Y", &[1, 1, 1, 1])],
    );
    for (name, number) in [("zero", 0.0), ("six", 6.0)] {
        m.graph.as_mut().unwrap().initializer.push(pb::TensorProto {
            name: name.into(),
            data_type: DataType::Float as i32,
            float_data: vec![number],
            ..Default::default()
        });
    }
    let g = calibrated(&m, [8.0, 9.0, 10.0, 1.0], ActivationType::UInt8, &[]);
    assert!(g.node.iter().all(|n| n.op_type != "Clip"));
    let scale = |name| quantization(&g, name).1 * 255.0;
    assert!((scale("r") - 10.0).abs() < 1e-5 && (scale("p") - 6.0).abs() < 1e-5);
}

#[test]
fn test_the_bias_after_max_pool_fits_the_range_of_the_pool() {
    let bias = pb::TensorProto {
        name: "stored".into(),
        dims: vec![1],
        data_type: DataType::Float as i32,
        float_data: vec![1.0],
        ..Default::default()
    };
    let constant = pb::NodeProto {
        attribute: vec![pb::AttributeProto {
            name: "value".into(),
            r#type: pb::attribute_proto::AttributeType::Tensor as i32,
            t: Some(bias.clone()),
            ..Default::default()
        }],
        ..node("Constant", &[], "stored")
    };
    // Exporters also write the bias as a Constant node, or behind an Identity.
    for (is_node, name) in [(false, "stored"), (true, "stored"), (false, "copy")] {
        let mut m = graph_model(
            vec![
                node("Conv", &["X", "weight"], "c"),
                first_value("c", "p"),
                node("Conv", &["p", "tiny", name], "Y"),
            ],
            &[("weight", [1, 1], &[1.0]), ("tiny", [1, 1], &[1e-9])],
            vec![value("Y", &[1, 1, 1, 1])],
        );
        let graph = m.graph.as_mut().unwrap();
        if is_node {
            graph.node.insert(0, constant.clone());
        } else {
            graph.initializer.push(bias.clone());
        }
        if name == "copy" {
            graph.node.insert(0, node("Identity", &["stored"], name));
        }
        let g = calibrated(&m, [1.0, 2.0, 3.0, 4.0], ActivationType::UInt8, &[]);
        let conv = producer(&g, quantization(&g, "Y").0);
        let input_scale = f64::from(quantization(&g, &conv.input[0]).1);
        let mut tensors = g.initializer.iter();
        let weight_scale = tensors.find(|t| t.name == "tiny_scale").unwrap();
        // ONNX Runtime stores the bias as INT32. 2^30 is the largest number of steps in use.
        let steps = 1.0 / (input_scale * f64::from(weight_scale.float_data[0]));
        let part = steps / f64::from(1 << 30);
        assert!((part - 1.0).abs() < 1e-5, "{is_node} {name}: {steps}");
    }
}

#[test]
fn test_average_pool_drops_attributes_that_the_integer_version_gets_wrong() {
    let attribute = |name: &str, values: &[i64]| pb::AttributeProto {
        name: name.into(),
        r#type: match values {
            [_] => pb::attribute_proto::AttributeType::Int as i32,
            _ => pb::attribute_proto::AttributeType::Ints as i32,
        },
        i: values[0],
        ints: values.to_vec(),
        ..Default::default()
    };
    // count_include_pad should only matter with padding. ONNX Runtime cannot open a model if the
    // integer version has dilations, which are new in opset 19. One is the default.
    for (opset, padding, kept) in [(13, 0, 3), (18, 0, 3), (18, 1, 4), (19, 0, 3), (19, 1, 4)] {
        let mut pool = pb::NodeProto {
            attribute: vec![
                attribute("kernel_shape", &[2, 2]),
                attribute("pads", &[padding; 4]),
                attribute("ceil_mode", &[1]),
                attribute("count_include_pad", &[1]),
            ],
            ..node("AveragePool", &["c"], "p")
        };
        if opset == 19 {
            pool.attribute.push(attribute("dilations", &[1, 1]));
        }
        let mut m = graph_model(
            vec![
                node("Conv", &["X", "first"], "c"),
                pool.clone(),
                node("Conv", &["p", "second"], "Y"),
            ],
            &[("first", [1, 1], &[1.0]), ("second", [1, 1], &[1.0])],
            vec![value("Y", &[1, 1, 1 + 2 * padding, 1 + 2 * padding])],
        );
        m.opset_import[0].version = opset;
        let g = calibrated(&m, [1.0, 2.0, 3.0, 4.0], ActivationType::UInt8, &[]);
        let expected = &pool.attribute[..kept];
        let pool = g.node.iter().find(|n| n.op_type == "AveragePool").unwrap();
        assert_eq!(pool.attribute, expected, "opset {opset}, padding {padding}");
    }
}

#[test]
fn test_a_relu_that_was_always_zero_still_cuts_off_negative_values() {
    let m = graph_model(
        vec![
            node("Conv", &["X", "first"], "c"),
            node("Relu", &["c"], "r"),
            node("Conv", &["r", "second"], "Y"),
        ],
        &[("first", [1, 1], &[-1.0]), ("second", [1, 1], &[1.0])],
        vec![value("Y", &[1, 1, 2, 2])],
    );
    for (kind, lowest) in [(ActivationType::UInt8, 0), (ActivationType::Int8, 128)] {
        let g = calibrated(&m, [1.0, 2.0, 3.0, 4.0], kind, &[]);
        assert!(g.node.iter().all(|n| n.op_type != "Relu"));
        assert_eq!(quantization(&g, "r").2, lowest);
    }
}

#[test]
fn test_per_channel_weights_are_always_symmetric() {
    let dir = tempfile::tempdir().unwrap();
    let (src, dst) = (dir.path().join("source.onnx"), dir.path().join("out.onnx"));
    let mut m = model();
    // One-sided channels get different zero points when quantized asymmetrically.
    let weight = &mut m.graph.as_mut().unwrap().initializer[0];
    weight.dims = vec![2, 1, 1, 2];
    weight.float_data = vec![0.1, 0.4, -0.3, -0.2];
    m.graph.as_mut().unwrap().node[0].attribute[0].ints = vec![1, 2];
    m.graph.as_mut().unwrap().output[0] = value("Y", &[1, 2, 2, 1]);
    std::fs::write(&src, m.encode_to_vec()).unwrap();
    let run = |per_channel: bool, symmetric: bool| {
        let config = QuantConfig::int8()
            .with_per_channel(per_channel)
            .with_symmetric(symmetric);
        let (src, dst) = (src.to_str().unwrap(), dst.to_str().unwrap());
        quantize_static(src, dst, &data(1.0), config).unwrap();
        let info = OnnxModel::load(dst).unwrap().try_load_quantized_info();
        (std::fs::read(dst).unwrap(), info.unwrap().remove(0))
    };
    let (bytes, info) = run(true, false);
    assert_eq!(info.zero_points, vec![0, 0]);
    assert_eq!(bytes, run(true, true).0);
    // Per-tensor weights still honor the setting.
    assert_ne!(run(false, false).0, run(false, true).0);
}

/// 40,000 values within [-1, 1], of which one (0.0025%) is replaced.
fn samples_with_outlier(outlier: f32) -> CalibrationDataset {
    let mut samples: Vec<Vec<f32>> = (0..10_000)
        .map(|i| {
            let v = 0.5 + i as f32 / 20_000.0;
            vec![v, -v, v / 2.0, -v / 2.0]
        })
        .collect();
    samples[0][0] = outlier;
    CalibrationDataset::from_samples(samples, vec![1, 2, 2]).unwrap()
}

/// Calibrate with a method, or with the automatic choice, and return the saved file too.
fn calibrate_with(
    model: &pb::ModelProto,
    dataset: &CalibrationDataset,
    method: Option<CalibrationMethod>,
) -> (CalibrationReport, Vec<u8>, f32) {
    let dir = tempfile::tempdir().unwrap();
    let (src, dst) = (dir.path().join("source.onnx"), dir.path().join("out.onnx"));
    std::fs::write(&src, model.encode_to_vec()).unwrap();
    let mut config = QuantConfig::int8().with_per_channel(true);
    config.calibration_method = method;
    let report = quantize_static_with_report(
        src.to_str().unwrap(),
        dst.to_str().unwrap(),
        dataset,
        config,
        StaticQuantizationOptions::default(),
    );
    (
        report.unwrap(),
        std::fs::read(&dst).unwrap(),
        input_scale(&dst),
    )
}

#[test]
fn test_percentile_ignores_rare_outliers_and_minmax_keeps_them() {
    let dataset = samples_with_outlier(20.0);
    let scale = |method| calibrate_with(&model(), &dataset, Some(method)).2;
    let percentile = scale(CalibrationMethod::Percentile(99.99));
    assert!(percentile < 0.01, "outlier widened the range: {percentile}");
    let minmax = scale(CalibrationMethod::MinMax);
    assert!((minmax - 21.0 / 255.0).abs() < 1e-3, "{minmax}");
}

#[test]
fn test_automatic_method_is_the_one_closest_to_the_original_outputs() {
    // Cutting off a small outlier costs more than the coarser steps that keep it.
    // For a large outlier it is the other way round.
    for (outlier, keeps_it) in [(5.0, true), (200.0, false)] {
        let dataset = samples_with_outlier(outlier);
        let (report, bytes, scale) = calibrate_with(&model(), &dataset, None);
        assert_eq!(scale * 255.0 > outlier, keeps_it, "{outlier}: {report:?}");
        let error = |method: &CalibrationMethod| {
            let mut errors = report.output_errors.iter();
            errors
                .find(|(m, _)| m.to_string() == method.to_string())
                .unwrap()
                .1
        };
        let chosen = error(&report.method);
        assert!(chosen > 0.0);
        assert!(report.output_errors.iter().all(|(_, e)| *e >= chosen));
        // The saved model is the same as with that method configured, which compares nothing.
        let (configured, expected, _) = calibrate_with(&model(), &dataset, Some(report.method));
        assert!(bytes == expected);
        assert_eq!(configured.method.to_string(), report.method.to_string());
        assert!(configured.output_errors.is_empty());
    }
}

#[test]
fn test_models_that_cannot_be_compared_use_the_default_method() {
    // The only output holds integers, so there is no distance to the original.
    let mut m = model();
    let g = m.graph.as_mut().unwrap();
    g.node[0].output[0] = "c".into();
    g.node.push(node("ArgMax", &["c"], "Y"));
    g.output = vec![value("Y", &[1, 2, 2, 2])];
    let output = g.output[0].r#type.as_mut().unwrap().value.as_mut().unwrap();
    if let pb::type_proto::Value::TensorType(tensor) = output {
        tensor.elem_type = DataType::Int64 as i32;
    }
    let dataset = samples_with_outlier(5.0);
    let (report, bytes, _) = calibrate_with(&m, &dataset, None);
    assert!(report.output_errors.is_empty());
    assert_eq!(report.method.to_string(), "percentile:99.99");
    assert!(bytes == calibrate_with(&m, &dataset, Some(CalibrationMethod::default())).1);
}

/// A detector that returns the scores above 0.4. The last two pixels count five times less.
///
/// Every sample has an ordinary object in the first pixel, except for the first one: it only has
/// a rare object, which disappears if its brightness is cut off.
fn detector() -> (pb::ModelProto, CalibrationDataset) {
    let nodes = vec![
        node("Conv", &["X", "w"], "c"),
        node("Mul", &["c", "importance"], "s"),
        node("Reshape", &["s", "flat"], "scores"),
        node("Greater", &["scores", "limit"], "found"),
        node("NonZero", &["found"], "positions"),
        node("Transpose", &["positions"], "rows"),
        node("GatherND", &["scores", "rows"], "Y"),
    ];
    let mut m = graph_model(nodes, &[("w", [1, 1], &[1.0])], vec![value("Y", &[])]);
    let g = m.graph.as_mut().unwrap();
    // The number of objects is not known in advance.
    let output = g.output[0].r#type.as_mut().unwrap().value.as_mut().unwrap();
    if let pb::type_proto::Value::TensorType(tensor) = output {
        tensor.shape = None;
    }
    let float = |name: &str, dims: &[i64], values: &[f32]| pb::TensorProto {
        name: name.into(),
        dims: dims.to_vec(),
        data_type: DataType::Float as i32,
        float_data: values.to_vec(),
        ..Default::default()
    };
    g.initializer.extend([
        float("importance", &[2, 2], &[1.0, 1.0, 0.2, 0.2]),
        float("limit", &[], &[0.4]),
        int64("flat", &[1], &[-1]),
    ]);
    let mut samples = samples_with_outlier(1.0).samples;
    samples[0] = vec![0.0, -0.5, 5.0, -0.25];
    let samples = CalibrationDataset::from_samples(samples, vec![1, 2, 2]).unwrap();
    (m, samples)
}

#[test]
fn test_a_method_that_loses_an_object_is_not_the_best_one() {
    let (m, dataset) = detector();
    let (report, _, scale) = calibrate_with(&m, &dataset, None);
    assert!(scale * 255.0 > 5.0, "the object is gone: {report:?}");
    let errors: Vec<_> = report.output_errors.iter().map(|(_, e)| *e).collect();
    // `percentile:99.99` loses the only object in one of 32 samples.
    assert_eq!(errors.len(), 3);
    assert!(
        errors[2] > 1.0 / 32.0 && errors[2] < 1.5 / 32.0,
        "{errors:?}"
    );
    assert!(errors[0] < 1.0 / 64.0, "{errors:?}");
}

#[test]
fn test_a_method_that_makes_the_model_fail_is_left_out() {
    // Without an object, there is no first row. `percentile:99.99` is also the default method.
    let (mut m, dataset) = detector();
    let g = m.graph.as_mut().unwrap();
    g.node.last_mut().unwrap().output[0] = "objects".into();
    g.node.push(node("Gather", &["objects", "first"], "Y"));
    g.initializer.push(int64("first", &[1], &[0]));
    let (report, _, scale) = calibrate_with(&m, &dataset, None);
    assert!(scale * 255.0 > 5.0, "the object is gone: {report:?}");
    let methods = report.output_errors.iter().map(|(m, _)| m.to_string());
    let methods: Vec<_> = methods.collect();
    assert_eq!(methods, ["minmax", "percentile:99.999"]);
}

#[test]
fn test_an_operator_that_makes_tract_panic_only_prevents_the_comparison() {
    // Exporters write a crop as negative padding, on which tract 0.21 panics.
    let mut m = model();
    let g = m.graph.as_mut().unwrap();
    g.node[0].output[0] = "c".into();
    g.node.push(node("Pad", &["c", "crop"], "Y"));
    let crop = int64("crop", &[8], &[0, 0, 0, 0, 0, 0, -1, -1]);
    g.initializer.push(crop);
    g.output = vec![value("Y", &[1, 2, 1, 1])];
    let dataset = samples_with_outlier(5.0);
    let (report, bytes, _) = calibrate_with(&m, &dataset, None);
    assert!(report.output_errors.is_empty());
    assert_eq!(report.method.to_string(), "percentile:99.99");
    assert!(bytes == calibrate_with(&m, &dataset, Some(report.method)).1);
}

#[test]
fn test_filters_shared_inputs_and_generated_name_collisions() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("source.onnx");
    let dst = dir.path().join("result.onnx");
    let mut m = model();
    let g = m.graph.as_mut().unwrap();
    // Both Conv nodes share the input but use different weights.
    let mut w = g.initializer[0].clone();
    w.name = "second.weight".into();
    g.initializer.push(w);
    let mut n = g.node[0].clone();
    n.name = "second".into();
    n.input[1] = "second.weight".into();
    n.output[0] = "Z".into();
    g.node.push(n);
    g.output.push(value("Z", &[1, 2, 2, 2]));
    g.initializer.push(pb::TensorProto {
        name: "_quantize_rs_activation_0_scale".into(),
        data_type: DataType::Float as i32,
        float_data: vec![42.0],
        ..Default::default()
    });
    std::fs::write(&src, m.encode_to_vec()).unwrap();
    for excluded in [false, true] {
        let mut cfg = QuantConfig::int8();
        if excluded {
            cfg.excluded_layers.push("second.weight".into());
        }
        quantize_static(
            src.to_str().unwrap(),
            dst.to_str().unwrap(),
            &data(1.0),
            cfg,
        )
        .unwrap();
        let g = pb::ModelProto::decode(std::fs::read(&dst).unwrap().as_slice())
            .unwrap()
            .graph
            .unwrap();
        assert_eq!(
            g.node
                .iter()
                .filter(|n| n.op_type == "QuantizeLinear" && n.input[0] == "X")
                .count(),
            1
        );
        assert_eq!(
            g.initializer
                .iter()
                .find(|t| t.name == "_quantize_rs_activation_0_scale")
                .unwrap()
                .float_data,
            vec![42.0]
        );
        assert!(OnnxModel::load(&dst).unwrap().validate_connectivity().valid);
        if excluded {
            let second = g.node.iter().find(|n| n.name == "second").unwrap();
            assert_eq!(second.input, vec!["X", "second.weight"]);
            assert_eq!(second.output, vec!["Z"]);
        }
    }
    let mut cfg = QuantConfig::int8();
    cfg.min_elements = 3;
    assert!(quantize_static(
        src.to_str().unwrap(),
        dst.to_str().unwrap(),
        &data(1.0),
        cfg
    )
    .is_err());
}

/// Leave a size of a tensor open, with or without a name for it.
fn open_size(tensor: &mut pb::ValueInfoProto, axis: usize, name: Option<&str>) {
    let kind = tensor.r#type.as_mut().unwrap().value.as_mut().unwrap();
    if let pb::type_proto::Value::TensorType(tensor) = kind {
        tensor.shape.as_mut().unwrap().dim[axis].value =
            name.map(|n| pb::tensor_shape_proto::dimension::Value::DimParam(n.into()));
    }
}

fn int64(name: &str, dims: &[i64], values: &[i64]) -> pb::TensorProto {
    pb::TensorProto {
        name: name.into(),
        dims: dims.to_vec(),
        data_type: DataType::Int64 as i32,
        int64_data: values.to_vec(),
        ..Default::default()
    }
}

#[test]
fn test_open_input_sizes_are_calibrated_with_the_shape_of_the_samples() {
    // The batch size of the Reshape is computed, as in PyTorch exports of `x.view(x.size(0), -1)`.
    let mut fixed = graph_model(
        vec![
            node("Conv", &["X", "first"], "c"),
            node("Relu", &["c"], "r"),
            node("Conv", &["r", "second"], "s"),
            node("Shape", &["s"], "shape"),
            node("Gather", &["shape", "zero"], "batch"),
            node("Concat", &["batch", "rest"], "target"),
            node("Reshape", &["s", "target"], "Y"),
        ],
        &[
            ("first", [2, 1], &[1.0, -2.0]),
            ("second", [2, 2], &[1.0, 0.5, -1.0, 1.0]),
        ],
        vec![value("Y", &[1, 8])],
    );
    let g = fixed.graph.as_mut().unwrap();
    g.initializer.push(int64("zero", &[1], &[0]));
    g.initializer.push(int64("rest", &[1], &[-1]));
    g.node[5].attribute.push(pb::AttributeProto {
        name: "axis".into(),
        r#type: pb::attribute_proto::AttributeType::Int as i32,
        ..Default::default()
    });
    g.value_info = vec![value("s", &[1, 2, 2, 2])];

    // Shapes recorded for other tensors use the same names.
    let mut named = fixed.clone();
    let g = named.graph.as_mut().unwrap();
    for (axis, name) in [(0, "N"), (2, "height"), (3, "width")] {
        open_size(&mut g.input[0], axis, Some(name));
        open_size(&mut g.value_info[0], axis, Some(name));
    }
    open_size(&mut g.output[0], 0, Some("N"));
    open_size(&mut g.output[0], 1, Some("N * height * width"));
    let mut unnamed = fixed.clone();
    let g = unnamed.graph.as_mut().unwrap();
    open_size(&mut g.input[0], 0, None);
    g.output[0] = value("Y", &[-1, 8]);
    // Somebody set the input size of an open model, but not the shapes that follow from it.
    let mut partly = named.clone();
    let input = fixed.graph.as_ref().unwrap().input[0].clone();
    partly.graph.as_mut().unwrap().input[0] = input;

    let dataset = data(1.0);
    let (report, bytes, _) = calibrate_with(&fixed, &dataset, None);
    let expected = pb::ModelProto::decode(&bytes[..]).unwrap().graph.unwrap();
    assert!(!report.output_errors.is_empty());
    for source in [named, unnamed, partly] {
        let (open_report, bytes, _) = calibrate_with(&source, &dataset, None);
        assert_eq!(format!("{open_report:?}"), format!("{report:?}"));
        let g = pb::ModelProto::decode(&bytes[..]).unwrap().graph.unwrap();
        assert_eq!(
            (&g.node, &g.initializer),
            (&expected.node, &expected.initializer)
        );
        // The saved model accepts the same sizes as its source.
        let before = source.graph.unwrap();
        assert_eq!((g.input, g.output), (before.input, before.output));
        assert_eq!(g.value_info, before.value_info);
    }
}

#[test]
fn test_the_first_conv_determines_an_open_number_of_channels() {
    // Two groups with two channels each.
    let mut m = graph_model(
        vec![node("Conv", &["X", "first"], "Y")],
        &[("first", [2, 2], &[1.0, -2.0, 0.5, 1.0])],
        vec![value("Y", &[-1, 2, -1, -1])],
    );
    let g = m.graph.as_mut().unwrap();
    g.input = vec![value("X", &[-1, -1, -1, -1])];
    g.node[0].attribute.push(pb::AttributeProto {
        name: "group".into(),
        r#type: pb::attribute_proto::AttributeType::Int as i32,
        i: 2,
        ..Default::default()
    });
    let dir = tempfile::tempdir().unwrap();
    let (src, dst) = (dir.path().join("source.onnx"), dir.path().join("out.onnx"));
    std::fs::write(&src, m.encode_to_vec()).unwrap();
    let run = |shape: Vec<usize>| {
        let samples = vec![vec![1.0; shape.iter().product()]];
        quantize_static(
            src.to_str().unwrap(),
            dst.to_str().unwrap(),
            &CalibrationDataset::from_samples(samples, shape).unwrap(),
            QuantConfig::int8().with_per_channel(true),
        )
    };
    let error = run(vec![3, 2, 2]).unwrap_err().to_string();
    assert!(error.contains("with shape [4, any, any]"), "{error}");
    run(vec![4, 2, 3]).unwrap();
    // Height and width are still open, so there is no single shape.
    assert!(OnnxModel::load(&src)
        .unwrap()
        .calibration_sample_shape()
        .is_err());
    m.graph.as_mut().unwrap().input = vec![value("X", &[-1, -1, 5, 6])];
    std::fs::write(&src, m.encode_to_vec()).unwrap();
    let model = OnnxModel::load(&src).unwrap();
    assert_eq!(model.calibration_sample_shape().unwrap(), [4, 5, 6]);
}

#[test]
fn test_older_opsets_are_converted_first() {
    // Limits of Clip, axes of Squeeze and the ratio of Dropout were attributes once.
    let nodes = |opset: i64| {
        let mut clip = node("Clip", &["c"], "b");
        let mut dropout = node("Dropout", &["b"], "d");
        let mut squeeze = node("Squeeze", &["s"], "Y");
        if opset < 11 {
            for (name, limit) in [("min", 0.0), ("max", 6.0)] {
                clip.attribute.push(pb::AttributeProto {
                    name: name.into(),
                    r#type: pb::attribute_proto::AttributeType::Float as i32,
                    f: limit,
                    ..Default::default()
                });
            }
        } else {
            clip.input.extend(["zero".into(), "six".into()]);
        }
        if opset < 12 {
            dropout.attribute.push(pb::AttributeProto {
                name: "ratio".into(),
                r#type: pb::attribute_proto::AttributeType::Float as i32,
                f: 0.5,
                ..Default::default()
            });
        } else {
            dropout.input.push("_quantize_rs_d_ratio".into());
        }
        if opset < 13 {
            squeeze.attribute.push(pb::AttributeProto {
                name: "axes".into(),
                r#type: pb::attribute_proto::AttributeType::Ints as i32,
                ints: vec![0],
                ..Default::default()
            });
        } else {
            squeeze.input.push("_quantize_rs_Y_axes".into());
        }
        vec![
            node("Conv", &["X", "first"], "c"),
            clip,
            dropout,
            node("Conv", &["d", "second"], "s"),
            squeeze,
        ]
    };
    let float = |name: &str, number: f32| pb::TensorProto {
        name: name.into(),
        data_type: DataType::Float as i32,
        float_data: vec![number],
        ..Default::default()
    };
    let model_at = |opset: i64| {
        let mut m = graph_model(
            nodes(opset),
            &[
                ("first", [2, 1], &[1.0, -2.0]),
                ("second", [2, 2], &[1.0, 0.5, -1.0, 1.0]),
            ],
            vec![value("Y", &[2, 2, 2])],
        );
        m.opset_import[0].version = opset;
        m.ir_version = 3;
        let g = m.graph.as_mut().unwrap();
        if opset >= 11 {
            g.initializer
                .extend([float("zero", 0.0), float("six", 6.0)]);
        }
        if opset >= 12 {
            g.initializer.push(float("_quantize_rs_d_ratio", 0.5));
        }
        if opset >= 13 {
            g.initializer.push(int64("_quantize_rs_Y_axes", &[1], &[0]));
        }
        // Files of IR version 3 have to list all weights as inputs.
        let weights = g.initializer.iter().map(|t| value(&t.name, &t.dims));
        g.input.extend(weights);
        m
    };
    let dataset = CalibrationDataset::from_samples(vec![vec![-1.0, 2.0, 0.5, -4.0]], vec![1, 2, 2]);
    let dataset = dataset.unwrap();
    let (report, bytes, _) = calibrate_with(&model_at(13), &dataset, None);
    let expected = pb::ModelProto::decode(&bytes[..]).unwrap().graph.unwrap();
    // The ReLU6 is recognized in every form and replaced by quantization.
    assert!(expected.node.iter().all(|n| n.op_type != "Clip"));
    assert!((quantization(&expected, "b").1 * 255.0 / 6.0 - 1.0).abs() < 1e-6);
    for opset in [7, 9, 11, 12] {
        let (older, bytes, _) = calibrate_with(&model_at(opset), &dataset, None);
        assert_eq!(format!("{older:?}"), format!("{report:?}"), "opset {opset}");
        let saved = pb::ModelProto::decode(&bytes[..]).unwrap();
        assert_eq!(saved.opset_import[0].version, 13);
        let g = saved.graph.unwrap();
        assert_eq!(g.node, expected.node, "opset {opset}");
        // In newer files, listed weights could be replaced by callers and are not constant.
        assert_eq!(g.input, [value("X", &[1, 1, 2, 2])]);
        let sorted = |g: &pb::GraphProto| {
            let mut tensors = g.initializer.clone();
            tensors.sort_by(|a, b| a.name.cmp(&b.name));
            tensors
        };
        assert_eq!(sorted(&g), sorted(&expected), "opset {opset}");
    }
}

#[test]
fn test_inputs_with_a_default_stay_unless_a_quantized_range_depends_on_them() {
    // Every initializer is a model input too, so callers may replace its value.
    let mut m = graph_model(
        vec![
            node("Sub", &["X", "mean"], "x"),
            node("Conv", &["x", "first", "bias"], "c"),
            node(
                "BatchNormalization",
                &["c", "scale", "offset", "mu", "var"],
                "n",
            ),
            node("Clip", &["n", "zero", "limit"], "r"),
            node("Conv", &["r", "second"], "s"),
            node("Sub", &["s", "threshold"], "t"),
            // This one also reads two values that calibration uses up.
            node(
                "BatchNormalization",
                &["t", "scale", "offset", "mu2", "var2"],
                "u",
            ),
            node("Min", &["u", "limit"], "Y"),
        ],
        &[
            ("first", [2, 1], &[1.0, -2.0]),
            ("second", [2, 2], &[1.0, 0.5, -1.0, 1.0]),
        ],
        vec![value("Y", &[1, 2, 2, 2])],
    );
    let g = m.graph.as_mut().unwrap();
    for (name, values) in [
        ("mean", &[0.25][..]),
        ("bias", &[0.5, -0.5]),
        ("scale", &[2.0, 0.5]),
        ("offset", &[0.5, 0.25]),
        ("mu", &[0.1, -0.2]),
        ("var", &[1.0, 4.0]),
        ("zero", &[0.0]),
        ("limit", &[6.0]),
        ("threshold", &[0.75]),
        ("mu2", &[0.0, 0.0]),
        ("var2", &[1.0, 1.0]),
    ] {
        g.initializer.push(pb::TensorProto {
            name: name.into(),
            dims: if values.len() > 1 {
                vec![values.len() as i64]
            } else {
                vec![]
            },
            data_type: DataType::Float as i32,
            float_data: values.to_vec(),
            ..Default::default()
        });
    }
    let listed: Vec<_> = g
        .initializer
        .iter()
        .map(|t| value(&t.name, &t.dims))
        .collect();
    g.input.extend(listed);
    let g = calibrated(&m, [-1.0, 2.0, 0.5, -4.0], ActivationType::UInt8, &[]);
    let count = |op: &str| g.node.iter().filter(|n| n.op_type == op).count();
    assert_eq!((count("BatchNormalization"), count("Clip")), (1, 0));
    // The threshold and the last parameters only act after the last quantized value.
    let inputs: Vec<_> = g.input.iter().map(|i| i.name.as_str()).collect();
    assert_eq!(inputs, ["X", "threshold", "mu2", "var2"]);
    let has = |name: &str| g.initializer.iter().any(|t| t.name == name);
    for name in ["mean", "scale", "offset", "limit", "threshold"] {
        assert!(has(name), "{name}");
    }
}

#[test]
fn test_unsupported_calibration_preserves_existing_output() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("source.onnx");
    let dst = dir.path().join("existing.onnx");
    std::fs::write(&dst, b"existing output").unwrap();
    for case in 0..13 {
        let mut m = model();
        let mut cfg = QuantConfig::int8();
        let mut dataset = data(1.0);
        match case {
            0 => cfg.bits = 4,
            1 => {
                cfg.layer_bits.insert("conv.weight".into(), 4);
            }
            2 => m
                .graph
                .as_mut()
                .unwrap()
                .input
                .push(value("extra", &[1, 1, 2, 2])),
            // A fixed batch size other than 1 and sizes that differ from the samples.
            3 => m.graph.as_mut().unwrap().input[0] = value("X", &[2, 1, 2, 2]),
            9 => m.graph.as_mut().unwrap().input[0] = value("X", &[-1, 1, -1, 4]),
            10 => m.graph.as_mut().unwrap().input[0] = value("X", &[1, 1, 0, 2]),
            4 => dataset.samples[0][0] = f32::NAN,
            5 => m.opset_import[0].version = 6,
            // Opset 12 changed the mask of Dropout, so a model that uses it cannot be converted.
            11 => {
                m.opset_import[0].version = 11;
                let g = m.graph.as_mut().unwrap();
                let mut dropout = node("Dropout", &["Y"], "kept");
                dropout.output.push("mask".into());
                g.node.push(dropout);
                g.output.push(value("mask", &[1, 2, 2, 2]));
            }
            6 => cfg.excluded_layers.push("conv.weight".into()),
            7 => m.graph.as_mut().unwrap().initializer.push(pb::TensorProto {
                name: "conv.weight_scale".into(),
                data_type: DataType::Float as i32,
                float_data: vec![1.0],
                ..Default::default()
            }),
            8 => m.graph.as_mut().unwrap().initializer[0].float_data = vec![-f32::MAX, f32::MAX],
            12 => {
                let weight = &mut m.graph.as_mut().unwrap().initializer[0];
                weight.data_location = pb::tensor_proto::DataLocation::External as i32;
            }
            _ => unreachable!(),
        }
        std::fs::write(&src, m.encode_to_vec()).unwrap();
        let (src, dst) = (src.to_str().unwrap(), dst.to_str().unwrap());
        let error = quantize_static(src, dst, &dataset, cfg);
        let error = error.err().unwrap_or_else(|| panic!("case {case}"));
        assert_eq!(
            error.to_string().contains("external_data=False"),
            case == 12
        );
        assert_eq!(std::fs::read(dst).unwrap(), b"existing output");
    }
}
