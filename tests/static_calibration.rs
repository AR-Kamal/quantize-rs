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
    let outputs = ["mul", "conv", "pool", "excluded", "a"];
    let m = graph_model(
        vec![
            node("Add", &["X", "X"], "before"),
            node("Relu", &["before"], "a"),
            // Reads "a" before the first Conv does.
            node("Mul", &["a", "a"], "mul"),
            node("Conv", &["a", "selected"], "conv"),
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
    let mul = producer(&g, "mul");
    assert_eq!(quantization(&g, &mul.input[0]).0, "a");
    assert_eq!(mul.input[0], mul.input[1]);
    let conv = producer(&g, quantization(&g, "conv").0);
    assert_eq!(conv.input[0], mul.input[0]);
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

#[test]
fn test_unsupported_calibration_preserves_existing_output() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("source.onnx");
    let dst = dir.path().join("existing.onnx");
    std::fs::write(&dst, b"existing output").unwrap();
    for case in 0..9 {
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
            3 => m.graph.as_mut().unwrap().input[0] = value("X", &[-1, 1, 2, 2]),
            4 => dataset.samples[0][0] = f32::NAN,
            5 => m.opset_import[0].version = 11,
            6 => cfg.excluded_layers.push("conv.weight".into()),
            7 => m.graph.as_mut().unwrap().initializer.push(pb::TensorProto {
                name: "conv.weight_scale".into(),
                data_type: DataType::Float as i32,
                float_data: vec![1.0],
                ..Default::default()
            }),
            8 => m.graph.as_mut().unwrap().initializer[0].float_data = vec![-f32::MAX, f32::MAX],
            _ => unreachable!(),
        }
        std::fs::write(&src, m.encode_to_vec()).unwrap();
        assert!(
            quantize_static(src.to_str().unwrap(), dst.to_str().unwrap(), &dataset, cfg).is_err(),
            "case {case}"
        );
        assert_eq!(std::fs::read(&dst).unwrap(), b"existing output");
    }
}
