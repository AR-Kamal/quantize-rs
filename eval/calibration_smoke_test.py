#!/usr/bin/env python3
"""Validate static Conv calibration against held-out synthetic inputs in ORT.

Requires numpy, onnx and onnxruntime. --python also tests an installed wheel.
This is a deterministic correctness regression, not a real-dataset accuracy or
latency benchmark. Calibration and held-out samples share the same distribution.
"""
import argparse
from contextlib import nullcontext
import pickle
import platform
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from ort_utils import CPU_SESSION_CONFIG, cpu_session_options
from onnx import TensorProto, helper, numpy_helper


def build_model(path):
    rng = np.random.default_rng(12)
    # Chain exercises reuse of a quantized upstream Conv output and preservation
    # of public graph outputs. Node names deliberately differ from tensor names.
    graph = helper.make_graph(
        [helper.make_node("Conv", ["X", "first.weight"], ["hidden"], name="first", kernel_shape=[1, 1]),
         helper.make_node("Conv", ["hidden", "second.weight"], ["Y"], name="second", kernel_shape=[1, 1])],
        "static_conv_smoke",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2, 8, 8])],
        [numpy_helper.from_array(rng.normal(0, 0.2, (4, 3, 1, 1)).astype(np.float32), "first.weight"),
         numpy_helper.from_array(rng.normal(0, 0.2, (2, 4, 1, 1)).astype(np.float32), "second.weight")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def build_batch_norm_model(path, dead_channel=False):
    """Conv -> BatchNormalization -> Relu -> Dropout -> Conv -> BatchNormalization, like common CNN exports.

    dead_channel zeroes one BatchNormalization scale, as in pruned models: the channel only outputs its offset.
    """
    rng = np.random.default_rng(34)
    nodes, tensors, value = [], [], "X"
    for i, (inputs, outputs) in enumerate([(3, 4), (4, 2)]):
        nodes += [helper.make_node("Conv", [value, f"w{i}"], [f"c{i}"], kernel_shape=[3, 3], pads=[1] * 4),
                  helper.make_node("BatchNormalization", [f"c{i}", f"s{i}", f"b{i}", f"m{i}", f"v{i}"], ["Y" if i else "n0"])]
        tensors += [numpy_helper.from_array(a.astype(np.float32), f"{name}{i}") for name, a in [
            ("w", rng.normal(0, 0.2, (outputs, inputs, 3, 3))), ("s", rng.uniform(0.5, 2, outputs)),
            ("b", rng.normal(0, 0.3, outputs)), ("m", rng.normal(0, 0.1, outputs)), ("v", rng.uniform(0.05, 0.5, outputs))]]
        if not i:
            if dead_channel:
                for name, number in [("s0", 0.0), ("b0", 1.0)]:
                    tensor = next(t for t in tensors if t.name == name)
                    values = numpy_helper.to_array(tensor).copy()
                    values[0] = number
                    tensor.CopyFrom(numpy_helper.from_array(values, name))
            # The opset 13 Dropout form with a ratio input and an unused mask output.
            nodes += [helper.make_node("Relu", ["n0"], ["r0"]), helper.make_node("Dropout", ["r0", "ratio"], ["d0", "mask"])]
            tensors.append(numpy_helper.from_array(np.float32(0.5), "ratio"))
            value = "d0"
    graph = helper.make_graph(nodes, "batch_norm_smoke", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 8, 8])],
                              [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2, 8, 8])], tensors)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def build_relu_model(path, pool=False):
    """Residual block: Conv -> Relu -> Conv -> Add with the Relu output -> ReLU6 -> Conv.

    pool puts an AveragePool between the first Relu and the second Conv.
    """
    rng = np.random.default_rng(56)
    nodes = [helper.make_node("Conv", ["X", "w0"], ["c"], kernel_shape=[1, 1]), helper.make_node("Relu", ["c"], ["r"])]
    if pool:
        nodes.append(helper.make_node("AveragePool", ["r"], ["p"], kernel_shape=[3, 3], pads=[1] * 4))
    nodes += [helper.make_node("Conv", ["p" if pool else "r", "w1"], ["s"], kernel_shape=[1, 1]), helper.make_node("Add", ["s", "r"], ["a"]),
              helper.make_node("Clip", ["a", "zero", "six"], ["b"]), helper.make_node("Conv", ["b", "w2"], ["Y"], kernel_shape=[1, 1])]
    tensors = [numpy_helper.from_array(np.float32(value), name) for name, value in [("zero", 0), ("six", 6)]]
    tensors += [numpy_helper.from_array(rng.normal(0, 2, (outputs, inputs, 1, 1)).astype(np.float32), f"w{i}")
                for i, (inputs, outputs) in enumerate([(3, 4), (4, 4), (4, 2)])]
    graph = helper.make_graph(nodes, "relu_smoke", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 8, 8])],
                              [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2, 8, 8])], tensors)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def build_max_pool_model(path):
    """Conv -> Relu -> MaxPool, then a Conv beside a second MaxPool, as in Inception blocks."""
    rng = np.random.default_rng(67)
    nodes = [helper.make_node("Conv", ["X", "w0"], ["c"], kernel_shape=[1, 1]), helper.make_node("Relu", ["c"], ["r"]),
             helper.make_node("MaxPool", ["r"], ["p"], kernel_shape=[3, 3], strides=[2, 2], ceil_mode=1),
             helper.make_node("Conv", ["p", "w1"], ["s"], kernel_shape=[1, 1]),
             helper.make_node("MaxPool", ["p"], ["q"], kernel_shape=[3, 3], pads=[1] * 4),
             helper.make_node("Conv", ["q", "w2"], ["t"], kernel_shape=[1, 1]), helper.make_node("Add", ["s", "t"], ["a"]),
             helper.make_node("Conv", ["a", "w3"], ["Y"], kernel_shape=[1, 1])]
    tensors = [numpy_helper.from_array(rng.normal(0, 0.5, (outputs, inputs, 1, 1)).astype(np.float32), f"w{i}")
               for i, (inputs, outputs) in enumerate([(3, 4), (4, 4), (4, 4), (4, 2)])]
    graph = helper.make_graph(nodes, "max_pool_smoke", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 8, 8])],
                              [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2, 4, 4])], tensors)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def build_exported_model(path, opset, open_sizes=False):
    """Conv -> ReLU6 -> Dropout -> Conv -> flatten, written the way exporters did for this opset.

    open_sizes leaves batch, height and width open and records an inner shape with the same names.
    """
    rng = np.random.default_rng(78)
    tensors = [numpy_helper.from_array(rng.normal(0, 0.5, shape).astype(np.float32), name)
               for name, shape in [("w0", (4, 3, 3, 3)), ("b0", 4), ("w1", (2, 4, 1, 1)), ("b1", 2)]]
    tensors += [numpy_helper.from_array(np.int64(0), "first"), numpy_helper.from_array(np.int64([-1]), "rest")]

    def with_settings(op, value, output, since, **settings):
        """Attributes that became inputs at opset `since`."""
        if opset < since:
            return helper.make_node(op, [value], [output], **{k: v.tolist() for k, v in settings.items()})
        tensors.extend(numpy_helper.from_array(v, f"{output}_{k}") for k, v in settings.items())
        return helper.make_node(op, [value, *(f"{output}_{k}" for k in settings)], [output])

    nodes = [helper.make_node("Conv", ["X", "w0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1] * 4),
             with_settings("Clip", "c0", "r", 11, min=np.float32(0), max=np.float32(6)),
             with_settings("Dropout", "r", "d", 12, ratio=np.float32(0.5)),
             helper.make_node("Conv", ["d", "w1", "b1"], ["c1"], kernel_shape=[1, 1]),
             helper.make_node("Shape", ["c1"], ["shape"]), helper.make_node("Gather", ["shape", "first"], ["n"]),
             with_settings("Unsqueeze", "n", "batch", 13, axes=np.int64([0])),
             helper.make_node("Concat", ["batch", "rest"], ["target"], axis=0), helper.make_node("Reshape", ["c1", "target"], ["Y"])]
    sizes = ["N", 3, "height", "width"] if open_sizes else [1, 3, 8, 8]
    inputs = [helper.make_tensor_value_info("X", TensorProto.FLOAT, sizes)]
    if opset < 9:  # IR version 3 requires this.
        inputs += [helper.make_tensor_value_info(t.name, t.data_type, t.dims) for t in tensors]
    graph = helper.make_graph(nodes, "exported_smoke", inputs, [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [sizes[0], "values"])],
                              tensors, value_info=[helper.make_tensor_value_info("c1", TensorProto.FLOAT, [sizes[0], 2, *sizes[2:]])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 3 if opset < 9 else 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def build_threshold_model(path):
    """Conv -> Relu -> Conv -> subtract a threshold. Every stored value is a model input too, so callers can replace it."""
    rng = np.random.default_rng(80)
    tensors = [numpy_helper.from_array(rng.normal(0, 0.5, shape).astype(np.float32), name)
               for name, shape in [("w0", (4, 3, 3, 3)), ("b0", 4), ("w1", (2, 4, 1, 1)), ("b1", 2)]]
    tensors.append(numpy_helper.from_array(np.float32([0.25]), "threshold"))
    nodes = [helper.make_node("Conv", ["X", "w0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1] * 4), helper.make_node("Relu", ["c0"], ["r"]),
             helper.make_node("Conv", ["r", "w1", "b1"], ["scores"], kernel_shape=[1, 1]), helper.make_node("Sub", ["scores", "threshold"], ["Y"])]
    inputs = [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 8, 8])]
    inputs += [helper.make_tensor_value_info(t.name, t.data_type, t.dims) for t in tensors]
    graph = helper.make_graph(nodes, "threshold_smoke", inputs, [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2, 8, 8])], tensors)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def build_softmax_model(path):
    """Conv -> Softmax over the channels -> Conv."""
    rng = np.random.default_rng(81)
    tensors = [numpy_helper.from_array(rng.normal(0, 1, (4, 3, 1, 1)).astype(np.float32), "w0"),
               numpy_helper.from_array(rng.normal(0, 1, (2, 4, 1, 1)).astype(np.float32), "w1")]
    nodes = [helper.make_node("Conv", ["X", "w0"], ["c"], kernel_shape=[1, 1]), helper.make_node("Softmax", ["c"], ["p"], axis=1),
             helper.make_node("Conv", ["p", "w1"], ["Y"], kernel_shape=[1, 1])]
    save_image_model(path, nodes, tensors, [1, 2, 8, 8])


def build_clipped_input_model(path):
    """The first operator limits the model input to the range from 0 to 1."""
    rng = np.random.default_rng(82)
    tensors = [numpy_helper.from_array(rng.normal(0, 0.5, (4, 3, 3, 3)).astype(np.float32), "w0"),
               numpy_helper.from_array(rng.normal(0, 0.5, (2, 4, 1, 1)).astype(np.float32), "w1"),
               numpy_helper.from_array(np.float32(0), "zero"), numpy_helper.from_array(np.float32(1), "one")]
    nodes = [helper.make_node("Clip", ["X", "zero", "one"], ["x"]), helper.make_node("Conv", ["x", "w0"], ["c"], kernel_shape=[3, 3], pads=[1] * 4),
             helper.make_node("Relu", ["c"], ["r"]), helper.make_node("Conv", ["r", "w1"], ["Y"], kernel_shape=[1, 1])]
    save_image_model(path, nodes, tensors, [1, 2, 8, 8])


def build_limits_model(path):
    """Two ReLUs in a row after a sum, and a LeakyReLU whose result is limited to the range from -1 to 1."""
    rng = np.random.default_rng(93)  # After the Clip, the highest integer stands for 1.001, slightly more than the limit.
    tensors = [numpy_helper.from_array(rng.normal(0, 0.5, shape).astype(np.float32), f"w{i}")
               for i, shape in enumerate([(4, 3, 1, 1), (4, 3, 1, 1), (4, 4, 1, 1), (2, 4, 1, 1)])]
    tensors += [numpy_helper.from_array(np.float32(-1), "low"), numpy_helper.from_array(np.float32(1), "high")]
    conv = lambda source, weight, output: helper.make_node("Conv", [source, weight], [output], kernel_shape=[1, 1])
    nodes = [conv("X", "w0", "a"), conv("X", "w1", "b"), helper.make_node("Add", ["a", "b"], ["s"]), helper.make_node("Relu", ["s"], ["r"]),
             helper.make_node("Relu", ["r"], ["q"]), conv("q", "w2", "c"), helper.make_node("LeakyRelu", ["c"], ["l"], alpha=0.1),
             helper.make_node("Clip", ["l", "low", "high"], ["z"]), conv("z", "w3", "Y")]
    save_image_model(path, nodes, tensors, [1, 2, 8, 8])


def build_denoiser_model(path):
    """Two Conv nodes estimate the noise, and the last node subtracts it from the model input."""
    rng = np.random.default_rng(83)
    tensors = [numpy_helper.from_array(rng.normal(0, 0.3, (4, 3, 3, 3)).astype(np.float32), "w0"),
               numpy_helper.from_array(rng.normal(0, 0.02, (3, 4, 3, 3)).astype(np.float32), "w1")]
    nodes = [helper.make_node("Conv", ["X", "w0"], ["c"], kernel_shape=[3, 3], pads=[1] * 4), helper.make_node("Relu", ["c"], ["r"]),
             helper.make_node("Conv", ["r", "w1"], ["noise"], kernel_shape=[3, 3], pads=[1] * 4), helper.make_node("Sub", ["X", "noise"], ["Y"])]
    save_image_model(path, nodes, tensors, [1, 3, 8, 8])


def build_average_pool_model(path, opset=19):
    """The last windows of the AveragePool end outside the image. On integers, ONNX Runtime gets them wrong with count_include_pad."""
    rng = np.random.default_rng(84)
    tensors = [numpy_helper.from_array(rng.normal(0, 0.5, (4, 3, 1, 1)).astype(np.float32), "w0"),
               numpy_helper.from_array(rng.normal(0, 0.5, (2, 4, 1, 1)).astype(np.float32), "w1")]
    nodes = [helper.make_node("Conv", ["X", "w0"], ["c"], kernel_shape=[1, 1]),
             helper.make_node("AveragePool", ["c"], ["p"], kernel_shape=[3, 3], strides=[3, 3], ceil_mode=1, count_include_pad=1),
             helper.make_node("Conv", ["p", "w1"], ["Y"], kernel_shape=[1, 1])]
    save_image_model(path, nodes, tensors, [1, 2, 3, 3], opset)


def save_image_model(path, nodes, tensors, output, opset=13):
    graph = helper.make_graph(nodes, path.stem, [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 8, 8])],
                              [helper.make_tensor_value_info("Y", TensorProto.FLOAT, output)], tensors)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def build_resampling_model(path, opset):
    """Conv nodes behind operators that calibration has to compute like ONNX Runtime. Returns the tensors they read."""
    rng = np.random.default_rng(79)
    tensors = [numpy_helper.from_array(rng.normal(0, 0.5, shape).astype(np.float32), name) for name, shape in [("w0", (4, 3, 3, 3)), ("w1", (2, 4, 1, 1))]]
    positions = np.stack([rng.integers(0, size, (1, 4, 5, 5)) for size in (1, 4, 8, 8)], axis=-1)
    tensors += [numpy_helper.from_array(np.float32([1, 1, 2, 2]), "factors"), numpy_helper.from_array(np.int64([1, 4, 13, 3]), "sizes"),
                numpy_helper.from_array(np.float32([1, 1, 0.5, 0.5]), "halves"), numpy_helper.from_array(np.float32([]), "empty"),
                numpy_helper.from_array(np.int64([0, 0, 1, 1, 0, 0, 1, 1]), "pads"), numpy_helper.from_array(positions, "positions")]
    linear = [("half_pixel", ["", "factors"]), ("half_pixel", ["", "", "sizes"]), ("pytorch_half_pixel", ["", "", "sizes"]),
              ("align_corners", ["", "", "sizes"]), ("asymmetric", ["", "factors"])]
    nodes = [helper.make_node("Resize", ["c0", *inputs], [f"r{i}"], mode="linear", coordinate_transformation_mode=mode)
             for i, (mode, inputs) in enumerate(linear)]
    # PyTorch wrote empty tensors for the inputs that it does not use.
    nodes += [helper.make_node("Resize", ["c0", "empty", "empty", "sizes"], ["r5"], mode="nearest", coordinate_transformation_mode="asymmetric", nearest_mode="floor"),
              helper.make_node("AveragePool", ["c0"], ["r6"], kernel_shape=[3, 3], strides=[3, 3], ceil_mode=1, count_include_pad=1),
              helper.make_node("Resize", ["c0", "", "halves"], ["r7"], mode="nearest", coordinate_transformation_mode="asymmetric", nearest_mode="ceil"),
              helper.make_node("Pad", ["c0", "pads", ""], ["r8"]), helper.make_node("GatherND", ["c0", "positions"], ["r9"])]
    names = [n.output[0] for n in nodes]
    nodes = [helper.make_node("Conv", ["X", "w0"], ["c0"], kernel_shape=[3, 3], pads=[1] * 4), *nodes,
             *(helper.make_node("Conv", [name, "w1"], [f"y_{name}"], name=f"after_{name}", kernel_shape=[1, 1]) for name in names)]
    graph = helper.make_graph(nodes, "resampling_smoke", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 8, 8])],
                              [helper.make_tensor_value_info(f"y_{name}", TensorProto.FLOAT, None) for name in names], tensors)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    onnx.save(model, path)
    return names


def check_ranges(src, dst, tensors, samples):
    """With minmax, each Conv input must have the range that ONNX Runtime finds."""
    source, graph = onnx.load(src), onnx.load(dst).graph
    source.graph.output.extend(onnx.ValueInfoProto(name=name) for name in tensors)
    for node in source.graph.node:
        # Up to opset 18, ONNX Runtime 1.24 also counts pixels outside the image. PyTorch and newer versions do not.
        if node.op_type == "AveragePool" and source.opset_import[0].version < 19:
            node.attribute.remove(next(a for a in node.attribute if a.name == "count_include_pad"))
    reference = ort.InferenceSession(source.SerializeToString(), providers=["CPUExecutionProvider"])
    values = [reference.run(tensors, {"X": s[None]}) for s in samples]
    scales = {n.output[0]: numpy_helper.to_array(next(t for t in graph.initializer if t.name == n.input[1])) for n in graph.node if n.op_type == "DequantizeLinear"}
    for i, name in enumerate(tensors):
        expected = (max(0, *(v[i].max() for v in values)) - min(0, *(v[i].min() for v in values))) / 255
        actual = next(scales[n.input[0]] for n in graph.node if n.name == f"after_{name}")
        assert abs(actual / expected - 1) < 1e-4, (dst.name, name, float(actual), float(expected))


def check_removed_relus(src, dst, samples, expected):
    """Putting the removed Relu and Clip nodes back before their QuantizeLinear must not change any output bit."""
    source, model = onnx.load(src).graph, onnx.load(dst)
    graph, nodes = model.graph, []
    kept = {n.output[0] for n in graph.node if n.op_type in ("Relu", "Clip")}
    removed = {n.output[0]: n for n in source.node if n.op_type in ("Relu", "Clip") and n.output[0] not in kept}
    assert len(removed) == expected, (dst.name, sorted(removed))
    dequantized = {n.input[0]: n.output[0] for n in graph.node if n.op_type == "DequantizeLinear"}
    for node in graph.node:
        if node.op_type == "QuantizeLinear" and dequantized[node.output[0]] in removed:
            relu = removed.pop(dequantized[node.output[0]])
            nodes.append(helper.make_node(relu.op_type, [node.input[0], *relu.input[1:]], [node.input[0] + "_relu"]))
            node.input[0] += "_relu"
        nodes.append(node)
    assert not removed, (dst.name, "not quantized", sorted(removed))
    names = {t.name for t in graph.initializer}
    limits = [t for t in source.initializer if t.name in ("zero", "six") and t.name not in names]
    model.graph.CopyFrom(helper.make_graph(nodes, graph.name, graph.input, graph.output, [*graph.initializer, *limits]))
    options = cpu_session_options()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    ours, restored = [ort.InferenceSession(m, options, providers=["CPUExecutionProvider"]) for m in (str(dst), model.SerializeToString())]
    for sample in samples:
        np.testing.assert_array_equal(ours.run(None, {"X": sample[None]})[0], restored.run(None, {"X": sample[None]})[0], err_msg=dst.name)


def delete_relu(path):
    """Delete one Relu, as a faulty conversion would."""
    model = onnx.load(path)
    relu = next(n for n in model.graph.node if n.op_type == "Relu")
    model.graph.node.remove(relu)
    for node in model.graph.node:
        node.input[:] = [relu.input[0] if name == relu.output[0] else name for name in node.input]
    onnx.save(model, path)


def run(binary, *args, ok=True):
    p = subprocess.run([binary, *map(str, args)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if ok and p.returncode:
        raise AssertionError(p.stdout + p.stderr)
    if not ok and p.returncode == 0:
        raise AssertionError("invalid configuration unexpectedly succeeded")
    return p


def with_integer_biases(path):
    """The model with every Conv bias rounded to the INT32 steps of an integer Conv, input scale * weight scale.

    ONNX Runtime rounds them when it fuses the QDQ pairs. Without this, an output within about 0.001 steps of a
    rounding boundary can differ by one step (measured: about 1 in 1,000 outputs).
    """
    model = onnx.load(path)
    tensors = {t.name: t for t in model.graph.initializer}
    scales = {n.output[0]: numpy_helper.to_array(tensors[n.input[1]]).astype(np.float64)
              for n in model.graph.node if n.op_type == "DequantizeLinear"}
    for node in model.graph.node:
        if node.op_type == "Conv" and len(node.input) > 2 and node.input[0] in scales and node.input[1] in scales:
            bias, step = tensors[node.input[2]], scales[node.input[0]] * scales[node.input[1]]
            rounded = np.round(numpy_helper.to_array(bias) / step) * step
            bias.CopyFrom(numpy_helper.from_array(rounded.astype(np.float32), bias.name))
    return model.SerializeToString()


def check_accuracy(src, dst, samples, parity=True):
    onnx.checker.check_model(str(dst))
    ref = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    options = cpu_session_options()
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.optimized_model_filepath = str(dst.with_suffix(".unoptimized.onnx"))
    unfused = ort.InferenceSession(str(dst), options, providers=["CPUExecutionProvider"])
    optimized_options = cpu_session_options()
    optimized_options.log_severity_level = 3
    optimized_options.optimized_model_filepath = str(dst.with_suffix(".optimized.onnx"))
    fused = ort.InferenceSession(str(dst), optimized_options, providers=["CPUExecutionProvider"])
    exact_options = cpu_session_options()
    exact_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    exact = ort.InferenceSession(with_integer_biases(dst), exact_options, providers=["CPUExecutionProvider"])
    for sample_index, sample in enumerate(samples):
        inputs = {"X": sample[None]}
        expected = ref.run(None, inputs)[0]
        a = unfused.run(None, inputs)[0]
        b = fused.run(None, inputs)[0]
        context = f"{dst.name}, ORT {ort.__version__}, sample={sample_index}"
        errors = {}
        for mode, actual in [("unoptimized", a), ("optimized", b)]:
            assert actual.shape == expected.shape, f"{context}: {mode} output shape"
            assert np.isfinite(actual).all(), f"{context}: {mode} nonfinite output"
            errors[mode] = float(np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-8))
        if any(error >= 0.05 for error in errors.values()):
            np.savez(dst.with_suffix(".failure.npz"), input=sample[None], expected=expected,
                     unoptimized=a, optimized=b)
        assert all(error < 0.05 for error in errors.values()), f"{context}: relative RMSE {errors}, limit=0.05"
        if parity:
            np.testing.assert_allclose(exact.run(None, inputs)[0], b, atol=1e-5, rtol=1e-4, err_msg=context)


def output_error(src, dst, samples):
    """Mean relative difference between the outputs of both models in ONNX Runtime."""
    reference, quantized = [ort.InferenceSession(str(p), cpu_session_options(), providers=["CPUExecutionProvider"]) for p in (src, dst)]
    pairs = [(reference.run(None, {"X": s[None]})[0], quantized.run(None, {"X": s[None]})[0]) for s in samples]
    return float(np.mean([np.linalg.norm(actual - expected) / np.linalg.norm(expected) for expected, actual in pairs]))


def check_automatic_choice(output, src, dst, samples):
    """The CLI must report what ONNX Runtime measures and use the best method. Returns the reported values."""
    errors = {method: float(error) / 100 for method, error in re.findall(r"^  (\S+): ([\d.]+)%$", output, re.MULTILINE)}
    chosen = re.search(r"^Using (\S+)$", output, re.MULTILINE).group(1)
    assert len(errors) > 1 and errors[chosen] == min(errors.values()), output
    measured = output_error(src, dst, samples)
    assert abs(measured - errors[chosen]) < 0.0005, f"{dst.name}: reported {errors[chosen]}, ONNX Runtime {measured}"
    return errors, chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--python", action="store_true", dest="python_api")
    parser.add_argument("--artifacts", type=Path, help="Keep generated models and data in this directory for diagnosis")
    args = parser.parse_args()
    args.binary = str(Path(args.binary).resolve(strict=True))
    ort.set_default_logger_severity(3)  # It warns about every stored value that callers can replace.
    print(f"Platform {platform.platform()}, ONNX Runtime {ort.__version__}, ONNX {onnx.__version__}, NumPy {np.__version__}, session options {CPU_SESSION_CONFIG}", flush=True)
    if args.artifacts:
        args.artifacts.mkdir(parents=True, exist_ok=True)
    directory = nullcontext(args.artifacts) if args.artifacts else tempfile.TemporaryDirectory()
    with directory as td:
        root = Path(td)
        src, data = root / "model.onnx", root / "samples.npy"
        build_model(src)
        rng = np.random.default_rng(42)
        calibration = rng.uniform(-1, 1, (24, 3, 8, 8)).astype(np.float32)
        np.save(data, calibration)
        held_out = rng.uniform(-1, 1, (5, 3, 8, 8)).astype(np.float32)
        np.save(root / "held_out.npy", held_out)
        for method in ["minmax", "percentile:99.999", "percentile:99.99", "percentile:99.9", "entropy", "mse"]:
            print(f"[check] {method}: CLI Conv calibration", flush=True)
            dst = root / f"{method.replace(':', '_')}.onnx"
            run(args.binary, "calibrate", src, "--data", data, "-o", dst, "--method", method, "--per-channel", "--symmetric")
            graph = onnx.load(dst).graph
            assert sum(n.op_type == "QuantizeLinear" for n in graph.node) == 3
            check_accuracy(src, dst, held_out)
            assert json.loads(run(args.binary, "validate", src, dst, "--format", "json").stdout)["validation_passed"]
            assert json.loads(run(args.binary, "benchmark", src, dst, "--format", "json").stdout)["structure_preserved"]
            print(f"[ok] {method}: activation QDQ, ORT accuracy and optimization parity")
        print("[check] automatic choice of the method", flush=True)
        default = root / "default.onnx"
        output = run(args.binary, "calibrate", src, "--data", data, "-o", default, "--per-channel", "--symmetric").stdout
        errors, chosen = check_automatic_choice(output, src, default, calibration)
        for method, error in errors.items():
            path = root / f"{method.replace(':', '_')}.onnx"
            assert abs(output_error(src, path, calibration) - error) < 0.0005, method
            assert (path.read_bytes() == default.read_bytes()) == (method == chosen), method
        output = run(args.binary, "calibrate", src, "--data", data, "-o", root / "auto.onnx", "--method", "auto").stdout
        assert check_automatic_choice(output, src, root / "auto.onnx", calibration) == (errors, chosen)
        assert (root / "auto.onnx").read_bytes() == default.read_bytes()
        # Large samples leave too few steps for small ones, whatever the method: the user must be told.
        mixed, warning = root / "mixed.npy", "may have lost much accuracy"
        np.save(mixed, calibration * np.where(np.arange(len(calibration)) % 2, 1000, 1).astype(np.float32)[:, None, None, None])
        assert warning not in run(args.binary, "calibrate", src, "--data", data, "-o", root / "auto.onnx").stderr
        assert warning in run(args.binary, "calibrate", src, "--data", mixed, "-o", root / "auto.onnx").stderr
        # Every weight setting must run in ORT; asymmetric per-channel weights once did not.
        for name, flags in [("per_channel_only", ["--per-channel"]), ("no_weight_flags", []),
                            ("per_tensor", ["--per-tensor"]), ("per_tensor_symmetric", ["--per-tensor", "--symmetric"])]:
            path = root / f"{name}.onnx"
            run(args.binary, "calibrate", src, "--data", data, "-o", path, *flags)
            check_accuracy(src, path, held_out)
        for name in ["per_channel_only", "no_weight_flags"]:
            assert default.read_bytes() == (root / f"{name}.onnx").read_bytes(), name
        for name in ["per_tensor", "per_tensor_symmetric"]:
            scales = next(t for t in onnx.load(root / f"{name}.onnx").graph.initializer if t.name == "first.weight_scale")
            assert numpy_helper.to_array(scales).size == 1, name
        signed = root / "signed.onnx"
        output = run(args.binary, "calibrate", src, "--data", data, "-o", signed, "--per-channel", "--symmetric", "--activation-type", "int8").stdout
        check_automatic_choice(output, src, signed, calibration)
        for path, expected in [(default, TensorProto.UINT8), (signed, TensorProto.INT8)]:
            check_accuracy(src, path, held_out)
            graph = onnx.load(path).graph
            types = {t.name: t.data_type for t in graph.initializer}
            assert {types[n.input[2]] for n in graph.node if n.op_type == "QuantizeLinear"} == {expected}
        # Unsigned activations must let ORT run every Conv in this graph on integers.
        operators = [n.op_type for n in onnx.load(default.with_suffix(".optimized.onnx")).graph.node]
        assert "Conv" not in operators and operators.count("QLinearConv") == 2, operators
        print("[check] BatchNormalization merged into Conv", flush=True)
        bn_src = root / "bn.onnx"
        build_batch_norm_model(bn_src)
        for name, flags, remaining in [("bn_merged", [], 0), ("bn_kept", ["--no-fold-batch-norm"], 2),
                                       ("bn_per_tensor", ["--per-tensor"], 2)]:
            path = root / f"{name}.onnx"
            output = run(args.binary, "calibrate", bn_src, "--data", data, "-o", path, "--symmetric", *flags).stdout
            check_automatic_choice(output, bn_src, path, calibration)
            operators = [n.op_type for n in onnx.load(path).graph.node]
            assert operators.count("BatchNormalization") == remaining and operators.count("Dropout") == 1, (name, operators)
            check_accuracy(bn_src, path, held_out)
            assert json.loads(run(args.binary, "validate", bn_src, path, "--format", "json").stdout)["validation_passed"]
            assert json.loads(run(args.binary, "benchmark", bn_src, path, "--format", "json").stdout)["structure_preserved"], name
        operators = [n.op_type for n in onnx.load(root / "bn_merged.optimized.onnx").graph.node]
        assert "Conv" not in operators and operators.count("QLinearConv") == 2, operators
        # The merged bias of a dead channel once overflowed INT32 in ORT and vanished without an error.
        dead_src = root / "dead.onnx"
        build_batch_norm_model(dead_src, dead_channel=True)
        for name, flags in [("dead_merged", []), ("dead_kept", ["--no-fold-batch-norm"]), ("dead_per_tensor", ["--per-tensor"])]:
            path = root / f"{name}.onnx"
            run(args.binary, "calibrate", dead_src, "--data", data, "-o", path, *flags)
            check_accuracy(dead_src, path, held_out)
        print("[check] ReLU replaced by quantization", flush=True)
        relu_src, pool_src = root / "relu.onnx", root / "relu_pool.onnx"
        build_relu_model(relu_src)
        build_relu_model(pool_src, pool=True)
        for name, source, flags, removed in [("relu_default", relu_src, [], 2), ("relu_minmax", relu_src, ["--method", "minmax"], 2),
                                             ("relu_signed", relu_src, ["--activation-type", "int8"], 2),
                                             ("relu_per_tensor", relu_src, ["--per-tensor"], 2), ("relu_pool_kept", pool_src, [], 1)]:
            path = root / f"{name}.onnx"
            output = run(args.binary, "calibrate", source, "--data", data, "-o", path, *flags).stdout
            if "--method" not in flags:
                check_automatic_choice(output, source, path, calibration)
            check_accuracy(source, path, held_out)
            check_removed_relus(source, path, held_out, removed)
            assert json.loads(run(args.binary, "validate", source, path, "--format", "json").stdout)["validation_passed"]
            assert json.loads(run(args.binary, "benchmark", source, path, "--format", "json").stdout)["structure_preserved"], name
        # Every Conv and the Add run on integers. AveragePool must not, because that is slow.
        operators = [n.op_type for n in onnx.load(root / "relu_default.optimized.onnx").graph.node]
        assert (operators.count("QLinearConv"), operators.count("QLinearAdd")) == (3, 1), operators
        assert not {"Conv", "Add", "Relu", "Clip"} & set(operators), operators
        operators = [n.op_type for n in onnx.load(root / "relu_pool_kept.optimized.onnx").graph.node]
        assert operators.count("QLinearConv") == 3 and "QLinearAveragePool" not in operators, operators
        # A Relu that is missing for another reason must be noticed.
        run(args.binary, "quantize", pool_src, "-o", root / "relu_weights.onnx")
        for name in ["relu_weights", "relu_pool_kept"]:
            for complete in (True, False):
                report = run(args.binary, "benchmark", pool_src, root / f"{name}.onnx", "--format", "json").stdout
                assert json.loads(report)["structure_preserved"] == complete, (name, complete)
                if complete:
                    delete_relu(root / f"{name}.onnx")
        print("[check] MaxPool between quantized values", flush=True)
        source = root / "max_pool.onnx"
        build_max_pool_model(source)
        # A percentile would give the output of a MaxPool a different range than its input.
        for name, flags in [("default", []), ("percentile", ["--method", "percentile:99.9"])]:
            path = root / f"max_pool_{name}.onnx"
            run(args.binary, "calibrate", source, "--data", data, "-o", path, *flags)
            check_accuracy(source, path, held_out)
            # ONNX Runtime converts the model input to integers once and only converts the output back.
            operators = [n.op_type for n in onnx.load(path.with_suffix(".optimized.onnx")).graph.node]
            assert (operators.count("QuantizeLinear"), operators.count("DequantizeLinear")) == (1, 1), (path.name, operators)
            assert sum(op in ("MaxPool", "NhwcMaxPool") for op in operators) == 2, (path.name, operators)
        print("[check] open input sizes and older opsets", flush=True)
        ranges = []
        for opset in (7, 10, 11, 12, 13, 17):
            for sizes in ("fixed", "open"):
                source, path = [root / f"exported_{opset}_{sizes}{suffix}.onnx" for suffix in ("", "_int8")]
                build_exported_model(source, opset, open_sizes=sizes == "open")
                output = run(args.binary, "calibrate", source, "--data", data, "-o", path).stdout
                check_automatic_choice(output, source, path, calibration)
                check_accuracy(source, path, held_out)
                for command, passed in [("validate", "validation_passed"), ("benchmark", "structure_preserved")]:
                    report = json.loads(run(args.binary, command, source, path, "--format", "json").stdout)
                    # Weights that are listed as inputs do not count.
                    assert report[passed] and report["original_inputs"] == report["quantized_inputs"] == 1, (path.name, report)
                before, model = onnx.load(source).graph, onnx.load(path)
                graph = model.graph
                assert model.opset_import[0].version == max(opset, 13), path.name
                # Open sizes stay open, and weights that were listed as inputs become constants.
                assert ([*graph.input], [*graph.output]) == ([before.input[0]], [*before.output]), path.name
                # If a bias is not constant, ONNX Runtime 1.22 adds Div and Round nodes that round it
                # while running, and then ignores it in the integer Conv.
                operators = {n.op_type for n in onnx.load(path.with_suffix(".optimized.onnx")).graph.node}
                assert "QLinearConv" in operators and not {"Conv", "Clip", "Div", "Round"} & operators, (path.name, operators)
                ranges.append({t.name: numpy_helper.to_array(t).tolist() for t in graph.initializer if t.name.endswith("scale")})
                if sizes == "open":
                    quantized, original = [ort.InferenceSession(str(p), cpu_session_options(), providers=["CPUExecutionProvider"]) for p in (path, source)]
                    single = np.concatenate([quantized.run(None, {"X": s[None]})[0] for s in held_out])
                    np.testing.assert_array_equal(quantized.run(None, {"X": held_out})[0], single, err_msg=path.name)
                    other = {"X": np.random.default_rng(90).uniform(-1, 1, (2, 3, 5, 12)).astype(np.float32)}
                    expected, actual = original.run(None, other)[0], quantized.run(None, other)[0]
                    assert np.linalg.norm(actual - expected) < 0.05 * np.linalg.norm(expected), path.name
        assert len(ranges[0]) == 6 and all(r == ranges[0] for r in ranges), "the sizes and the opset must not change the ranges"
        print("[check] stored values that callers can replace", flush=True)
        source, path = root / "threshold.onnx", root / "threshold_int8.onnx"
        build_threshold_model(source)
        output = run(args.binary, "calibrate", source, "--data", data, "-o", path).stdout
        check_automatic_choice(output, source, path, calibration)
        check_accuracy(source, path, held_out)
        # The quantized ranges depend on the other values.
        assert [i.name for i in onnx.load(path).graph.input] == ["X", "threshold"]
        operators = {n.op_type for n in onnx.load(path.with_suffix(".optimized.onnx")).graph.node}
        assert "QLinearConv" in operators and not {"Conv", "Div", "Round"} & operators, operators
        original, quantized = [ort.InferenceSession(str(p), cpu_session_options(), providers=["CPUExecutionProvider"]) for p in (source, path)]
        for sample in held_out:
            inputs = {"X": sample[None], "threshold": np.float32([1.5])}
            expected, actual = original.run(None, inputs)[0], quantized.run(None, inputs)[0]
            assert np.linalg.norm(actual - expected) < 0.05 * np.linalg.norm(expected), path.name
        # A file that lost the stored value needs another input than the original, and validate must notice.
        lost, broken = onnx.load(path), root / "threshold_lost.onnx"
        lost.graph.initializer.remove(next(t for t in lost.graph.initializer if t.name == "threshold"))
        onnx.save(lost, broken)
        for model, complete in [(path, True), (broken, False)]:
            report = run(args.binary, "validate", source, model, "--format", "json", ok=complete).stdout
            assert json.loads(report)["validation_passed"] == complete, model.name
        print("[check] Softmax, AveragePool, limited values and a model input with two readers", flush=True)
        for build in (build_softmax_model, build_average_pool_model, build_clipped_input_model, build_limits_model, build_denoiser_model):
            source = root / f"{build.__name__[6:]}.onnx"
            path = source.with_stem(source.stem + "_int8")
            build(source)
            result = run(args.binary, "calibrate", source, "--data", data, "-o", path)
            check_automatic_choice(result.stdout, source, path, calibration)
            # tract was not tested with opset 19. One warning is enough, although several methods are compared.
            assert result.stderr.count("only tested up to opset") == (build is build_average_pool_model), result.stderr
            # Values above the calibrated range may change the noise estimate, but not the image itself.
            samples = held_out * (1.5 if build is build_denoiser_model else 1)
            # The integer Softmax of ONNX Runtime rounds differently than the FP32 one.
            check_accuracy(source, path, samples, parity=build is not build_softmax_model)
            assert json.loads(run(args.binary, "validate", source, path, "--format", "json").stdout)["validation_passed"], path.name
            assert json.loads(run(args.binary, "benchmark", source, path, "--format", "json").stdout)["structure_preserved"], path.name
            operators = {n.op_type for n in onnx.load(path.with_suffix(".optimized.onnx")).graph.node}
            assert not {"Conv", "Softmax", "Clip", "Relu"} & operators, (path.name, operators)
        # From opset 19 on, ONNX Runtime 1.22 and newer ignore pixels outside the image in FP32. Older opsets must give the same result.
        source, path = root / "average_pool_17.onnx", root / "average_pool_17_int8.onnx"
        build_average_pool_model(source, opset=17)
        run(args.binary, "calibrate", source, "--data", data, "-o", path)
        check_accuracy(root / "average_pool_model.onnx", path, held_out)
        print("[check] ranges behind operators that tract computes differently", flush=True)
        for opset in (17, 19):
            source, path = root / f"resampling_{opset}.onnx", root / f"resampling_{opset}_int8.onnx"
            tensors = build_resampling_model(source, opset)
            run(args.binary, "calibrate", source, "--data", data, "-o", path, "--method", "minmax")
            check_ranges(source, path, tensors, calibration)
        dst = root / "excluded.onnx"
        run(args.binary, "calibrate", src, "--data", data, "-o", dst, "--exclude", "second.weight", "--method", "minmax")
        g = onnx.load(dst).graph
        assert any(t.name == "second.weight" for t in g.initializer)
        assert sum(n.op_type == "QuantizeLinear" for n in g.node) == 2
        check_accuracy(src, dst, held_out)
        for flags in [["--bits", "4"], ["--native-int4"], ["--min-elements", "99999"], ["--layer-bits", "first.weight=4"]]:
            before = dst.read_bytes()
            run(args.binary, "calibrate", src, "--data", data, "-o", dst, *flags, ok=False)
            assert dst.read_bytes() == before
        run(args.binary, "calibrate", src, "--data", root / "missing.data", "-o", dst, ok=False)
        if args.python_api:
            print("[check] Python Conv calibration", flush=True)
            import quantize_rs
            report = quantize_rs.quantize_with_calibration(str(src), str(dst), calibration_data=str(data), per_channel=True, symmetric=True)
            assert dst.read_bytes() == default.read_bytes()
            assert report.method == chosen and report.output_errors.keys() == errors.keys(), report
            # The CLI rounds to hundredths of a percent.
            assert all(abs(report.output_errors[m] - error) < 0.000051 for m, error in errors.items()), (report, errors)
            # Another process can return the report.
            for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
                copy = pickle.loads(pickle.dumps(report, protocol))
                assert (type(copy), copy.method, copy.output_errors) == (type(report), report.method, report.output_errors), copy
            report = quantize_rs.quantize_with_calibration(str(src), str(dst), calibration_data=str(data), method="minmax")
            assert dst.read_bytes() == (root / "minmax.onnx").read_bytes()
            assert (report.method, report.output_errors) == ("minmax", {}), report
            for per_channel, expected in [({}, "no_weight_flags"), ({"per_channel": False}, "per_tensor")]:
                quantize_rs.quantize_with_calibration(str(src), str(dst), calibration_data=str(data), **per_channel)
                assert dst.read_bytes() == (root / f"{expected}.onnx").read_bytes(), expected
            quantize_rs.quantize_with_calibration(str(src), str(dst), calibration_data=str(data), per_channel=True, symmetric=True,
                                                 activation_type="int8")
            assert dst.read_bytes() == signed.read_bytes()
            for fold, expected in [(True, "bn_merged"), (False, "bn_kept")]:
                quantize_rs.quantize_with_calibration(str(bn_src), str(dst), calibration_data=str(data), per_channel=True,
                                                     symmetric=True, fold_batch_norm=fold)
                assert dst.read_bytes() == (root / f"{expected}.onnx").read_bytes()
            quantize_rs.quantize_with_calibration(str(src), str(dst), calibration_data=str(data), per_channel=True, symmetric=True,
                                                 excluded_layers=["second.weight"], min_elements=1, layer_bits={"first.weight": 8})
            g = onnx.load(dst).graph
            assert any(t.name == "second.weight" for t in g.initializer)
            assert sum(n.op_type == "QuantizeLinear" for n in g.node) == 2
            check_accuracy(src, dst, held_out)
            for kwargs in [{}, {"calibration_data": str(data), "activation_type": "int4"}, {"calibration_data": str(data), "bits": 4}, {"calibration_data": str(data), "min_elements": 99999},
                           {"calibration_data": str(data), "layer_bits": {"first.weight": 4}}]:
                before = dst.read_bytes()
                try:
                    quantize_rs.quantize_with_calibration(str(src), str(dst), **kwargs)
                except (ValueError, RuntimeError):
                    pass
                else:
                    raise AssertionError(f"invalid Python calibration accepted: {kwargs}")
                assert dst.read_bytes() == before
            print("[ok] Python calibration selection, errors and ORT execution")
    print("STATIC CALIBRATION SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
