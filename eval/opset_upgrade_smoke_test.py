#!/usr/bin/env python3
"""Check that raising a model's opset keeps every operator valid and unchanged.

Per-tensor INT8 needs opset 10, per-channel INT8 needs 13 and native INT4 needs
21. Operators whose definition changed on the way must be converted, or the
command must fail without writing a file.

Each generated model is a Conv followed by one affected operator. The Conv
weights are 0 or +/-0.5, which symmetric INT8 and INT4 store exactly, so the
quantized model has to reproduce the FP32 output. No downloads. Requires numpy,
onnx and onnxruntime.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, defs, helper, numpy_helper

MODES = {
    "INT8": (10, ["--symmetric"]),
    "per-channel INT8": (13, ["--symmetric", "--per-channel"]),
    "native INT4": (21, ["--symmetric", "--bits", "4", "--native-int4"]),
}
HIGHEST_OPSET = max(opset for opset, _ in MODES.values())
SHAPE = [2, 4, 6, 6]
F, I = TensorProto.FLOAT, TensorProto.INT64
REDUCE = ["L1", "L2", "LogSum", "LogSumExp", "Max", "Mean", "Min", "Prod", "Sum", "SumSquare"]

# Operators that gained an attribute whose default keeps the earlier behavior.
SAME_DEFAULT = {
    "ArgMax", "ArgMin", "AveragePool", "Cast", "CastLike", "Constant", "DepthToSpace",
    "DequantizeLinear", "GRU", "GatherND", "LSTM", "LpPool", "MaxPool", "QuantizeLinear",
    "RNN", "Reshape", "ScatterElements", "ScatterND", "Shape",
}
# Erf only stopped accepting integers, which ONNX Runtime never ran.
NEVER_RAN = {"Erf"}


class Case:
    """`nodes` read the Conv output "C" and write the graph outputs.

    `refused_from` is the first opset the operator cannot be converted to, and
    `refusal` is text the error must contain.
    """

    def __init__(self, label, opset, nodes, inits=None, outputs=("Y",), refused_from=None,
                 refusal="cannot raise the opset", infer=False, declare_mask=False, ir=None, listed=False):
        self.label, self.opset, self.nodes = f"{label} (opset {opset})", opset, nodes
        self.inits, self.outputs = inits or {}, outputs
        self.refused_from, self.refusal = refused_from, refusal
        self.infer, self.declare_mask, self.ir, self.listed = infer, declare_mask, ir, listed

    def build(self):
        channels = SHAPE[1]
        weight = np.zeros((channels, channels, 1, 1), np.float32)
        for i in range(channels):
            weight[i, (i + 1) % channels] = 0.5 if i % 2 else -0.5
        inits = [numpy_helper.from_array(weight, "W")]
        inits += [numpy_helper.from_array(v, k) for k, v in self.inits.items()]
        inputs = [helper.make_tensor_value_info("X", F, SHAPE)]
        ir = self.ir or (8 if self.opset <= 18 else 9)
        if ir < 4 or self.listed:  # Initializers also had to be graph inputs. Since then, they may be.
            inputs += [helper.make_tensor_value_info(t.name, t.data_type, t.dims) for t in inits]
        graph = helper.make_graph(
            [helper.make_node("Conv", ["X", "W"], ["C"]), *self.nodes], "opset_upgrade", inputs,
            [helper.make_tensor_value_info(o, I if o.startswith("I") else F, None) for o in self.outputs],
            inits)
        if self.declare_mask:
            kind = F if self.opset < 10 else TensorProto.BOOL
            graph.value_info.append(helper.make_tensor_value_info("mask", kind, SHAPE))
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", self.opset)])
        model.ir_version = ir
        return model


def node(op, inputs=("C",), outputs=("Y",), **attributes):
    return helper.make_node(op, list(inputs), list(outputs), **attributes)


def ints(*values):
    return np.array(values, np.int64)


def floats(*values):
    return np.array(values, np.float32)


def cases():
    out = []
    add = lambda *args, **kwargs: out.append(Case(*args, **kwargs))
    for kind in REDUCE:
        op = "Reduce" + kind
        # ReduceLogSum needs positive values.
        source = [node("Abs", outputs=["A"])]
        for opset in [9, 12] + ([17] if kind != "Sum" else []):
            add(f"{op} axes", opset, source + [node(op, ["A"], axes=[2, 3], keepdims=0)])
        add(f"{op} default axes", 12, source + [node(op, ["A"])])
        add(f"{op} negative axis", 12, source + [node(op, ["A"], axes=[-1])])

    for opset in [9, 12]:
        add("Unsqueeze", opset, [node("Unsqueeze", axes=[0, 3])])
        add("Squeeze", opset, [node("Unsqueeze", outputs=["U"], axes=[0]), node("Squeeze", ["U"], axes=[0])])
        add("Squeeze default", opset, [node("Unsqueeze", outputs=["U"], axes=[0]), node("Squeeze", ["U"])])
        add("Split sizes", opset, [node("Split", outputs=["Y", "Z"], axis=1, split=[1, 3])], outputs=("Y", "Z"))
        add("Split equal", opset, [node("Split", outputs=["Y", "Z"], axis=1)], outputs=("Y", "Z"))
    for opset in [13, 17]:
        add("Split equal", opset, [node("Split", outputs=["Y", "Z", "V"], axis=2)], outputs=("Y", "Z", "V"))
        add("Split sizes", opset, [node("Split", ["C", "s"], ["Y", "Z"], axis=1)], {"s": ints(3, 1)}, ("Y", "Z"))

    add("Slice", 9, [node("Slice", starts=[1, 0], ends=[3, -2], axes=[1, 2])])
    add("Slice default axes", 9, [node("Slice", starts=[0, 1], ends=[1, 9223372036854775807])])
    add("TopK", 9, [node("TopK", outputs=["Y", "I"], k=2, axis=1)], outputs=("Y", "I"))
    for opset in [9, 10]:
        add("Clip min max", opset, [node("Clip", min=-0.2, max=0.3)])
        add("Clip min", opset, [node("Clip", min=0.0)])
        add("Clip max", opset, [node("Clip", max=0.25)])
        add("Clip none", opset, [node("Clip")])
        pads = [0, 0, 1, 2, 0, 0, 2, 1]
        add("Pad", opset, [node("Pad", pads=pads)])
        add("Pad value", opset, [node("Pad", pads=pads, value=0.7)])
        add("Pad reflect", opset, [node("Pad", pads=pads, mode="reflect")])
        add("Pad edge", opset, [node("Pad", pads=pads, mode="edge", value=0.7)])
        index = np.array([[[[0, 1, 2, 3, 0, 1]]]], np.int64)
        add("Scatter", opset, [node("Scatter", ["C", "i", "u"], axis=1)],
            {"i": index, "u": np.full(index.shape, 9, np.float32)})
        add("Scatter default axis", opset, [node("Scatter", ["C", "i", "u"])],
            {"i": index % 2, "u": np.full(index.shape, 9, np.float32)})
    for mode in ["nearest", "linear"]:
        add(f"Upsample {mode}", 8, [node("Upsample", mode=mode, scales=[1.0, 1.0, 2.0, 1.5])])
        add(f"Upsample {mode}", 9, [node("Upsample", ["C", "s"], mode=mode)], {"s": floats(1, 1, 2, 1.5)})
        # ONNX Runtime rounded up when shrinking and down when enlarging. The Identity
        # hides the scales, like the ones that PyTorch computes for `interpolate(size=...)`.
        for label, scales in [("up", (1, 1, 2, 1.5)), ("down", (1, 1, 0.5, 0.7)), ("mixed", (1, 1, 2, 0.7))]:
            add(f"Resize {mode} {label}", 10, [node("Resize", ["C", "s"], mode=mode)], {"s": floats(*scales)})
            add(f"Resize {mode} {label}, computed scales", 10,
                [node("Identity", ["s"], ["t"]), node("Resize", ["C", "t"], mode=mode)],
                {"s": floats(*scales)})
        add(f"Upsample {mode}, computed scales", 9,
            [node("Identity", ["s"], ["t"]), node("Upsample", ["C", "t"], mode=mode)], {"s": floats(1, 1, 2, 1.5)})
    add("Upsample default", 9, [node("Upsample", ["C", "s"])], {"s": floats(1, 1, 3, 2)})
    # The way PyTorch wrote `interpolate(size=...)`: opset 11 and 12 require roi and scales.
    empty = {"roi": floats(), "none": floats(), "size": ints(*SHAPE[:2], 9, 4)}
    for opset in [11, 12]:
        for listed in [False, True]:
            add(f"Resize to a size, weights listed as inputs: {listed}", opset, [node("Resize", ["C", "roi", "none", "size"], mode="linear")], empty, listed=listed)
        constants = [node("Constant", [], [name], value=numpy_helper.from_array(floats())) for name in ("roi", "none")]
        add("Resize to a size, Constant nodes", opset, [*constants, node("Resize", ["C", "roi", "none", "size"], mode="linear")], {"size": empty["size"]})
        add("Resize with scales", opset, [node("Resize", ["C", "roi", "s"], mode="linear")], {"roi": floats(), "s": floats(1, 1, 2, 1.5)}, listed=True)

    # Before opset 13 these flattened all dimensions from `axis` on.
    for op in ["Softmax", "LogSoftmax", "Hardmax"]:
        for label, attributes in [("default axis", {}), ("axis 0", {"axis": 0}), ("axis 2", {"axis": 2}),
                                  ("axis 3", {"axis": 3}), ("axis -1", {"axis": -1}), ("axis -2", {"axis": -2})]:
            # The Identity hides the output shape, so only the "with shapes" models reveal the rank.
            nodes = [node(op, outputs=["S"], **attributes), node("Identity", ["S"])]
            for opset in [9, 12] if attributes.get("axis", 0) >= 0 else [12]:
                add(f"{op} {label}", opset, nodes)
            add(f"{op} {label} with shapes", 12, nodes, infer=True)
        add(f"{op} classifier", 12, [node("Flatten", outputs=["f"], axis=1), node(op, ["f"], axis=1)])

    stats = {"s": floats(1, 2, 0.5, 1), "b": floats(0, 1, -1, 0.5), "m": floats(0.1, 0, -0.1, 0), "v": floats(1, 4, 2, 0.5)}
    norm = ["C", "s", "b", "m", "v"]
    add("BatchNormalization spatial", 8, [node("BatchNormalization", norm, spatial=1)], stats)
    per_value = {name: np.full(SHAPE[1:], value, np.float32) for name, value in zip("sbmv", [2, 1, 0.1, 4])}
    add("BatchNormalization not spatial", 8, [node("BatchNormalization", norm, spatial=0)], per_value, refused_from=9)
    for opset in [9, 13]:
        add("BatchNormalization", opset, [node("BatchNormalization", norm)], stats)
    # Not at opset 13: INT8 keeps that opset, and ONNX Runtime itself crashes on these outputs.
    add("BatchNormalization, unnamed outputs", 9, [node("BatchNormalization", norm, ["Y", "", "", "", ""])], stats)
    for opset in [7, 10]:
        add("Dropout ratio", opset, [node("Dropout", ratio=0.3)])
        add("Dropout default", opset, [node("Dropout")])
        # The mask was a float before opset 10. It was all 0 before opset 12 and is all 1 since.
        add("Dropout, unused mask", opset, [node("Dropout", outputs=["Y", "mask"])], declare_mask=True)
        use = [node("Dropout", outputs=["D", "mask"]), node("Cast", ["mask"], ["M"], to=F), node("Add", ["D", "M"])]
        add("Dropout, used mask", opset, use, refused_from=10 if opset < 10 else 12)

    rng = np.random.default_rng(3)
    grid = {"g": rng.uniform(-1.1, 1.1, (2, 5, 7, 2)).astype(np.float32)}
    add("GridSample default", 16, [node("GridSample", ["C", "g"])], grid)
    for mode in ["bilinear", "bicubic", "nearest"]:
        add(f"GridSample {mode}", 16, [node("GridSample", ["C", "g"], mode=mode, padding_mode="border")], grid)
    rois = {"r": np.array([[0, 0, 4, 4], [1, 1.5, 5, 4]], np.float32), "b": ints(0, 1)}
    roi = dict(output_height=2, output_width=3, sampling_ratio=2)
    for opset in [10, 15]:
        add("RoiAlign", opset, [node("RoiAlign", ["C", "r", "b"], **roi)], rois)
    add("RoiAlign half_pixel", 16, [node("RoiAlign", ["C", "r", "b"], coordinate_transformation_mode="half_pixel", **roi)], rois)

    signal = [node("Unsqueeze", ["C", "last"], ["U"])]
    add("DFT default axis", 17, signal + [node("DFT", ["U"])], {"last": ints(4)})
    add("DFT axis", 17, signal + [node("DFT", ["U"], axis=2)], {"last": ints(4)})
    add("DFT length", 17, signal + [node("DFT", ["U", "n"], axis=3)], {"last": ints(4), "n": np.array(4, np.int64)})

    step = helper.make_graph(
        [node("Add", ["state", "x"], ["sum"]), node("Identity", ["sum"], ["y"])], "step",
        [helper.make_tensor_value_info(n, F, SHAPE[2:]) for n in ["state", "x"]],
        [helper.make_tensor_value_info(n, F, SHAPE[2:]) for n in ["sum", "y"]])
    # Weight selection already refuses models with subgraphs, whatever their opset.
    add("Scan", 8, [node("Scan", ["", "s", "C"], ["Z", "Y"], body=step, num_scan_inputs=1)],
        {"s": np.zeros([SHAPE[0], *SHAPE[2:]], np.float32)}, ("Z", "Y"), refused_from=9, refusal="subgraph")

    add("ReduceMean, IR version 3", 8, [node("ReduceMean", axes=[1])], ir=3)
    return out


def types(schema, parameter):
    for constraint in schema.type_constraints:
        if constraint.type_param_str == parameter.type_str:
            return set(constraint.allowed_type_strs)
    return {parameter.type_str}


def changed_operators():
    """Operators whose definition changed incompatibly at an opset we may cross."""
    history = {}
    for schema in defs.get_all_schemas_with_history():
        if schema.domain == "":
            history.setdefault(schema.name, {})[schema.since_version] = schema
    default = lambda a: a.default_value.SerializeToString()
    changed = set()
    for name, versions in history.items():
        numbers = sorted(versions)
        for old, new in zip(numbers, numbers[1:]):
            a, b = versions[old], versions[new]
            # No valid model can contain an operator that was already deprecated.
            if not 7 < new <= HIGHEST_OPSET or a.deprecated:
                continue
            shared = set(a.attributes) & set(b.attributes)
            tensors = [*zip(a.inputs, b.inputs), *zip(a.outputs, b.outputs)]
            if (b.deprecated or set(a.attributes) - set(b.attributes)
                    or any(default(a.attributes[k]) != default(b.attributes[k]) for k in shared)
                    or b.max_output < a.max_output or b.min_input > a.min_input
                    or any(types(a, before) - types(b, after) for before, after in tensors)
                    or (set(b.attributes) - set(a.attributes) and name not in SAME_DEFAULT)):
                changed.add(name)
    return changed - NEVER_RAN


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.log_severity_level = 4
    return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])


def run_case(binary, root, number, case):
    """Return one (mode, problem or None) pair per mode."""
    source = root / f"{number}.onnx"
    model = case.build()
    x = np.random.default_rng(number).normal(size=SHAPE).astype(np.float32)
    expected = session(model.SerializeToString()).run(None, {"X": x})
    for info, value in zip(model.graph.output, expected, strict=True):
        info.CopyFrom(helper.make_tensor_value_info(info.name, info.type.tensor_type.elem_type, value.shape))
    if case.infer:
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    onnx.save(model, source)
    results = []
    for mode, (opset, flags) in MODES.items():
        target = root / f"{number}-{opset}.onnx"
        done = subprocess.run([str(binary), "quantize", str(source), "-o", str(target), *flags],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        log = done.stdout + done.stderr
        try:
            if case.refused_from and case.refused_from <= opset:
                assert done.returncode != 0 and case.refusal in log, f"no error about '{case.refusal}': {log}"
                assert not target.exists(), "refused, but wrote a file"
                results.append((mode, None))
                continue
            if done.returncode != 0:
                raise AssertionError("refused: " + log.strip().splitlines()[-1])
            saved = onnx.load(target)
            assert saved.opset_import[0].version == max(case.opset, opset), "wrong opset"
            onnx.checker.check_model(saved)
            if opset == HIGHEST_OPSET:
                report = subprocess.run([str(binary), "benchmark", str(source), str(target), "--format", "json"],
                                        capture_output=True, check=True, timeout=120)
                assert json.loads(report.stdout)["structure_preserved"], "benchmark reports a changed structure"
            actual = session(str(target)).run(None, {"X": x})
            for want, got in zip(expected, actual, strict=True):
                assert want.shape == got.shape, f"shape {want.shape} became {got.shape}"
                np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
            results.append((mode, None))
        except Exception as error:  # Report every operator, not only the first problem.
            text = " ".join(str(error).split())
            # A Windows pipe may not accept characters such as the CLI's check marks.
            results.append((mode, text[:230].encode("ascii", "replace").decode()))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    print(f"ONNX Runtime {ort.__version__}, ONNX {onnx.__version__}, NumPy {np.__version__}", flush=True)

    selected = cases()
    tested = {n.op_type for case in selected for n in case.nodes}
    missing = changed_operators() - tested
    assert not missing, f"no test case for operators that changed by opset {HIGHEST_OPSET}: {sorted(missing)}"

    failures = checked = 0
    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(run_case, binary, Path(directory), i, case) for i, case in enumerate(selected)]
        for case, job in zip(selected, jobs):
            for mode, problem in job.result():
                checked += 1
                if problem:
                    failures += 1
                    print(f"[FAIL] {case.label}, {mode}: {problem}")
    if failures:
        raise SystemExit(f"OPSET UPGRADE SMOKE TEST FAILED: {failures} of {checked} checks")
    print(f"OPSET UPGRADE SMOKE TEST PASSED: {checked} checks on {len(selected)} models")


if __name__ == "__main__":
    main()
