#!/usr/bin/env python3
"""Evaluate Conv calibration on pretrained ImageNet CNNs with Imagenette images.

  python eval/vision_evaluation.py --download --binary target/release/quantize-rs

Models: ResNet-18, MobileNetV2 and SqueezeNet 1.0 from eval/models (see
validate_models.py), converted to opset 13 with batch size 1. Data: Imagenette 320px,
ten ImageNet classes. Predictions are over all 1,000 ImageNet classes. Calibration uses
its train split and accuracy its val split.

Two graphs are evaluated per model: "original" (converted only) and "folded" (after ONNX
Runtime's basic optimizations, which merge BatchNormalization into Conv and drop Dropout).
Accuracy workers run in parallel. Latency is measured afterwards with nothing else running,
alternating between variants so that machine-wide drift affects all of them.
Use a release binary: calibration runs real inference and debug builds are very slow.
Requires numpy, onnx, onnxruntime, psutil and Pillow. Artifacts stay in target/.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import time

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

from cnn_evaluation import fetch, session, sha256
from ort_utils import CPU_SESSION_CONFIG

DATA_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
DATA_SHA = "569b4497c98db6dd29f335d1f109cf315fe127053cedf69010d047f0188e158c"
CLASSES = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
           "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701}
SEED = 2026
# Suffixes accepted after a method name, such as "default+int8+unmerged".
SUFFIXES = {"int8": ["--activation-type", "int8"], "unmerged": ["--no-fold-batch-norm"], "pertensor": ["--per-tensor"], "baseline": []}
PER_CHANNEL = ["--per-channel", "--symmetric"]
# name: (file, sha256, preprocessing)
MODELS = {
    "resnet18": ("resnet18-v1-7.onnx", "4e8f8653e7a2222b3904cc3fe8e304cd8b339ce1d05fd24688162f86fb6df52c", "torch"),
    "mobilenetv2": ("mobilenetv2-7.onnx", "c1c513582d56afceff8516c73804e484c81c6a830712ab6d682253f4a3cd042f", "torch"),
    "squeezenet": ("squeezenet1.0-7.onnx", "d95e2191e056f1912a9b8f6000da3b9c7818441b9eb48137033c2adbf6398bc8", "caffe"),
}


def normalize(crops, kind):
    """uint8 RGB NHWC -> FP32 NCHW with the preprocessing each model was trained with."""
    x = crops.astype(np.float32)
    if kind == "caffe":  # BGR, 0-255, channel means subtracted
        x = x[..., ::-1] - np.array([104, 117, 123], dtype=np.float32)
    else:
        x = (x / 255 - np.array([.485, .456, .406], dtype=np.float32)) / np.array([.229, .224, .225], dtype=np.float32)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2), dtype=np.float32)


def crop(path):
    """Resize the shorter side to 256 and take the central 224x224 square."""
    with Image.open(path) as image:
        image = image.convert("RGB")
        scale = 256 / min(image.size)
        image = image.resize([max(256, round(s * scale)) for s in image.size], Image.Resampling.BILINEAR)
        left, top = [(s - 224) // 2 for s in image.size]
        return np.asarray(image.crop((left, top, left + 224, top + 224)))


def prepare_images(root, download):
    archive, data = root / "imagenette2-320.tgz", root / "imagenette"
    done = data / ".complete"
    fetch(archive, DATA_URL, DATA_SHA, download)
    if not done.exists():
        data.mkdir(exist_ok=True)
        with tarfile.open(archive) as tar:
            tar.extractall(data, filter="data")
        done.touch()
    for split, count in [("train", 1000), ("val", None)]:
        target = root / f"{split}.npz"
        if target.exists():
            continue
        files = sorted((p, label) for wnid, label in CLASSES.items()
                       for p in (data / "imagenette2-320" / split / wnid).iterdir())
        order = np.random.default_rng(SEED).permutation(len(files))[:count]
        with ThreadPoolExecutor(4) as pool:
            crops = np.stack(list(pool.map(crop, [files[i][0] for i in order])))
        temporary = target.with_suffix(".tmp.npz")
        np.savez(temporary, crops=crops, labels=np.array([files[i][1] for i in order]),
                 names=np.array([files[i][0].name for i in order]))
        temporary.replace(target)


def convert(source, target):
    """Opset 13, batch 1, initializers no longer listed as inputs; verified against the source."""
    model = onnx.load(source)
    weights = {t.name for t in model.graph.initializer}
    inputs = [v for v in model.graph.input if v.name not in weights]
    del model.graph.input[:]
    model.graph.input.extend(inputs)
    for value in [*model.graph.input, *model.graph.output]:
        value.type.tensor_type.shape.dim[0].dim_value = 1
    model.ir_version = max(model.ir_version, 7)
    model = onnx.version_converter.convert_version(model, 13)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)


def fold(source, target):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(target)
    ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
    model = onnx.load(target)
    onnx.checker.check_model(model)
    if any(n.domain not in ("", "ai.onnx") or n.op_type == "BatchNormalization" for n in model.graph.node):
        raise ValueError(f"Unexpected operators after folding: {target}")


def check_same_outputs(source, target, images):
    old, new = session(source, 1), session(target, 1)
    for image in images:
        feed = {input_name(old): image[None]}
        np.testing.assert_allclose(old.run(None, feed)[0], new.run(None, feed)[0], rtol=1e-3, atol=1e-4)


def input_name(runtime):
    return runtime.get_inputs()[0].name


def accuracy_worker(model, data, kind, first, count, output):
    with np.load(data, allow_pickle=False) as d:
        crops, labels = d["crops"][first:first + count], d["labels"][first:first + count]
    runtime = session(model, 1, save=Path(output).with_suffix(".optimized.onnx"))
    scores = np.concatenate([runtime.run(None, {input_name(runtime): normalize(c[None], kind)})[0].reshape(1, -1)
                             for c in crops])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite model output")
    top5 = np.argsort(-scores, axis=1)[:, :5]
    np.savez(output, top5=top5, labels=labels)


def latency_worker(data, kind, runs, output, *models):
    """Alternate between variants in blocks of 10 runs."""
    with np.load(data, allow_pickle=False) as d:
        images = normalize(d["crops"][:10], kind)
    runtimes = [session(model, 1) for model in models]
    feeds = [{input_name(runtimes[0]): image[None]} for image in images]
    timings = [[] for _ in models]
    for block in range(-1, runs // 10):  # block -1 is warmup
        for runtime, times in zip(runtimes, timings):
            runtime.run(None, feeds[0])
            for feed in feeds:
                start = time.perf_counter_ns()
                runtime.run(None, feed)
                if block >= 0:
                    times.append((time.perf_counter_ns() - start) / 1e6)
    Path(output).write_text(json.dumps([
        {"latency_median_ms": float(np.median(t)), "latency_p95_ms": float(np.percentile(t, 95)),
         "latency_block_median_range_ms": [float(f(np.median(np.reshape(t, (-1, 10)), axis=1))) for f in (np.min, np.max)],
         "latency_runs": len(t)} for t in timings]), encoding="utf-8")


def command(argv):
    result = subprocess.run([str(a) for a in argv], capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=1800)
    if result.returncode:
        raise RuntimeError(f"{' '.join(map(str, argv[:4]))}\n{result.stdout[-1500:]}{result.stderr[-1500:]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help='quantize-rs binary of an earlier version, used for methods with the suffix "+baseline"')
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("target/vision-evaluation"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--skip-folded", action="store_true", help="evaluate only the graphs as converted")
    parser.add_argument("--methods", nargs="+", default=["minmax", "percentile:99.99", "mse"], help='calibration methods to compare; "default" omits --method, suffixes "+int8", "+unmerged" and "+pertensor" select INT8 activations, keep BatchNormalization and use asymmetric per-tensor weights, "+baseline" uses the --baseline binary')
    parser.add_argument("--images", type=int, default=0, help="number of val images; 0 means all")
    parser.add_argument("--first-image", type=int, default=0, help="skip this many val images")
    parser.add_argument("--calibration-samples", type=int, default=100)
    parser.add_argument("--latency-runs", type=int, default=100, help="multiple of 10; 0 skips latency")
    parser.add_argument("--jobs", type=int, default=4, help="parallel accuracy workers")
    args = parser.parse_args()
    if not 0 < args.calibration_samples <= 1000 or min(args.images, args.first_image, args.latency_runs) < 0 or args.jobs < 1 or args.latency_runs % 10:
        parser.error("calibration-samples must be 1..1000; images/first-image/latency-runs >= 0; latency-runs a multiple of 10; jobs >= 1")
    if any("baseline" in m.split("+") for m in args.methods) != bool(args.baseline):
        parser.error('--baseline and a method with the suffix "+baseline" need each other')
    root, binary = args.output_dir.resolve(), args.binary.resolve(strict=True)
    baseline = args.baseline and args.baseline.resolve(strict=True)
    work = root / "models"
    work.mkdir(parents=True, exist_ok=True)
    prepare_images(root, args.download)
    with np.load(root / "train.npz", allow_pickle=False) as d:
        calibration = d["crops"][:args.calibration_samples]
    with np.load(root / "val.npz", allow_pickle=False) as d:
        total, names = len(d["labels"]), d["names"]
    count = args.images or total - args.first_image
    if count <= 0 or args.first_image + count > total:
        parser.error(f"only {total} val images are available")

    def build(name):
        """Return [(graph, variant, path)] for one model."""
        file, digest, kind = MODELS[name]
        source = Path(__file__).resolve().parent / "models" / file
        if sha256(source) != digest:
            raise ValueError(f"Checksum mismatch: {source}")
        images = normalize(calibration, kind)
        samples = work / f"{name}-calibration.npy"
        np.save(samples, images)
        graphs = {g: work / f"{name}-{g}-fp32.onnx" for g in ("original", "folded")}
        convert(source, graphs["original"])
        fold(graphs["original"], graphs["folded"])
        built = []
        for graph, fp32 in graphs.items():
            if graph == "folded" and args.skip_folded:
                continue
            check_same_outputs(source, fp32, images[:20])
            built.append((graph, "fp32", fp32))
            proto = onnx.load(fp32).graph
            conv = {n.input[1] for n in proto.node if n.op_type == "Conv"}
            flags = [f for t in proto.initializer if t.name not in conv for f in ("--exclude", t.name)]
            path = work / f"{name}-{graph}-weight_int8.onnx"
            command([binary, "quantize", fp32, "-o", path, *PER_CHANNEL, *flags])
            built.append((graph, "weight_int8", path))
            for method in args.methods:
                path = work / f"{name}-{graph}-{method.replace(':', '_')}.onnx"
                base, *extra = method.split("+")
                choice = [] if base == "default" else ["--method", base]
                choice += [flag for e in extra for flag in SUFFIXES[e]]
                choice += [] if "pertensor" in extra else PER_CHANNEL
                tool = baseline if "baseline" in extra else binary
                command([tool, "calibrate", fp32, "-o", path, "--data", samples, *choice, *flags])
                built.append((graph, f"calibrated_{method}", path))
        return built

    start = time.time()
    with ThreadPoolExecutor(min(args.jobs, len(args.models))) as pool:
        built = dict(zip(args.models, pool.map(build, args.models)))
    print(f"models built in {time.time() - start:.0f}s", flush=True)
    script, val = Path(__file__).resolve(), root / "val.npz"
    tasks = [(m, p) for m, variants in built.items() for _, _, p in variants]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda t: command([sys.executable, script, "_accuracy", t[1], val, MODELS[t[0]][2],
                                         args.first_image, count, t[1].with_suffix(".npz")]), tasks))
    print(f"accuracy done at {time.time() - start:.0f}s", flush=True)
    results = {}
    for model, variants in built.items():
        latency = [{}] * len(variants)
        if args.latency_runs:
            output = work / f"{model}-latency.json"
            command([sys.executable, script, "_latency", val, MODELS[model][2], args.latency_runs, output,
                     *[p for _, _, p in variants]])
            latency = json.loads(output.read_text(encoding="utf-8"))
        for (graph, variant, path), timing in zip(variants, latency):
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as d:
                top5, labels = d["top5"], d["labels"]
            right = top5[:, 0] == labels
            entry = {"top1": float(right.mean()), "top5": float((top5 == labels[:, None]).any(1).mean()),
                     "model_bytes": path.stat().st_size, "model_sha256": sha256(path), **timing,
                     "optimized_ops": dict(Counter(f"{n.domain or 'ai.onnx'}::{n.op_type}" for n in
                                                   onnx.load(path.with_suffix(".optimized.onnx")).graph.node))}
            if (graph, variant) == ("original", "fp32"):
                base_right, base_top1 = right, top5[:, 0]
            else:
                # Paired comparison with the original FP32 model on the same images.
                lost, gained = int((base_right & ~right).sum()), int((~base_right & right).sum())
                diff = (gained - lost) / count
                error = 1.96 * np.sqrt(lost + gained - (gained - lost) ** 2 / count) / count
                entry.update(top1_change_pp=100 * diff,
                             top1_change_95ci_pp=[100 * (diff - error), 100 * (diff + error)],
                             same_top1_as_fp32=float((top5[:, 0] == base_top1).mean()))
            results.setdefault(model, {}).setdefault(graph, {})[variant] = entry
            low, high = entry.get("top1_change_95ci_pp", (0, 0))
            print(f"{model:11} {graph:8} {variant:27} top1={entry['top1']:.2%} "
                  f"change={entry.get('top1_change_pp', 0):+.2f}pp [{low:+.2f},{high:+.2f}] "
                  f"size={entry['model_bytes'] / 1e6:.2f}MB median={entry.get('latency_median_ms', float('nan')):.1f}ms "
                  f"blocks={[round(x, 1) for x in entry.get('latency_block_median_range_ms', [])]}", flush=True)
    report = {"evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
              "data": {"url": DATA_URL, "sha256": DATA_SHA, "seed": SEED, "val_images": count, "first_val_image": args.first_image,
                       "val_images_from_imagenet_val": int(sum(str(n).startswith("ILSVRC2012_val") for n in names[args.first_image:args.first_image + count])),
                       "calibration_samples": args.calibration_samples,
                       "classes_scored": "argmax over all 1000 ImageNet classes"},
              "environment": {"platform": platform.platform(), "processor": platform.processor(),
                              "python": platform.python_version(), "onnx": onnx.__version__,
                              "onnxruntime": ort.__version__, "numpy": np.__version__,
                              "provider": "CPUExecutionProvider", "intra_op_threads": 1,
                              "session_config": CPU_SESSION_CONFIG},
              "binary_sha256": sha256(binary), **({"baseline_sha256": sha256(baseline)} if baseline else {}), "source_sha256": {m: MODELS[m][1] for m in args.models},
              "results": results}
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_accuracy":
        accuracy_worker(*sys.argv[2:5], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7])
    elif len(sys.argv) > 1 and sys.argv[1] == "_latency":
        latency_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), *sys.argv[5:])
    else:
        main()
