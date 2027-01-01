#!/usr/bin/env python3
"""Compare the speed of calibrated models with an earlier version of quantize-rs.

  python eval/speed_check.py --download --binary target/release/quantize-rs --baseline OLD/quantize-rs

Run this before a release. A change can make the three models of vision_evaluation.py faster and
others slower; these 18 cover the common layouts of vision networks. Speed does not depend on the
values of the weights, so 17 models come from torchvision with random ones. Only YOLOX-nano is
downloaded. Both versions use the same calibration method, because choosing one automatically
means nothing with random weights.

Each number is a median over several rounds. A round measures FP32, the baseline and the new
version one after the other, with only one model in memory, so that drift of the machine affects
all of them. Five rounds can still be off by almost 10%. A model that looks slower by more than
half of --limit therefore gets ten more, and the check fails if it is still slower by more than
--limit. Without --baseline, there is only the comparison with FP32.

Nothing else should run on the computer. Allow about ten minutes.

Requires numpy, onnx, onnxruntime, psutil, torch and torchvision. The models stay in
target/speed-check and take about 2 GB.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import psutil

from cnn_evaluation import fetch, session, sha256
from ort_utils import CPU_SESSION_CONFIG

YOLOX_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
YOLOX_SHA = "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"
MODELS = ["resnet18", "mobilenet_v2_relu", "squeezenet1_0", "alexnet", "convnext_tiny",
          "deeplabv3_mobilenet_v3_large", "densenet121", "efficientnet_b0", "googlenet",
          "inception_v3", "lraspp_mobilenet_v3_large", "mnasnet1_0", "mobilenet_v2",
          "mobilenet_v3_large", "regnet_y_400mf", "resnet50", "shufflenet_v2_x1_0", "yolox_nano"]
SIZES = {"inception_v3": 299, "yolox_nano": 416}  # all others 224
SEED = 2026


def export(name, target):
    """Write a torchvision model with random weights. Runs in its own process, which frees the memory."""
    import torch
    from torch import nn
    from torchvision import models

    class Output(nn.Module):
        """Segmentation models return a dictionary."""
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            y = self.model(x)
            return y["out"] if isinstance(y, dict) else y

    torch.manual_seed(SEED)
    options = {"weights": None}
    if name in ("googlenet", "inception_v3"):
        options |= {"init_weights": False, "aux_logits": False}
    if hasattr(models.segmentation, name):
        model = getattr(models.segmentation, name)(weights_backbone=None, **options)
    else:
        model = getattr(models, name.removesuffix("_relu"))(**options)
    if name.endswith("_relu"):  # like the MobileNetV2 of the ONNX Model Zoo
        for module in list(model.modules()):
            for key, child in list(module.named_children()):
                if isinstance(child, nn.ReLU6):
                    setattr(module, key, nn.ReLU())
    size = SIZES.get(name, 224)
    temporary = target.with_suffix(".tmp")
    torch.onnx.export(Output(model.eval()), torch.zeros(1, 3, size, size), str(temporary),
                      opset_version=17, input_names=["input"], dynamo=False)
    temporary.replace(target)


def prepare(names, root, download):
    """FP32 models at opset 13 or newer, which version 0.11 needs."""
    paths = {name: root / f"{name}.onnx" for name in names}
    missing = [name for name in names if not paths[name].exists()]
    if "yolox_nano" in missing:
        missing.remove("yolox_nano")
        source = root / "yolox_nano-original.onnx"
        fetch(source, YOLOX_URL, YOLOX_SHA, download)
        onnx.save(onnx.version_converter.convert_version(onnx.load(source), 13), paths["yolox_nano"])
    if missing:
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            for name in missing:
                print(f"exporting {name}", flush=True)
                pool.submit(export, name, paths[name]).result()
    return paths


def calibrate(binary, model, samples, method, target):
    command = [str(binary), "calibrate", str(model), "--data", str(samples), "-o", str(target), "--method", method]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"{binary} could not calibrate {model}:\n{result.stdout}{result.stderr}")


def latency(path, sample, threads, seconds):
    """Median milliseconds per run."""
    runtime = session(path, threads)
    feed = {runtime.get_inputs()[0].name: sample}
    for _ in range(3):
        runtime.run(None, feed)
    times = []
    while len(times) < 5 or sum(times) < seconds:
        start = time.perf_counter()
        runtime.run(None, feed)
        times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times))


def add_rounds(times, measure, count):
    """Alternate the order, so that a machine that slows down does not favor one variant."""
    for i in range(count):
        for variant in list(times) if i % 2 == 0 else reversed(list(times)):
            times[variant].append(measure(variant))


def ratio(times, variant, reference):
    """Time of `variant` divided by that of `reference`, compared within each round."""
    return float(np.median(np.divide(times[variant], times[reference])))


def compare(variants, measure, rounds, limit):
    """Latencies of all rounds, and whether the new version is more than `limit` percent slower."""
    times = {variant: [] for variant in variants}
    add_rounds(times, measure, rounds)
    if "baseline" not in times:
        return times, False
    if ratio(times, "new", "baseline") > 1 + limit / 200:
        add_rounds(times, measure, 2 * rounds)
    return times, ratio(times, "new", "baseline") > 1 + limit / 100


def version(binary):
    return subprocess.run([str(binary), "--version"], capture_output=True, text=True, check=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path, required=True, help="release build of the new version")
    parser.add_argument("--baseline", type=Path, help="release build of the version to compare with")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS, metavar="MODEL")
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--method", default="percentile:99.99")
    parser.add_argument("--limit", type=float, default=10, help="allowed slowdown in percent")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=0.3, help="time to measure per model and round")
    parser.add_argument("--download", action="store_true", help="fetch YOLOX-nano if it is missing")
    parser.add_argument("--root", type=Path, default=Path("target/speed-check"))
    parser.add_argument("--output", type=Path, help="default: report.json in --root")
    args = parser.parse_args()
    ort.set_default_logger_severity(3)
    binaries = {"baseline": args.baseline, "new": args.binary}
    binaries = {name: path.resolve() for name, path in binaries.items() if path}
    args.root.mkdir(parents=True, exist_ok=True)
    output = args.output or args.root / "report.json"
    if not output.parent.is_dir():
        parser.error(f"the folder of --output does not exist: {output.parent}")
    models = prepare(args.models, args.root, args.download)

    rows, slow = [], []
    print("| Model | Threads | FP32 | " + ("Baseline | New | New against baseline |" if args.baseline else "New |"))
    print("|" + "---|" * (6 if args.baseline else 4), flush=True)
    for name, model in models.items():
        size = SIZES.get(name, 224)
        samples = args.root / f"{name}.npy"
        np.save(samples, np.random.default_rng(SEED).normal(size=(4, 3, size, size)).astype(np.float32))
        paths = {"fp32": model} | {variant: args.root / f"{name}-{variant}.onnx" for variant in binaries}
        for variant, binary in binaries.items():
            calibrate(binary, model, samples, args.method, paths[variant])
        sample = np.load(samples)[:1]
        for threads in args.threads:
            times, too_slow = compare(
                paths, lambda variant: latency(paths[variant], sample, threads, args.seconds), args.rounds, args.limit)
            row = {"model": name, "threads": threads, "rounds": len(times["fp32"]),
                   "milliseconds": {v: float(np.median(t)) for v, t in times.items()},
                   "speedup_over_fp32": {v: 1 / ratio(times, v, "fp32") for v in binaries}}
            cells = [name, str(threads), f"{row['milliseconds']['fp32']:.1f} ms"]
            cells += [f"{row['milliseconds'][v]:.1f} ms ({row['speedup_over_fp32'][v]:.1f}x)" for v in binaries]
            if args.baseline:
                row["time_against_baseline"] = ratio(times, "new", "baseline")
                cells.append(f"{100 * (row['time_against_baseline'] - 1):+.0f}%" + (" **too slow**" if too_slow else ""))
            rows.append(row)
            slow += [f"{name} with {threads} threads"] * too_slow
            print("| " + " | ".join(cells) + " |", flush=True)

    report = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "versions": {name: version(path) for name, path in binaries.items()},
              "binaries_sha256": {name: sha256(path) for name, path in binaries.items()},
              "protocol": {"method": args.method, "rounds": args.rounds, "seconds_per_round": args.seconds,
                           "limit_percent": args.limit, "seed": SEED, "yolox_nano_sha256": YOLOX_SHA},
              "environment": {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
                              "physical_cores": psutil.cpu_count(logical=False), "python": platform.python_version(),
                              "onnx": onnx.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__,
                              "provider": "CPUExecutionProvider", "session_config": CPU_SESSION_CONFIG},
              "results": rows, "too_slow": slow}
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {output}")
    if slow:
        sys.exit(f"More than {args.limit:g}% slower than the baseline: {', '.join(slow)}")


if __name__ == "__main__":
    main()
