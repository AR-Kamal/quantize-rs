# Vision model calibration evaluation

Static Conv calibration measured on three pretrained ImageNet CNNs. It works well on
ResNet-18 and loses a lot of accuracy on MobileNetV2 with `minmax`. v0.10.0 could not
calibrate the converted SqueezeNet graph; this now works. The results led to new defaults: the
`percentile:99.99` method, UINT8 activations and merging BatchNormalization. Later,
[removing ReLU nodes](#removing-relu) recovered most of the MobileNetV2 loss. The results are bounded
to one CPU and runtime and are not general accuracy or speed claims.

## Method comparison

[Full record](results/vision-cpu.json): v0.10.0 code with INT8 activations, 2,000 images, 100 calibration
samples, ONNX Runtime 1.22.1 CPUExecutionProvider, one thread. "Change" is percentage
points of top-1 against FP32 on the same images, with a 95% interval.

| Model | Variant | Top-1 | Change | Size | Median latency |
|-------|---------|-------|--------|------|----------------|
| ResNet-18 | FP32 | 75.20% | | 46.82 MB | 32.3 ms |
| | Weight-only INT8 | 75.50% | +0.30 [-0.18, +0.78] | 13.35 MB | 48.1 ms |
| | Calibrated, `minmax` | 75.10% | -0.10 [-0.78, +0.58] | 13.37 MB | **18.3 ms** |
| | Calibrated, `percentile:99.99` | 75.40% | +0.20 [-0.48, +0.88] | 13.37 MB | **18.3 ms** |
| MobileNetV2 | FP32 | 76.95% | | 14.24 MB | 9.4 ms |
| | Weight-only INT8 | 77.25% | +0.30 [-0.46, +1.06] | 3.95 MB | 25.1 ms |
| | Calibrated, `minmax` | 48.45% | **-28.50 [-30.73, -26.27]** | 3.99 MB | 13.5 ms |
| | Calibrated, `percentile:99.99` | 75.60% | -1.35 [-2.83, +0.13] | 3.99 MB | 13.6 ms |
| | BatchNorm folded, `minmax` | 66.30% | -10.65 [-12.42, -8.88] | 3.76 MB | 10.8 ms |
| | BatchNorm folded, `percentile:99.99` | 75.25% | -1.70 [-2.81, -0.59] | 3.76 MB | 10.7 ms |
| SqueezeNet 1.0 | FP32 | 58.30% | | 4.95 MB | 6.8 ms |
| | Weight-only INT8 | 58.15% | -0.15 [-0.64, +0.34] | 1.29 MB | 9.3 ms |
| | Calibrated | fails | | | |
| | Dropout removed, `minmax` | 59.05% | +0.75 [-0.17, +1.67] | 1.31 MB | 11.9 ms |
| | Dropout removed, `percentile:99.99` | 57.70% | -0.60 [-1.41, +0.21] | 1.31 MB | 11.8 ms |

## Confirming the default

[Full record](results/vision-default-cpu.json): 1,425 further images that were not used
to choose the method, calibrated without a `--method` argument. Top-1 accuracy, with the
change against FP32 in percentage points:

| Model | FP32 | `percentile:99.99` (new default) | `minmax` (0.10.0 Python/Rust default) | `percentile:99.9` (0.10.0 CLI default) |
|-------|------|------|------|------|
| ResNet-18 | 75.16% | 74.95% (-0.21) | 75.09% (-0.07) | 74.04% (-1.12) |
| MobileNetV2 | 78.46% | **75.72% (-2.74)** | 48.42% (-30.04) | 67.30% (-11.16) |
| SqueezeNet, Dropout removed | 60.49% | 59.51% (-0.98) | 61.19% (+0.70) | 56.21% (-4.28) |

On SqueezeNet the new default is 1.68 points below `minmax` [-2.82, -0.55], so it is a
safer default rather than the best method for every model. Timings in this record are
noisier than in the first run; use the first run for latency.

## Unsigned activations

[Full record](results/vision-uint8-cpu.json): the default method with UINT8 and INT8
activations on images 1,300 to 3,924, which were not used to compare the two types.
Both runs above used INT8. Latency is the median of 100 runs.

| Model | FP32 | INT8 activations | UINT8 activations (default) | UINT8 minus INT8, top-1 points |
|-------|------|------|------|------|
| ResNet-18 | 75.31%, 33.1 ms | 75.12%, 18.7 ms | 75.09%, **14.3 ms** | -0.04 [-0.17, +0.09] |
| MobileNetV2 | 78.21%, 10.6 ms | 75.85%, 15.1 ms | 75.85%, 15.7 ms | 0.00 (same predictions) |
| MobileNetV2, BatchNorm folded | 78.21%, 10.3 ms | 75.73%, 12.3 ms | 76.08%, **9.2 ms** | +0.34 [-0.50, +1.18] |
| SqueezeNet, Dropout removed | 59.66%, 7.7 ms | 58.59%, 13.4 ms | 58.55%, **5.5 ms** | -0.04 [-0.21, +0.13] |

With INT8, ONNX Runtime ran 14 of 20 ResNet-18, 44 of 54 folded MobileNetV2 and 10 of 26
SqueezeNet Conv nodes on integers. With UINT8 it ran all of them. MobileNetV2 as converted
already ran all 54 on integers, so it does not get faster; it needs BatchNorm folding.
This was measured on one x64 CPU with VNNI. Other CPUs, including ARM, were not tested.

## Merging BatchNormalization

[Full record](results/vision-batchnorm-cpu.json): the models as converted, on the same 2,625
images as the previous section, with the default settings and with `--no-fold-batch-norm`.
SqueezeNet has no BatchNormalization.

| Model | FP32 | Not merged | Merged (default) | Merged minus not merged, top-1 points |
|-------|------|------|------|------|
| ResNet-18 | 75.31%, 33.7 ms | 75.09%, 14.6 ms | 75.24%, 13.9 ms | +0.15 [-0.33, +0.64] |
| MobileNetV2 | 78.21%, 9.9 ms | 75.85%, 14.1 ms | 76.00%, **8.6 ms** | +0.15 [-1.06, +1.37] |

Both runs use per-channel weights. With per-tensor weights merging is harmful: on 800 images
(500 to 1,299), MobileNetV2 fell from 71.75% to 42.88%, while ResNet-18 went from 74.12% to
75.38%. quantize-rs therefore merges only per-channel weights. That test used graphs folded
by ONNX Runtime and is not part of the record.

## Per-channel and per-tensor weights

[Full record](results/vision-weight-settings-cpu.json): all three models as converted, on the
same 2,625 images. Per-tensor weights are asymmetric and BatchNormalization is not merged; that
was the default when this was measured. Per-channel is now the default, and `--per-tensor`
selects the other.

| Model | FP32 | Per-tensor | Per-channel | Per-channel minus per-tensor, top-1 points |
|-------|------|------|------|------|
| ResNet-18 | 75.31%, 32.4 ms | 75.62%, 15.9 ms | 75.24%, **13.5 ms** | -0.38 [-1.07, +0.30] |
| MobileNetV2 | 78.21%, 9.7 ms | 75.28%, 17.2 ms | 76.00%, **8.4 ms** | +0.72 [-0.53, +1.98] |
| SqueezeNet | 59.66%, 7.0 ms | 59.31%, 5.5 ms | 58.55%, **4.8 ms** | -0.76 [-1.48, -0.05] |

Per-channel was faster on all three models, and only with it did MobileNetV2 beat FP32. It was
not more accurate overall: SqueezeNet lost slightly, and the other two differences are within
their intervals. The default was changed for the speed.

## Removing ReLU

[Full record](results/vision-relu-cpu.json): all three models as converted, on the same 2,625
images, calibrated with the default settings by 0.11.0 and by the version after 0.11.1. The newer
one [replaces ReLU nodes by quantization](../CALIBRATION.md#relu-and-relu6) and lets operators
such as Add read the quantized value of a shared activation. Calibration is the same in 0.11.0
and 0.11.1.

| Model | FP32 | 0.11.0 | Current | Current minus 0.11.0, top-1 points |
|-------|------|------|------|------|
| ResNet-18 | 75.31%, 30.0 ms | 75.24%, 12.6 ms | 75.16%, **11.0 ms** | -0.08 [-0.37, +0.22] |
| MobileNetV2 | 78.21%, 8.7 ms | 76.00%, 7.6 ms | **77.37%, 4.6 ms** | +1.37 [+0.45, +2.29] |
| SqueezeNet | 59.66%, 6.3 ms | 58.55%, 4.4 ms | 58.55%, 4.4 ms | 0.00 [-0.59, +0.59] |

ONNX Runtime now runs all 10 Add nodes of MobileNetV2 on integers instead of 1, and the
optimized graph has 1 QuantizeLinear node instead of 46.

Further tests, not part of the record:

- **The MobileNetV2 result varies with tiny changes.** Six copies of each model with every
  activation range moved randomly by up to 0.5% lost 1.5 to 2.8 points against FP32 with 0.11.0
  (mean 2.2) and 0.2 to 0.9 with the current version (mean 0.5).
- **Removing the nodes is exact.** Putting every removed ReLU back gave bit-identical outputs
  without graph optimizations, on these models and on 14 other architectures.
- **No other architecture became slower.** With one thread, 17 more models, mostly from torchvision
  and with random weights, ran at least as fast as with 0.11.0, within 2%. ResNet-50 went from 2.6
  to 3.2 times the FP32 speed.
- **With four threads,** MobileNetV2 ran 2.2 times as fast as FP32, against 0.9 times with 0.11.0.
  These timings vary by about 10% between runs.
- **`minmax` stays closer to FP32.** On MobileNetV2 (FP32 78.21%) it reached 74.65%
  instead of 67.18%. On SqueezeNet it now matches FP32 (59.66%); with 0.11.0 it was 1.18 points
  above it.

## Findings

- **`minmax` is unsafe for MobileNetV2.** `percentile:99.99` recovers most of the loss,
  but still costs 1.4 to 2.7 points. No method was best on all three models.
- **`mse` is not an independent method in practice.** It compares five fixed percentiles
  (99 to 99.99) and never the full range. In this run its models were byte-identical to
  `percentile:99.99` for every model, so they are omitted from the table.
- **A full MSE search was tried and rejected.** Searching every pair of histogram bounds
  gave 65.50% on MobileNetV2, against 75.60% for `percentile:99.99` on the same images, and no
  clear difference on the other two models. On 16 images it did lower total tensor error, but
  1.4% of MobileNetV2 channels lost over 10% of their signal, against 0.3%. Low total error
  favors channels with large values; that likely explains the loss but was not proven.
- **Folding BatchNorm into Conv before calibration** recovers part of the `minmax` loss on
  MobileNetV2 and lowers its latency. It shows no accuracy benefit with
  `percentile:99.99`. "BatchNorm folded" rows were folded by ONNX Runtime before calibration;
  quantize-rs has since gained its own merge.
- **Speed depends on the model and activation type.** With INT8 activations only ResNet-18
  beat FP32. With UINT8, SqueezeNet did too, and with merged BatchNormalization so did
  MobileNetV2.
- **Weight-only INT8 was slower than FP32 on all three models.** Its optimized graphs keep
  one DequantizeLinear per Conv and do not use the NCHWc Conv kernels the FP32 graphs use.
- **SqueezeNet calibration failed in v0.10.0.** Dropout in tract 0.21 accepts one input, while
  opset 13 passes the ratio as a second input. Calibration now treats it as a pass-through.

## Method and limits

- Models: the ONNX model zoo files used by `validate_models.py`, pinned by SHA-256,
  converted to opset 13 with batch size 1. Converted and folded graphs match the source
  outputs on 20 images.
- Data: [Imagenette 320px](https://github.com/fastai/imagenette), pinned by SHA-256.
  Calibration samples come from its train split. Accuracy uses val images 500 to 2,499 of
  a seeded shuffle; the first 500 were used to explore methods and are excluded here. The
  confirmation uses images 2,500 to 3,924. The activation comparison overlaps both, but
  only images 500 to 1,299 were used to explore it, and those are excluded.
- Predictions are scored over all 1,000 classes, but only ten classes are present. Just 68
  of the 2,000 images come from the original ImageNet validation set; the others are ImageNet
  training images, which the models may have seen. Absolute accuracy is therefore not
  comparable to published numbers. The comparison with FP32 is paired on the same images.
- Weights are symmetric per-channel and only Conv weights are quantized in both INT8 modes.
- Latency: 100 runs per variant, alternating between variants in blocks of 10.

## Reproduce

```bash
python -m pip install numpy onnx onnxruntime psutil pillow
python eval/validate_models.py            # downloads the three models if missing
cargo build --locked --release --bin quantize-rs
python eval/vision_evaluation.py --download --binary target/release/quantize-rs \
  --methods minmax+int8+unmerged percentile:99.99+int8+unmerged mse+int8+unmerged --first-image 500 --images 2000
python eval/vision_evaluation.py --binary target/release/quantize-rs \
  --methods default+int8+unmerged minmax+int8+unmerged percentile:99.9+int8+unmerged \
  --first-image 2500 --images 1425 --latency-runs 50
python eval/vision_evaluation.py --binary target/release/quantize-rs \
  --methods default+unmerged default+int8+unmerged --first-image 1300 --images 2625
python eval/vision_evaluation.py --binary target/release/quantize-rs \
  --models resnet18 mobilenetv2 --skip-folded --methods default default+unmerged \
  --first-image 1300 --images 2625
python eval/vision_evaluation.py --binary target/release/quantize-rs \
  --skip-folded --methods default default+pertensor --first-image 1300 --images 2625
python eval/vision_evaluation.py --binary target/release/quantize-rs --baseline path/to/quantize-rs-0.11.0 \
  --skip-folded --methods default default+baseline --first-image 1300 --images 2625
```

The dataset download is 342 MB and the runs took 7 to 15 minutes each on the recorded machine. This is
a manual evaluation; CI does not run it and it does not enforce an accuracy gate.
