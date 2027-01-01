# Vision model calibration evaluation

Static Conv calibration measured on three pretrained ImageNet CNNs. It works well on
ResNet-18 and loses a lot of accuracy on MobileNetV2 with `minmax`. v0.10.0 could not
calibrate the converted SqueezeNet graph; this now works. The results led to new defaults: the
`percentile:99.99` method, UINT8 activations and merging BatchNormalization. Later,
[removing ReLU nodes](#removing-relu) recovered most of the MobileNetV2 loss,
[one range for MaxPool](#one-range-for-maxpool) made networks such as SqueezeNet faster, and
calibration now [chooses the method itself](#choosing-the-method-automatically). That section also
lists 16 more models, two of which do not survive calibration unless
[some layers stay in FP32](#keeping-sensitive-layers-in-fp32). The
[speed of 18 models](#speed-of-18-models) shows which kinds of networks become faster. The results
are bounded to one CPU and runtime and are not general accuracy or speed claims.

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
images, calibrated with `percentile:99.99` by 0.11.0 and by a version with only this change: it
[replaces ReLU nodes by quantization](../CALIBRATION.md#relu-and-relu6) and lets operators
such as Add read the quantized value of a shared activation. Calibration is the same in 0.11.0
and 0.11.1.

| Model | FP32 | 0.11.0 | With this change | Change, top-1 points |
|-------|------|------|------|------|
| ResNet-18 | 75.31%, 30.0 ms | 75.24%, 12.6 ms | 75.16%, **11.0 ms** | -0.08 [-0.37, +0.22] |
| MobileNetV2 | 78.21%, 8.7 ms | 76.00%, 7.6 ms | **77.37%, 4.6 ms** | +1.37 [+0.45, +2.29] |
| SqueezeNet | 59.66%, 6.3 ms | 58.55%, 4.4 ms | 58.55%, 4.4 ms | 0.00 [-0.59, +0.59] |

ONNX Runtime now runs all 10 Add nodes of MobileNetV2 on integers instead of 1, and the
optimized graph has 1 QuantizeLinear node instead of 46.

Further tests, not part of the record:

- **The MobileNetV2 result varies with tiny changes.** Six copies of each model with every
  activation range moved randomly by up to 0.5% lost 1.5 to 2.8 points against FP32 with 0.11.0
  (mean 2.2) and 0.2 to 0.9 with this change (mean 0.5).
- **Removing the nodes is exact.** Putting every removed ReLU back gave bit-identical outputs
  without graph optimizations, on these models and on 14 other architectures.
- **SqueezeNet became up to 10% slower with four threads,** because its first MaxPool no longer ran
  on integers. [One range for MaxPool](#one-range-for-maxpool) corrects that.
- **With four threads,** MobileNetV2 ran 2.2 times as fast as FP32, against 0.9 times with 0.11.0.
  These timings vary by about 10% between runs.
- **`minmax` stays closer to FP32.** On MobileNetV2 (FP32 78.21%) it reached 74.78%
  instead of 67.16%. On SqueezeNet it now matches FP32 (59.66%); with 0.11.0 it was 1.22 points
  above it.

## One range for MaxPool

If the input and the output of a MaxPool are both quantized, they now share
[the range of the input](../CALIBRATION.md#maxpool). This changes 7 of the 19 models in the next
section. The other 12 calibrated files are identical: 11 models have no such MaxPool, and in
ResNet-50 (V2) both ranges were already equal. The comparison uses the same 2,625 images and the
automatic method:

| Model | Output error before | Output error now | Now minus before, top-1 points |
|-------|------|------|------|
| GoogLeNet | 7.6% | 7.3% | +0.11 [-0.38, +0.60] |
| ResNet-18 | 5.6% | 5.2% | -0.19 [-0.58, +0.20] |
| ResNet-18 (torchvision) | 5.0% | 4.7% | -0.23 [-0.65, +0.19] |
| ResNet-50 (V1) | 5.4% | 5.0% | +0.11 [-0.17, +0.40] |
| ShuffleNetV2 1.0x | 13.8% | 13.1% | 0.00 [-0.53, +0.53] |
| SqueezeNet 1.0 | 7.2% | 6.4% | -0.04 [-0.54, +0.47] |
| SqueezeNet 1.1 | 2.1% | 2.0% | -0.13 [-0.64, +0.38] |

The output error fell for every model, by 4 to 11% of its value, because the output of the MaxPool
is not rounded a second time. Accuracy did not change measurably: -0.05 points on average, with a
95% interval of -0.15 to +0.05.

The purpose of the change is speed. With two slightly different ranges, ONNX Runtime ran these
MaxPool nodes in floating point and converted the values before and after them. Seven of the
[18 models below](#speed-of-18-models) have such nodes. Time per image, compared with the version
just before this change:

| Model | 1 thread | 4 threads |
|-------|------|------|
| GoogLeNet | -21% | -26% |
| SqueezeNet 1.0 | -18% | -25% |
| ShuffleNetV2 1.0x | -10% | -10% |
| ResNet-18 | -7% | -14% |
| ResNet-50 | -6% | -6% |
| Inception v3 | -3% | -5% |
| AlexNet | -2% | -4% |

Neither table is part of a record.

## Choosing the method automatically

[Full record](results/vision-auto-cpu.json): all three models as converted, on the same 2,625
images. Without a method, 0.12.0 [compares three](../CALIBRATION.md#choosing-a-method) on 32 of
the 100 calibration samples and uses the one with the smallest output error. The column "Automatic"
is that result:

| Model | FP32 | 0.11.0 | `minmax` | `percentile:99.999` | `percentile:99.99` | Automatic | Automatic minus FP32, top-1 points |
|-------|------|------|------|------|------|------|------|
| ResNet-18 | 75.31%, 30.5 ms | 75.24%, 12.7 ms | 75.43% | 75.31% | 75.24% | **75.31%, 10.6 ms** (`percentile:99.999`) | 0.00 [-0.52, +0.52] |
| MobileNetV2 | 78.21%, 8.7 ms | 76.00%, 7.7 ms | 74.78% | 76.91% | 77.37% | **77.37%, 4.7 ms** (`percentile:99.99`) | -0.84 [-1.70, +0.02] |
| SqueezeNet | 59.66%, 6.3 ms | 58.55%, 4.4 ms | 59.66% | 59.09% | 58.78% | **59.09%, 3.4 ms** (`percentile:99.999`) | -0.57 [-1.07, -0.07] |

Sixteen pretrained torchvision models were measured on the same images, but are not part of the
record. V1 and V2 are two sets of trained weights for the same architecture. "Change" is
percentage points of top-1 against FP32; the automatic choice has a 95% interval. The output
error is the one that calibration reports.

| Model | FP32 | `percentile:99.99` | Automatic | Method chosen | Output error |
|-------|------|------|------|------|------|
| SqueezeNet 1.1 | 64.69% | -0.29 | +0.13 [-0.47, +0.74] | `percentile:99.999` | 2% |
| ResNet-18 | 78.59% | -0.50 | -0.15 [-0.53, +0.23] | `percentile:99.999` | 5% |
| ResNet-50 (V1) | 85.49% | -0.04 | +0.30 [-0.08, +0.69] | `percentile:99.999` | 5% |
| RegNetY-400MF (V1) | 81.56% | -0.27 | +0.00 [-0.52, +0.52] | `percentile:99.999` | 7% |
| GoogLeNet | 76.23% | +0.04 | +0.15 [-0.36, +0.67] | `percentile:99.999` | 7% |
| DenseNet-121 | 79.81% | -0.69 | -0.69 [-1.34, -0.04] | `percentile:99.99` | 11% |
| ResNet-50 (V2) | 86.67% | -0.53 | -0.23 [-0.66, +0.21] | `percentile:99.999` | 12% |
| MNASNet 1.0 | 83.01% | +0.00 | +0.00 [-0.75, +0.75] | `percentile:99.99` | 12% |
| MobileNetV2 (V1) | 79.58% | -0.91 | -0.91 [-1.55, -0.28] | `percentile:99.99` | 12% |
| MobileNetV2 (V2) | 75.81% | -0.61 | -0.61 [-1.22, -0.00] | `percentile:99.999` | 13% |
| ShuffleNetV2 1.0x | 79.31% | -1.83 | -1.10 [-1.79, -0.42] | `percentile:99.999` | 13% |
| RegNetY-400MF (V2) | 81.49% | +0.30 | +0.50 [-0.10, +1.09] | `percentile:99.999` | 15% |
| MobileNetV3-Large (V1) | 87.96% | -1.45 | -1.45 [-2.40, -0.50] | `percentile:99.99` | 20% |
| MobileNetV3-Large (V2) | 80.99% | -4.46 | -4.46 [-5.51, -3.41] | `percentile:99.99` | 46% |
| MobileNetV3-Small | 77.90% | -65.94 | -65.94 [-67.78, -64.10] | `percentile:99.99` | 79% |
| EfficientNet-B0 | 86.36% | -26.10 | -26.10 [-27.96, -24.23] | `percentile:99.99` | 82% |

- **The output error shows which models work.** Of all 19 models, 16 had an output error of up to
  20% and lost at most 1.5 points. The others lost 4.5 points (46%), 66 points (79%) and 26 points
  (82%). Counting every method and the variants below, 50 of the 51 cases under 30% lost less than
  2 points, and all 10 cases above it lost more than 3. The exception lost 4.4 points at 25%.
- **No method was always best**, but one of the three was for every model that works. Clipping
  more (`percentile:99.95` or `percentile:99.9`, tested on images 500 to 1,299) only reduced the
  damage on EfficientNet-B0 and MobileNetV3-Small, which stayed unusable.
- **The choice holds for new images.** For all 19 models, the method chosen from 32 calibration
  samples also had the smallest output error of the three on the 2,625 images. Always using one
  method had 32% (`minmax`), 7% (`percentile:99.999`) or 21% (`percentile:99.99`) more on average.
- **The average gain in accuracy is small.** Over all 19 models it was 0.16 points
  better than the fixed `percentile:99.99` of 0.11 (95% interval 0.07 to 0.25), never worse and at
  most 0.7 points better. On the 17 models that work, always using `percentile:99.999` would have
  been just as good. On the other two it lost 7 and 10 points more.
- **tract predicts ONNX Runtime well.** Calibration measures the output error with tract. On
  the 19 models, its errors were typically within 2% of those measured with ONNX Runtime, and at
  most 10% away. Both choose the same method for 17 models; for SqueezeNet 1.1 and MobileNetV2
  (V2), two methods are almost tied.
- **The method does not affect speed.** The latencies of the three methods differ by at most 0.2 ms
  per model. Before [MaxPool got one range](#one-range-for-maxpool), `minmax` was faster on
  SqueezeNet and ResNet-18.
- **Ties matter for MobileNetV2.** Its scores are quantized, and in about 3% of the images several
  classes share the top score. The record then counts an arbitrary one. Counting them in equal
  parts changes the three methods by at most 0.2 points (automatic: -0.85 instead of -0.84).

## Keeping sensitive layers in FP32

The four models with the highest output errors, in three variants on the same 2,625 images. Each
cell shows the change in top-1 points and the speed with one thread, both against FP32:

| Model | Everything calibrated | Sensitive layers in FP32 | Weights only, per channel |
|-------|------|------|------|
| EfficientNet-B0 | -26.10, 1.03x | **-1.30, 1.20x** | -0.04, 0.55x |
| MobileNetV3-Small | -65.94, 0.89x | **-1.71, 1.15x** | +0.53, 0.39x |
| MobileNetV3-Large (V2) | -4.46, 1.21x | **-0.38, 1.29x** | -0.72, 0.47x |
| MobileNetV3-Large (V1) | -1.45, 1.21x | **+0.38, 1.27x** | +0.61, 0.46x |

The sensitive layers are the first Conv, every depthwise Conv and the Conv layers of the
squeeze-and-excitation blocks: 49 of 81 Conv layers in EfficientNet-B0, 30 of 52 in
MobileNetV3-Small and 32 of 62 in MobileNetV3-Large. This group was chosen by its output error on
the calibration samples of MobileNetV3-Small, not by accuracy. The guide shows
[how to exclude it](../CALIBRATION.md#if-the-output-error-is-high). These numbers are not part of
the record.

## Speed of 18 models

`eval/speed_check.py` compares 0.12.0 with 0.11.0, using ONNX Runtime 1.22.1
([full record](results/speed-x64-cpu.json)) and 1.32.0
([full record](results/speed-x64-cpu-ort-1.32.json)). YOLOX-nano is a published object detector.
The others come from torchvision and have random weights, which do not affect speed. All were
calibrated with `percentile:99.99`. "2.0x" means twice as fast as FP32; below 1.0x, calibration made
the model slower. Two values stand for one and four threads. Only the last column is from 1.32.0.
The records call 0.12.0 "0.11.1", because they were made before the version number changed.

| Model | FP32, 1 thread | 0.11.0 | **0.12.0** | Time against 0.11.0 | **0.12.0** with ONNX Runtime 1.32 |
|-------|------|------|------|------|------|
| ResNet-50 | 70.3 ms | 2.4x, 1.9x | **3.2x, 2.8x** | -21%, -33% | **3.0x, 2.9x** |
| ResNet-18 | 29.2 ms | 2.5x, 1.9x | **3.0x, 2.3x** | -18%, -20% | **2.9x, 2.8x** |
| Inception v3 | 93.9 ms | 2.5x, 2.2x | **2.8x, 2.7x** | -10%, -17% | **2.9x, 2.9x** |
| GoogLeNet | 25.0 ms | 2.1x, 1.7x | **2.7x, 2.7x** | -22%, -35% | **2.8x, 3.5x** |
| DenseNet-121 | 59.9 ms | 2.1x, 1.6x | **2.3x, 1.9x** | -8%, -9% | **2.0x, 1.1x** |
| SqueezeNet 1.0 | 14.2 ms | 1.8x, 1.7x | **2.2x, 2.1x** | -22%, -15% | **2.3x, 2.3x** |
| MobileNetV2 with ReLU6 | 7.5 ms | 1.2x, 1.1x | **1.9x, 2.2x** | -36%, -46% | **1.9x, 1.6x** |
| MobileNetV2 with ReLU | 6.2 ms | 1.1x, 0.7x | **1.7x, 1.5x** | -37%, -51% | **1.7x, 1.6x** |
| AlexNet | 19.3 ms | 1.5x, 1.3x | **1.5x, 1.3x** | 0%, -5% | **1.6x, 1.3x** |
| ShuffleNetV2 1.0x | 4.8 ms | 1.3x, 1.1x | **1.4x, 1.4x** | -12%, -16% | **1.4x, 1.3x** |
| MNASNet 1.0 | 6.6 ms | 1.0x, 0.9x | **1.4x, 1.7x** | -24%, -47% | **1.5x, 1.3x** |
| MobileNetV3-Large | 7.7 ms | 1.1x, 1.1x | **1.2x, 1.4x** | -14%, -23% | **1.0x, 1.0x** |
| EfficientNet-B0 | 15.7 ms | 1.1x, 0.9x | **1.1x, 0.9x** | +1%, 0% | **0.8x, 0.8x** |
| YOLOX-nano | 21.6 ms | 1.1x, 0.9x | **1.1x, 0.9x** | +1%, +4% | **0.8x, 0.7x** |
| LR-ASPP, MobileNetV3 | 13.3 ms | 1.0x, 1.2x | **1.1x, 1.3x** | -10%, -16% | **0.9x, 1.0x** |
| ConvNeXt-Tiny | 99.8 ms | 1.0x, 1.1x | **1.0x, 1.0x** | -1%, +3% | **1.0x, 0.9x** |
| DeepLabV3, MobileNetV3 | 19.1 ms | 1.0x, 0.9x | **1.0x, 1.0x** | -8%, -10% | **0.9x, 0.8x** |
| RegNetY-400MF | 12.4 ms | 0.9x, 0.9x | **1.0x, 1.1x** | -11%, -20% | **1.0x, 1.0x** |

- **The gain depends on the operators.** Networks of Conv and ReLU ran 1.1 to 3.5 times as fast as
  FP32. The other seven reached only 0.7 to 1.4 times, because SiLU, HardSwish, GELU,
  squeeze-and-excitation blocks and the matrix multiplications of ConvNeXt stay in floating point.
- **Newer FP32 kernels can beat calibration.** With one thread, calibrated models took at most 4%
  longer in 1.32.0 than in 1.22.1, but FP32 networks with SiLU or HardSwish took 11 to 34% less
  time. EfficientNet-B0, YOLOX-nano and DeepLabV3 are therefore slower after calibration than
  before it.
- **No model became slower than with 0.11.0**, in either version of ONNX Runtime. The largest
  differences, +4% and +2%, are noise: with four threads, EfficientNet-B0 took as long as with
  0.11.0 here, but 4% longer and 5% less time in two earlier runs. YOLOX-nano once took 9% longer.
  The script measures a model again if it looks more than 5% slower, and fails if one stays more
  than 10% slower.

### On an ARM and an x64 server

The workflow `.github/workflows/speed.yml` made the same comparison on two of GitHub's servers, with
ONNX Runtime 1.32.0 and against 0.11.1, which calibrates like 0.11.0. One has an ARM CPU with four
cores ([full record](results/speed-arm-github.json)), the other an x64 CPU with VNNI and two cores
([full record](results/speed-x64-github.json)). Only speed was measured there, not accuracy.

| Model | ARM: FP32, 1 thread | **ARM: 0.12.0** | Time against 0.11.1 | x64: FP32, 1 thread | **x64: 0.12.0** | Time against 0.11.1 |
|-------|------|------|------|------|------|------|
| ResNet-50 | 183.5 ms | **3.9x, 3.8x** | -12%, -23% | 54.9 ms | **3.2x, 3.2x** | -29%, -37% |
| ResNet-18 | 84.3 ms | **3.6x, 3.5x** | -8%, -16% | 24.3 ms | **3.3x, 3.1x** | -23%, -28% |
| Inception v3 | 258.2 ms | **3.6x, 3.3x** | -6%, -13% | 75.7 ms | **2.8x, 2.5x** | -15%, -20% |
| GoogLeNet | 68.3 ms | **3.8x, 3.6x** | -17%, -26% | 20.1 ms | **3.0x, 2.4x** | -36%, -37% |
| DenseNet-121 | 140.3 ms | **3.3x, 2.5x** | -8%, -10% | 43.4 ms | **1.9x, 1.3x** | -9%, -10% |
| SqueezeNet 1.0 | 37.6 ms | **3.7x, 2.9x** | -22%, -26% | 11.4 ms | **2.4x, 1.7x** | -35%, -26% |
| MobileNetV2 with ReLU6 | 17.9 ms | **2.4x, 2.5x** | -39%, -53% | 6.2 ms | **1.8x, 1.5x** | -44%, -53% |
| MobileNetV2 with ReLU | 17.7 ms | **2.3x, 2.5x** | -38%, -54% | 5.0 ms | **1.5x, 1.3x** | -44%, -53% |
| AlexNet | 39.6 ms | **2.2x, 2.3x** | -1%, -4% | 23.1 ms | **1.4x, 1.4x** | -2%, -3% |
| ShuffleNetV2 1.0x | 7.8 ms | **2.1x, 1.5x** | -17%, -24% | 4.0 ms | **1.4x, 1.1x** | -13%, -16% |
| MNASNet 1.0 | 22.4 ms | **3.0x, 2.8x** | -34%, -48% | 5.2 ms | **1.2x, 1.1x** | -32%, -44% |
| MobileNetV3-Large | 16.4 ms | **2.0x, 1.6x** | -19%, -23% | 5.0 ms | **0.9x, 0.7x** | -18%, -21% |
| EfficientNet-B0 | 35.7 ms | **1.5x, 1.0x** | 0%, 0% | 10.6 ms | **0.7x, 0.6x** | +1%, -2% |
| YOLOX-nano | 37.1 ms | **1.2x, 0.8x** | 0%, 0% | 12.0 ms | **0.7x, 0.5x** | 0%, 0% |
| LR-ASPP, MobileNetV3 | 27.5 ms | **2.1x, 1.8x** | -14%, -18% | 8.9 ms | **0.9x, 0.8x** | -10%, -17% |
| ConvNeXt-Tiny | 254.0 ms | **1.1x, 1.1x** | 0%, 0% | 75.8 ms | **1.0x, 1.0x** | 0%, 0% |
| DeepLabV3, MobileNetV3 | 97.3 ms | **3.1x, 2.9x** | -6%, -11% | 15.7 ms | **1.1x, 0.9x** | -9%, -13% |
| RegNetY-400MF | 23.0 ms | **2.6x, 1.7x** | -20%, -27% | 12.3 ms | **1.7x, 1.2x** | -20%, -24% |

- **Calibration gains more on ARM.** Networks of Conv and ReLU ran 1.5 to 3.9 times as fast as FP32.
  The other seven reached 1.0 to 3.1 times, except YOLOX-nano with four threads (0.8x).
- **On x64, some networks with SiLU or HardSwish get much slower.** EfficientNet-B0, YOLOX-nano,
  MobileNetV3-Large and LR-ASPP reached only 0.5 to 0.9 times the speed of FP32 on this server.
- **No model became slower than with 0.11.1.** The largest difference was +1%.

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
  confirmation uses images 2,500 to 3,924. The later sections use images 1,300 to 3,924, which
  overlap both, but only images 500 to 1,299 were used to explore those changes, and to decide
  which methods are compared and on how many samples.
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
  --methods percentile:99.99+int8+unmerged minmax+int8+unmerged percentile:99.9+int8+unmerged \
  --first-image 2500 --images 1425 --latency-runs 50
python eval/vision_evaluation.py --binary target/release/quantize-rs \
  --methods percentile:99.99+unmerged percentile:99.99+int8+unmerged --first-image 1300 --images 2625
python eval/vision_evaluation.py --binary target/release/quantize-rs \
  --models resnet18 mobilenetv2 --skip-folded --methods percentile:99.99 percentile:99.99+unmerged \
  --first-image 1300 --images 2625
python eval/vision_evaluation.py --binary target/release/quantize-rs \
  --skip-folded --methods percentile:99.99 percentile:99.99+pertensor --first-image 1300 --images 2625
python eval/vision_evaluation.py --binary target/release/quantize-rs --baseline path/to/quantize-rs-0.11.0 \
  --skip-folded --methods percentile:99.99 default+baseline --first-image 1300 --images 2625
python eval/vision_evaluation.py --binary target/release/quantize-rs --baseline path/to/quantize-rs-0.11.0 \
  --skip-folded --methods default+baseline default minmax percentile:99.999 percentile:99.99 \
  --first-image 1300 --images 2625

# Speed of 18 models
python -m pip install torch==2.8.0 torchvision==0.23.0
cargo install quantize-rs --version 0.11.0 --locked --root target/baseline
python eval/speed_check.py --download --binary target/release/quantize-rs \
  --baseline target/baseline/bin/quantize-rs
```

`default` in the records means `percentile:99.99`, except in the last one, where the method was
chosen automatically.

The dataset download is 342 MB and the runs took 7 to 15 minutes each on the recorded machine. This is
a manual evaluation; CI does not run it and it does not enforce an accuracy gate.
