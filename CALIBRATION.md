# Static INT8 Conv calibration

In v0.10.0, static calibration replaces v0.9's calibrated-weight behavior with
actual activation QDQ. This is a behavioral migration in a pre-1.0 minor release;
see the [changelog](CHANGELOG.md) for version history.

## What changed

Previously the estimator collected node-name statistics while the quantizer looked
them up using initializer names. Missing matches silently used weight ranges;
matches could incorrectly apply activation ranges to weights. Per-channel mode
ignored activation ranges. The old integration tests injected matching statistics
manually and did not establish end-to-end calibration correctness.

Now `quantize_static` collects selected input/output tensors through real tract
inference and inserts QuantizeLinear/DequantizeLinear pairs on Conv activation
boundaries. Statistics are keyed by original ONNX tensor names, resolved before
tract optimization and associated with ordered output slots. Weight ranges always
come from weight values. There is no string-name matching between weights and
activation statistics.

## Supported contract

The [operator-aware MatMul/Gemm axes](OPERATOR_QUANTIZATION.md) apply to weight-only
quantization. The existing static activation entry points retain the Conv-only
contract below. A separate experimental [matrix activation path](MATRIX_CALIBRATION.md)
now supports fixed FP32 `[1,K]` inputs through Rust and CLI.

- One FP32 model input in NCHW layout with batch size 1 or an open batch size. Channels, height
  and width may be open too. See [input sizes](#input-sizes).
- ONNX default-domain opset >= 7. Models below 13 are [converted](#older-opsets) to 13.
- BatchNormalization after a selected Conv is [merged](#batchnormalization) with
  per-channel weights.
- A ReLU or ReLU6 whose output is quantized next is [replaced](#relu-and-relu6) by that
  quantization.
- A MaxPool output that is quantized gets [the range of the MaxPool input](#maxpool).
- FP32 Conv weights inside the ONNX file, not in
  [a separate one](README.md#runtime-compatibility-and-limitations). Weight quantization may be
  per-tensor or axis-0 per-channel, symmetric or asymmetric. Per-channel weights are always
  symmetric. Other operator weights stay FP32.
- Scalar asymmetric UINT8 activation quantization, or INT8 on request. Zero is included in
  each range. `symmetric` controls weights only, and weights are always INT8.
  See [activation type](#activation-type).
- MinMax, Percentile, Entropy and MSE activation range estimation. By default, several
  methods are compared. See [choosing a method](#choosing-a-method).
- Nonempty, finite representative FP32 samples matching the model input without
  its batch dimension: dataset shape `[samples, C, H, W]`.

INT4, mixed-bit overrides, multiple or non-image inputs, a fixed batch size other than 1,
custom domains, subgraphs, existing QDQ graphs, weights in a separate file and sections the schema
cannot preserve are rejected. tract operator support also limits otherwise eligible
graphs: for example, it has no `Resize` with cubic interpolation or with `axes`. It ignores
`antialias` and `keep_aspect_ratio_policy`, so ranges behind such a `Resize` are approximate.

`excluded_layers` and `min_elements` select Conv weight initializers. Excluded Conv
nodes receive no new local QDQ; they can still consume a quantized activation from
a selected upstream Conv. A selected Conv output is quantized for all consumers.
Its data input is quantized once. Another operator that reads the same tensor gets
the quantized value only if ONNX Runtime can then run more of the model on integers, as
with an Add between quantized values. Everything else reads the FP32 value: model
outputs, excluded Conv nodes, AveragePool and, for example, the last subtraction in a
denoising model. Conv weights shared with a non-Conv use are rejected. `layer_bits` is
exposed consistently but accepts only 8 in this path.

Graph input/output names are preserved. Some models also list stored values as model inputs, so
that callers can replace them. Those that a quantized range depends on, such as weights and
biases, become constants. Others, such as a score threshold after the last Conv, can still be
replaced. QDQ nodes appear before their consumers;
generated activation names avoid graph and weight-QDQ names. Dropout is treated as a
pass-through during calibration, unless it may run in training mode or its mask is used, and
stays in the saved model. Transform validation
runs before the existing atomic save. Failures do not replace an existing output.

## Usage

```bash
quantize-rs calibrate model.onnx --data samples.npy -o calibrated.onnx \
    --exclude sensitive.weight
```

```python
import quantize_rs

quantize_rs.quantize_with_calibration(
    "model.onnx", "calibrated.onnx", calibration_data="samples.npy",
    excluded_layers=["sensitive.weight"], min_elements=16,
    layer_bits={"conv.weight": 8},
)
```

```rust
use quantize_rs::{quantize_static, CalibrationDataset, QuantConfig};

fn main() -> Result<(), quantize_rs::QuantizeError> {
    let samples = CalibrationDataset::from_numpy("samples.npy")?;
    let config = QuantConfig::int8().with_per_channel(true).with_symmetric(true);
    quantize_static("model.onnx", "calibrated.onnx", &samples, config)?;
    Ok(())
}
```

## Weight scales

The CLI and Python use one symmetric scale per Conv output channel. With one thread, this was
faster than one scale per tensor on ResNet-18, MobileNetV2 and SqueezeNet, and only then did
MobileNetV2 beat FP32. It is mainly a speed choice: accuracy was not better overall, and
SqueezeNet lost 0.76 points. See the
[measurements](eval/VISION_EVALUATION.md#per-channel-and-per-tensor-weights).

`--per-tensor`, or `per_channel=False` in Python, uses one scale per weight tensor, asymmetric
unless `symmetric` is set. BatchNormalization is then not merged. In Rust, `QuantConfig` is
shared with weight-only quantization and stays per-tensor unless you call
`with_per_channel(true)`, as in the example above.

**Changed in 0.11.0:** the CLI and Python defaults were asymmetric per-tensor weights.

## Choosing a method

The method decides how much of the observed range each activation keeps. No method was best on
every model in the [vision evaluation](eval/VISION_EVALUATION.md#choosing-the-method-automatically),
so by default (`auto`) calibration compares `minmax`, `percentile:99.999` and `percentile:99.99`.
It builds the quantized model for each of them, runs it on up to 32 of your samples and keeps the
one whose outputs are closest to the FP32 model. Labels are not needed. The CLI prints the result:

```text
Output error against FP32 on these samples:
  minmax: 33.41%
  percentile:99.999: 23.26%
  percentile:99.99: 17.34%
Using percentile:99.99
```

The output error is the size of the difference between the quantized and the FP32 outputs,
relative to the FP32 outputs (L2 norms), averaged over the samples. A sample counts at most 100%,
so that one with an almost empty output, such as a mask without an object, cannot outweigh the
others. Use the output error to compare methods for one model. It is not a loss of accuracy: the
MobileNetV2 above lost less than one point of top-1 accuracy. Always measure accuracy on held-out
data. That matters most for object detectors: box coordinates in pixels are so much larger than
scores that the output error hardly shows an error in the scores.

### If the output error is high

Above 30% you get a warning, because the model has probably lost much accuracy. Some
architectures do not survive this kind of quantization: EfficientNet-B0 and MobileNetV3-Small
were unusable with every method, and one of two MobileNetV3-Large models lost 4.5 points. See the
[list of tested models](eval/VISION_EVALUATION.md#choosing-the-method-automatically). You can:

- **Keep sensitive layers in FP32.** With the first Conv, the depthwise and the
  squeeze-and-excitation layers in FP32, these models lost at most 1.7 points and were even
  [faster](eval/VISION_EVALUATION.md#keeping-sensitive-layers-in-fp32) than fully calibrated ones.
  Leaving out only one of these groups was not enough for MobileNetV3-Small.
- **Quantize only the weights** with `quantize --per-channel`. These models lost at most 0.7
  points that way. The file gets smaller, but the model ran slower than FP32.

`--exclude` (Python: `excluded_layers`) takes the initializer names of the weights to leave out.
This finds the sensitive layers and calibrates the rest:

```python
import onnx, quantize_rs

graph = onnx.shape_inference.infer_shapes(onnx.load("model.onnx")).graph
size = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim][2:]
        for v in [*graph.input, *graph.value_info, *graph.output]}
convs = [n for n in graph.node if n.op_type == "Conv"]
depthwise = lambda n: any(a.name == "group" and a.i > 1 for a in n.attribute)
# Squeeze-and-excitation layers read a 1x1 image.
sensitive = [n.input[1] for n in convs
             if n is convs[0] or depthwise(n) or size[n.input[0]] == [1, 1]]

report = quantize_rs.quantize_with_calibration(
    "model.onnx", "calibrated.onnx", calibration_data="samples.npy", excluded_layers=sensitive)
print(report.method, report.output_errors)
```

### Setting the method

You can also set the method. Nothing is compared then, so calibration is faster:

- `minmax` keeps the full observed range. One extreme value then costs resolution for all
  others.
- `percentile:99.99` ignores the most extreme 0.01% of values on each side. Any other number
  works too. `percentile` without a number means 99.9, which clips more.
- `mse` and `entropy` choose between five fixed percentiles from 99 to 99.99. They are not
  a full search and never return the full range.

If two methods are almost equally good, another CPU or version may choose the other one. Set the
method to get the same model everywhere. A method that makes the model fail on your samples is left
out, with a warning. If the outputs cannot be compared at all, for example because the model
returns only integers, calibration prints a warning and uses `percentile:99.99`.

In Python, `quantize_with_calibration` returns the errors. In Rust, leave
`QuantConfig::calibration_method` at `None` and call `quantize_static_with_report`:

```rust
use quantize_rs::{quantize_static_with_report, StaticQuantizationOptions};

let options = StaticQuantizationOptions::default();
let report = quantize_static_with_report("model.onnx", "calibrated.onnx", &samples, config, options)?;
println!("{}: {:?}", report.method, report.output_errors);
```

**Changed after 0.11.1:** 0.11 used `percentile:99.99` for every model. Set it to keep those
results. In 0.10.0 the default was `minmax` in Python and Rust and `percentile` (99.9) in the
CLI. `calibrate-matrix` and `quantize_static_matrix` still default to `minmax` and cannot choose.

## Activation type

Activations are UINT8 by default. The ranges, scales and represented values are the same as
with INT8; only the stored integers are shifted by 128. ONNX Runtime on x64 left many Conv
nodes in FP32 with INT8 activations, and ran all of them on integers with UINT8. See the
[measurements](eval/VISION_EVALUATION.md#unsigned-activations).

**Changed in 0.11.0:** 0.10.0 always wrote INT8 activations. To keep them, use
`--activation-type int8`, `activation_type="int8"` in Python, or in Rust:

```rust
use quantize_rs::calibration::methods::ActivationType;
use quantize_rs::{quantize_static_with_options, StaticQuantizationOptions};

let options = StaticQuantizationOptions::default().with_activation_type(ActivationType::Int8);
quantize_static_with_options("model.onnx", "calibrated.onnx", &samples, config, options)?;
```

Only x64 has been measured. Compare both types if you deploy elsewhere or your runtime
requires signed activations. Matrix calibration still writes INT8.

## BatchNormalization

With per-channel weights, a BatchNormalization node that directly follows a selected Conv is
merged into that Conv before quantization. Its scale and offset become part of the Conv
weight and bias, so the model computes the same function with fewer operators. Activation
ranges are then measured after normalization.

A pair is left as it is when merging would not be exact: the Conv output has another
consumer or is a model output, the Conv weight is shared, the node is in training mode, or
its parameters are not FP32 initializers. Excluded Conv nodes are not merged.

Merging is skipped with per-tensor weights. It scales each weight channel separately, and
one shared scale then fits poorly: in a test on 800 images, MobileNetV2 with per-tensor
weights fell from 71.75% to 42.88% top-1 when merged.

**Changed in 0.11.0:** 0.10.0 never merged. Use `--no-fold-batch-norm`,
`fold_batch_norm=False` in Python, or
`StaticQuantizationOptions::default().with_fold_batch_norm(false)` in Rust to keep the nodes.

### Channels with near-zero weights

Pruned or dead channels can have weights near zero and a normal bias, often as a result of
merging. Runtimes store the bias of an integer Conv as INT32 in steps of
`input scale * weight scale`, which would overflow for such a channel. Calibration raises the
weight scale of these channels until the bias fits, whether or not anything was merged. Their
weights lose precision only where they are negligible compared to the bias.

## ReLU and ReLU6

A ReLU is removed if its output is quantized next, which is the case directly after a selected
Conv, or if a selected Conv reads the output. The quantized range starts at zero, so
quantization cuts off negative values by itself and the result is exactly the same. A Clip from
zero to a constant limit, such as ReLU6, is removed for the same reason: the measured range
never exceeds the limit.

ONNX Runtime can then run more of the model on integers. Before, a Conv output was quantized,
converted back for the ReLU and quantized again, and an Add after it stayed in FP32. See the
[measurements](eval/VISION_EVALUATION.md#removing-relu).

A ReLU stays in the model in these cases:

- Another operator or a model output uses the value before the ReLU.
- An AveragePool reads the output, also behind a MaxPool or Dropout. It was much slower on
  integers, so it stays in FP32.
- The ReLU does not follow a selected Conv, and something reads its FP32 output, such as an
  excluded Conv, a model output or an operator that cannot run on integers.

The quantization now does the work of the ReLU. Do not deploy the model with a tool that strips
the QDQ pairs and runs the rest in floating point.

Every other Clip, such as one from -1 to 1 or one that limits the model input, is removed as well if
nothing else reads its output and quantization cuts off the same values. The same applies to
several ReLUs in a row. ONNX Runtime 1.22 often cannot open a model that keeps such nodes.

**Changed after 0.11.1:** earlier versions kept every ReLU and Clip, and only selected Conv nodes
read the quantized value of a shared input.

## MaxPool

A MaxPool only passes on some of its input values. If its input and its output are both
quantized, they share the range of the input. It represents the output exactly, and ONNX Runtime
can run the MaxPool on integers. With two slightly different ranges, it converts the values to
floating point and back. See the [measurements](eval/VISION_EVALUATION.md#one-range-for-maxpool).

If a ReLU after the MaxPool was removed, the output keeps its own range, because that range
replaces the ReLU.

## AveragePool

With `ceil_mode=1`, the last window of an AveragePool can end outside the image. A calibrated
model averages only the pixels inside, like PyTorch. The FP32 model does the same in ONNX Runtime
1.32. Version 1.24 also counts the pixels outside if the model has opset 18 or older and
`count_include_pad=1`, so the two models can differ there at the border of the image.

If such an AveragePool also has padding, ONNX Runtime can compute it wrongly on integers.
Calibration then prints a warning.

**Changed after 0.11.1:** earlier versions measured a separate range for the MaxPool output.

## Input sizes

A model may leave its batch size, channels, height or width open, as PyTorch exports with
`dynamic_axes` or `dynamic_shapes` do. Calibration runs the model with the shape of the samples
and a batch size of 1. The saved model keeps every open size, so it still accepts other batch and
image sizes.

All samples in the file have the same shape. Use the image size that the model will see most:
activation ranges are measured at that size and are not checked at others. Sizes that the model
does fix must match the samples.

A fixed batch size other than 1 is rejected. Export the model again with batch size 1 or an open
batch size.

**Changed after 0.11.1:** earlier versions required fixed sizes.

## Older opsets

Models at opset 7 to 12 are converted to opset 13 in memory, before anything is measured, and
saved at opset 13. The input file does not change. The conversion is the one that weight-only
quantization uses; [its limits](OPERATOR_QUANTIZATION.md#older-opsets) apply here too, and a model
that cannot be converted returns an error.

**Changed after 0.11.1:** earlier versions required opset 13.

## Migration from v0.9

- `Quantizer::with_calibration` is deprecated. Every quantization entry point on
  an object created through it returns `UnsupportedConfig`, including empty or
  nonmatching statistics. Use `Quantizer::new` for weights or `quantize_static`
  for activation QDQ. The old constructor signature remains to provide guidance.
- `ActivationEstimator` statistics use ONNX tensor names instead of optimized node
  names. It remains available for standalone statistics collection.
- CLI `calibrate` no longer generates random data from an unrecognized filename.
- Python `quantize_with_calibration` requires `calibration_data`. Its legacy
  `num_samples` argument remains accepted but is unused with supplied data.
  `sample_shape`, when supplied, must match the dataset. Missing data raises an
  error rather than silently generating noise.
- Python adds `excluded_layers`, `min_elements`, and `layer_bits` at the end of
  the existing argument list, preserving prior positional argument locations.
- Use the ordinary `quantize` path for INT4/native INT4 or mixed precision.
- Dataset constructors/loaders reject empty or zero-sized sample dimensions and
  overflowing element/byte capacities. Random sample generation rejects nonfinite
  bounds or widths. Activation moments now accumulate in f64 with unchanged f32
  getters; histogram-based range estimation is still approximate.

## Validation and practical limits

`tests/static_calibration.rs` runs actual tract inference on generated models.
It checks that substantially different datasets change activation parameters
while weight parameters remain identical, plus filters, shared inputs, naming
collisions, graph connectivity and rejection behavior.

`eval/calibration_smoke_test.py` checks a two-Conv graph in ONNX Runtime with and
without graph optimizations. It uses held-out synthetic inputs from the calibration
distribution and bounds relative output RMSE to 5% for all four range methods.
It also checks that the reported output errors match ONNX Runtime, that the default equals the
best compared method with per-channel weights, and that every weight setting runs.
It also checks CLI validation/benchmark reports and, with `--python`, the actual
installed Python extension's selection controls and errors.

```bash
python eval/calibration_smoke_test.py --binary target/debug/quantize-rs
python eval/calibration_smoke_test.py --binary target/debug/quantize-rs --python
```

These tests demonstrate graph and numerical correctness on small synthetic models.
The additional [labeled CNN evaluation](eval/CNN_EVALUATION.md) reports MNIST
accuracy, latency and process memory on a real pretrained CNN. Neither suite
establishes ImageNet accuracy or universal performance. A production
claim requires representative labeled data, held-out task metrics, and profiling
of the target runtime. Inserting activation QDQ does not guarantee integer kernel
fusion or faster inference.

The implementation follows [ONNX QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html)
and [ONNX Runtime static quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#static-quantization).

## CPU runtime precision

Whether ONNX Runtime needs an extra option for a calibrated model depends on the CPU:

- **x64 CPUs with VNNI, and ARM:** run the model with the default settings. Intel Core CPUs have
  VNNI since the 11th generation, Intel Xeon since Cascade Lake and AMD CPUs since Zen 4.
- **x64 CPUs without VNNI:** set `session.x64quantprecision`. Otherwise, large sums overflow in
  ONNX Runtime's fast kernels, and the outputs are wrong. On an emulated CPU of this kind, the
  output error of a SqueezeNet rose from 2% to 15% without the option.

```python
import onnxruntime as ort

options = ort.SessionOptions()
options.add_session_config_entry("session.x64quantprecision", "1")  # only without VNNI
session = ort.InferenceSession("calibrated.onnx", options, providers=["CPUExecutionProvider"])
```

If you are not sure, run some of your samples with and without the option. If the outputs are
equal, leave it out. The option selects slower kernels that cannot overflow. Since version 1.25,
ONNX Runtime also uses them on CPUs with VNNI. There, they return the same outputs but take twice
as long: a calibrated ResNet-18 needed 22 ms per image instead of 10 ms.

**Changed after 0.11.1:** this guide recommended the option for every CPU.

See ORT's [quantization guidance](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
and [session configuration definition](https://github.com/microsoft/onnxruntime/blob/v1.32.0/include/onnxruntime/core/session/onnxruntime_session_options_config_keys.h).

The evaluation scripts share these settings in `eval/ort_utils.py`, which sets the option only if a
small calculation overflows on the CPU. Matrix and CNN JSON reports record the session configuration.
The matrix shared/fan-out cases retain default runtime settings because precision
conversion can fail on shared initializers in ORT 1.30 on AVX2. See the
[matrix runtime limits](MATRIX_CALIBRATION.md).
A numerical regression checks a saturation-prone Conv against independent NumPy
QDQ arithmetic and verifies that optimized execution still contains `QLinearConv`.

During v0.10.0 verification, ORT 1.30.0 under Haswell CPU emulation reproduced
the release failure: 34.4983% relative RMSE for the first minmax sample, versus
1.2232% without optimization. Enabling this option restored 1.2232% with integer
Conv fusion intact. Accuracy and optimization-parity tolerances were not relaxed.

## Diagnosing runtime failures

To retain the generated Conv fixtures and runtime graphs locally:

```bash
python eval/calibration_smoke_test.py --binary target/debug/quantize-rs --python --artifacts target/calibration-smoke
```

Failures report the runtime versions, calibration method, sample index, and
relative RMSE for both unoptimized and optimized execution. The artifact directory
contains the source and exported models, calibration and held-out samples,
runtime-optimized graphs, and failing numerical outputs when the quality gate
fails. CI uploads these diagnostics even when the check fails. Release verification
shows each runtime suite as a separate step; diagnostic files are excluded from
package publication. The 5% relative RMSE and optimization-parity limits remain
unchanged.
