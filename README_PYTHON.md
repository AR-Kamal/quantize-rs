# quantize-rs Python API

Quantize ONNX models from Python with the Rust quantize-rs engine. Supports INT8
and INT4 weight quantization for Conv/MatMul/Gemm, plus static INT8 activation
calibration for supported Conv models.

## Installation

Requires **Python 3.9+**:

```bash
python -m pip install quantization-rs
```

Install `quantization-rs`, then import `quantize_rs`. Prebuilt wheels use Python's
stable ABI (`abi3-py39`). ONNX Runtime and NumPy are separate dependencies for
inference and dataset preparation:

```bash
python -m pip install numpy onnxruntime
```

For source builds, use Rust 1.88+ and an active virtual environment. Follow the
[checkout and build instructions](https://github.com/AR-Kamal/quantize-rs/blob/master/README.md#build-this-checkout), including
`maturin develop --locked --release --features python`.

This reference describes the **0.12 API**. Calibration writes different models than in 0.11;
see [migration details](https://github.com/AR-Kamal/quantize-rs/blob/master/CALIBRATION.md) and the [changelog](https://github.com/AR-Kamal/quantize-rs/blob/master/CHANGELOG.md).
The experimental [matrix activation path](https://github.com/AR-Kamal/quantize-rs/blob/master/MATRIX_CALIBRATION.md) is a Rust/CLI API;
Python activation calibration remains Conv-only.

## Weight-only quantization

```python
import quantize_rs
quantize_rs.quantize("model.onnx", "weights_int8.onnx", per_channel=True, symmetric=True)
quantize_rs.quantize("model.onnx", "weights_int4.onnx", bits=4, native_int4=True)
```

**Signature:**

```python
quantize(input_path, output_path, bits=8, per_channel=False,
         excluded_layers=None, min_elements=0, layer_bits=None,
         native_int4=False, symmetric=False)
```

| Parameter | Meaning |
|-----------|---------|
| `input_path`, `output_path` | ONNX source and destination paths |
| `bits` | 8 or 4 |
| `per_channel` | Conv axis 0; MatMul last weight dimension; Gemm axis 1 or 0 according to `transB` |
| `excluded_layers` | Initializer names to retain in FP32 |
| `min_elements` | Skip smaller tensors; default 0 |
| `layer_bits` | Initializer-name dictionary of 4/8 bit overrides |
| `native_int4` | Store INT4 natively at opset 21; otherwise widen to INT8 storage |
| `symmetric` | Force weight zero points to zero |

This path selects direct inline FP32 Conv/MatMul/Gemm weight initializers, outputs weight
DequantizeLinear nodes, and primarily reduces file size. Activation parameters do
not affect weight ranges. Runtime memory reduction or faster inference is not
guaranteed. Weights in a separate file, which newer PyTorch versions write by default,
are unsupported: pass `external_data=False` to `torch.onnx.export`.

Embeddings, biases and unrelated constants remain unchanged. Shared weights with
conflicting axes or unsupported uses return errors; exclusions keep them FP32.
Indirect weights through Reshape/Transpose are skipped. See
[operator selection and migration](https://github.com/AR-Kamal/quantize-rs/blob/master/OPERATOR_QUANTIZATION.md).

## Static INT8 Conv activation quantization

**Signature:**

```python
quantize_with_calibration(
    input_path, output_path, calibration_data=None, bits=8, per_channel=True,
    method="auto", num_samples=100, sample_shape=None, native_int4=False,
    symmetric=False, excluded_layers=None, min_elements=0, layer_bits=None,
    activation_type="uint8", fold_batch_norm=True,
)
```

```python
import quantize_rs

report = quantize_rs.quantize_with_calibration(
    "model.onnx", "calibrated.onnx", calibration_data="samples.npy",
    excluded_layers=["sensitive.weight"], min_elements=16,
    layer_bits={"conv.weight": 8},
)
print(report.method, report.output_errors)
```

This function runs real inference to measure selected Conv activation tensors,
then inserts activation QuantizeLinear/DequantizeLinear pairs. Conv weights use
their own ranges. By default, BatchNormalization directly after a selected
Conv is merged into it. A ReLU or ReLU6 whose output is quantized next is removed,
because the quantization does the same. Other operators remain floating point.

| Parameter | Meaning |
|-----------|---------|
| `calibration_data` | Required representative FP32 `.npy` data shaped `[samples,C,H,W]` |
| `bits` | Must be 8 |
| `per_channel` | One symmetric scale per Conv output channel (default; `False` in 0.10.0). `False` uses one scale per weight tensor and is usually slower |
| `symmetric` | Only matters with `per_channel=False`; per-channel weights are always symmetric. Activations always use scalar asymmetric 8-bit parameters |
| `method` | `auto` (default; `percentile:99.99` in 0.11, `minmax` in 0.10.0), `minmax`, `percentile` (99.9), `percentile:NN`, `entropy`, or `mse` |
| `excluded_layers` | Conv initializer names to exclude |
| `min_elements` | Skip smaller Conv weights |
| `layer_bits` | Conv initializer overrides; only 8 supported |
| `activation_type` | `uint8` (default) or `int8` (0.10.0 behavior). Weights are always INT8 |
| `fold_batch_norm` | Merge BatchNormalization into Conv (default). Only applies with `per_channel=True` |
| `native_int4` | Must be False; use `quantize` for INT4 |
| `num_samples` | Legacy argument retained for compatibility; unused with data |
| `sample_shape` | Optional assertion that the supplied dataset has this sample shape |

Returns a `CalibrationReport`. `method` is the method of the saved model. With `auto`,
`output_errors` holds the difference between the outputs of the quantized and the FP32 model
for each compared method (0.05 is 5%); the smallest one is used, with a warning if even that one
is above 30%. A method that made the model fail is missing. For any other `method`, or if the
outputs could not be compared, it is empty. See
[choosing a method](https://github.com/AR-Kamal/quantize-rs/blob/master/CALIBRATION.md#choosing-a-method).

Requires one FP32 NCHW model input with batch size 1 or an open batch size. Other input
sizes may be open too: calibration uses those of the samples, and the saved model keeps them
open. Models at opset 7 to 12 are converted to 13. (Version 0.11 needs fixed sizes and opset 13.)
Missing calibration data, multiple inputs, existing QDQ, custom domains/subgraphs,
external tensors and unpreserved ONNX sections are rejected. Random fallback has
been removed. Excluded Conv nodes can still receive a quantized activation from a
selected upstream Conv. See [the full contract](https://github.com/AR-Kamal/quantize-rs/blob/master/CALIBRATION.md).

## Preparing data

Use representative preprocessed inputs from the deployment distribution. Define
`preprocess(image)` to match your model and return one `[C,H,W]` sample, without
the batch dimension. Given a collection of `calibration_images`, save the stacked
array as FP32:

```python
import numpy as np
samples = np.stack([preprocess(image) for image in calibration_images]).astype(np.float32)
np.save("samples.npy", samples)
```

Measure task accuracy on separate held-out data. There is no guaranteed accuracy
improvement over weight-only quantization or guaranteed inference speedup.

## Model information

`model_info(input_path)` returns `ModelInfo` with `name`, `version`,
`opset_version`, `num_nodes`, `inputs`, and `outputs`.

```python
import quantize_rs

info = quantize_rs.model_info("calibrated.onnx")
print(info.name, info.opset_version, info.inputs)
```

## Runtime integration and logging

After saving a preprocessed FP32 batch matching the model input as `input.npy`,
run inference:

```python
import numpy as np
import onnxruntime as ort

batch = np.load("input.npy")
options = ort.SessionOptions()
# Only on x64 CPUs without VNNI:
# options.add_session_config_entry("session.x64quantprecision", "1")
session = ort.InferenceSession("calibrated.onnx", options, providers=["CPUExecutionProvider"])
output = session.run(None, {session.get_inputs()[0].name: batch})
```

On x64 CPUs without VNNI, calibrated models can return wrong outputs unless you set the option in the
comment. On other CPUs, leave it out: since ONNX Runtime 1.25, it can double the time per image. See the
[CPU runtime guidance](https://github.com/AR-Kamal/quantize-rs/blob/master/CALIBRATION.md#cpu-runtime-precision).

Runtime fusion can change execution precision. In particular, ORT can fuse
weight DequantizeLinear/MatMul into a kernel that also quantizes activations.
See [runtime validation](https://github.com/AR-Kamal/quantize-rs/blob/master/OPERATOR_QUANTIZATION.md#validation) for FP32-activation
parity settings and separate default-runtime quality checks. Measure accuracy
and performance with the runtime settings you intend to deploy.

The [MNIST calibration report](https://github.com/AR-Kamal/quantize-rs/blob/master/eval/CNN_EVALUATION.md) and
[GPT-2 weight-only report](https://github.com/AR-Kamal/quantize-rs/blob/master/eval/GPT2_EVALUATION.md) include measured accuracy,
latency, and memory. Smaller files do not guarantee faster inference.

Both quantization functions release the Python GIL during heavy work. Calls remain
synchronous; use an executor if invoking them from an asyncio event loop.

Warnings use Python logging via pyo3-log. Configure logger levels before the first
quantization call. The wheel includes `quantize_rs.pyi` and `py.typed` for editor
and type-checker support.

## Verification

From the repository root, after installing this checkout's bindings and
`numpy`, `onnx`, and `onnxruntime`, build the CLI and run:

```bash
cargo build --locked --bin quantize-rs
python -m unittest discover -s eval -p test_operator_axes_smoke.py -v
python eval/operator_axes_smoke_test.py --binary target/debug/quantize-rs --python
python eval/calibration_smoke_test.py --binary target/debug/quantize-rs --python
```

On Windows append `.exe` to the binary path. The suites cover operator
selection, axes, Python keyword handling, filters, rejection behavior, and ONNX
Runtime output accuracy.

## License

[MIT](https://github.com/AR-Kamal/quantize-rs/blob/master/LICENSE)
