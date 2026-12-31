# Architecture

quantize-rs is a Rust library, CLI and Python extension for ONNX quantization.
The ordinary path compresses FP32 weights to INT8/INT4. The v0.10.0 static
calibration path additionally quantizes selected Conv activation boundaries.
See [CALIBRATION.md](CALIBRATION.md) for its precise restrictions and migration.

## Module map

| Module | Responsibility |
|--------|----------------|
| `src/quantization/mod.rs` | Shared INT8/INT4 math, explicit per-channel axes, packing, filtering and parallel weight quantization |
| `src/onnx_utils/selection.rs` | Direct operator weight roles, inferred axes and shared-use validation |
| `src/onnx_utils/mod.rs` | ONNX loading, metadata, initializer extraction, QDQ introspection and atomic saving |
| `src/onnx_utils/graph_builder.rs` | Weight QDQ transform and connectivity validation |
| `src/onnx_utils/opset.rs` | Raising the opset and converting the operators that changed |
| `src/onnx_utils/calibrated.rs` | Static Conv eligibility, activation QDQ insertion, collision-free activation names and transactional candidate transform |
| `src/onnx_utils/batch_norm.rs` | Merging BatchNormalization into per-channel Conv weights before calibration |
| `src/onnx_utils/readers.rs` | Deciding which operators read the quantized value of a tensor and which its FP32 value |
| `src/onnx_utils/relu.rs` | Removing ReLU, ReLU6 and Clip nodes that the quantization after them replaces |
| `src/onnx_utils/replaced.rs` | Telling the nodes that calibration replaced from lost ones, for `validate` and `benchmark` |
| `src/onnx_utils/matrix_calibrated.rs` | Experimental MatMul/Gemm eligibility, fixed `[1,K]` input validation and calibration planning |
| `src/onnx_utils/quantization_nodes.rs` | Internal protobuf builders and native INT4 wire packing |
| `src/calibration/static_quantization.rs` | Public `quantize_static` orchestration, dataset validation and automatic choice of the range method |
| `src/calibration/output_error.rs` | Difference between the outputs of a quantized model and its FP32 source, measured with tract |
| `src/calibration/inference.rs` | tract inference, original tensor labels and activation statistics collection |
| `src/calibration/resize.rs` | Linear and `ceil` nearest `Resize` for tract, computed as in ONNX Runtime |
| `src/calibration/operators.rs` | Other operators that tract gets wrong: DequantizeLinear before a Softmax, and GatherND |
| `src/calibration/stats.rs` | Histograms and MinMax/Percentile/Entropy/MSE range optimization |
| `src/calibration/mod.rs` | FP32 sample datasets, `.npy` and optional safetensors input |
| `src/config.rs` | YAML/TOML weight-only configurations |
| `src/cli/commands.rs` | CLI workflows and human/JSON reporting |
| `src/python.rs` | PyO3 API; GIL released around heavy work |
| `src/errors.rs` | Typed errors at public library boundaries |
| `proto/onnx.proto3`, `build.rs` | Vendored schema compiled by protox/prost-build without system protoc |

## Weight-only flow

```text
OnnxModel::load
  -> select_weights(config): direct inline FP32 Conv/MatMul/Gemm weights
  -> validate uses and infer axes into private-field SelectedWeight records
  -> Quantizer::new(config).quantize_selected_weights
  -> filter and parallel quantization using each weight's own values
  -> QdqWeightInput blocks
  -> save_quantized_with_options
  -> raise the opset if the weights need it, converting operators that changed
  -> weight DequantizeLinear nodes and atomic file replacement
```

INT4 is packed internally. It is widened to INT8 bytes by default when saving;
native INT4 requires opset 21. Model-aware per-channel axes are Conv 0, MatMul's
last weight dimension and Gemm 1 (0 for transB=1). The axis-0 path retains its
contiguous loop; other axes use strides without transposing stored values.
`to_f32` uses the same stored axis, including packed INT4 and MSE reporting.
Raw `extract_weights` and `quantize_weights` remain available with their previous
rank-based/axis-0 behavior. See [the operator policy](OPERATOR_QUANTIZATION.md).

## Static activation flow

```text
quantize_static(input_path, output_path, dataset, config)
  -> validate the single FP32 NCHW input and representative finite samples
  -> convert_for_calibration: raise opset 7 to 12 to 13; inference then uses this copy, not the file
  -> calibration_plan: select supported Conv weights
  -> fold_batch_norm and remove_redundant_relus: simplify the graph around these Conv nodes
  -> calibration_plan: updated weights and their tensor edges
  -> pooled_tensors: MaxPool outputs that take over the range of the MaxPool input
  -> Quantizer::new(config): quantize weights from their own ranges
  -> ActivationEstimator::for_tensors: expose only selected activation edges
  -> real tract inference and tensor-name-keyed activation statistics
  -> compare_methods, only without a configured method: build the model for each candidate
     method in memory, run it with tract and keep the method with the smallest output error
  -> save_calibrated: build candidate model with activation QDQ
  -> validate connectivity, insert weight DQ, reuse atomic writer
```

`Source` in `src/calibration/inference.rs` is the FP32 model that inference reads: the input
file, or the encoded model if its opset was raised. `fix_input_shape` in the same file gives the
sizes that the model input leaves open the values of the samples. Only the copy for inference
changes, so the saved model stays flexible.

tract does not label source outlets automatically, so the estimator explicitly
labels them using original input names. Computational tensor labels are resolved
before optimization; output-slot order preserves the correspondence after
optimization. Node names and initializer names are never used to match activation
statistics to weights. Standalone `ActivationEstimator` also reports tensor names.

With per-channel weights, `src/onnx_utils/batch_norm.rs` first merges BatchNormalization
into the selected Conv nodes. The Conv takes the BatchNormalization output name, so inference
on the source file still yields the right statistics for every remaining tensor.
`src/onnx_utils/relu.rs` does the same for a ReLU or ReLU6 whose output is quantized next: the
node before it takes the ReLU output name. That tensor is only correct again once it is
quantized from zero upward, so its name is passed to `save_calibrated` in `Activations::rectified`.
A Clip with other limits can only be removed after the QDQ pairs are in place, because only the
final range shows whether it changes anything (`remove_redundant_clips`).

In `src/onnx_utils/calibrated.rs`, `pooled_tensors` finds the MaxPool outputs that take over the
range of the MaxPool input. `Activations::params` looks them up, so the QDQ pairs, the bias scales
and the simulated model below all use the same range. Before saving, `fit_conv_biases` raises
weight scales that would overflow the INT32 bias of an integer Conv.

To compare range methods, `encode_simulated` in the same file builds the graph that would be
saved, but stores the rounded weights as FP32. tract 0.21 applies the first scale of a
per-channel DequantizeLinear to every channel, so it cannot run the saved model correctly.

Each selected Conv input receives scalar UINT8 QDQ (INT8 on request). Rounding has to gain
something, so another operator reads the quantized value only if that lets it, or the operator
before it, run on integers. `QuantizedEdges` in `src/onnx_utils/readers.rs` decides this, also for
the removal of ReLUs. A selected upstream Conv output already has QDQ and is reused.
Conv outputs and tensors that lost their ReLU are renamed internally and restored by DQ,
preserving original public output names and downstream references. Q/DQ nodes are inserted in
execution order. Generated activation names avoid existing graph names and
planned weight-QDQ names. Activation zero-point initializers have UINT8 or INT8 dtype;
scales have FP32 dtype, and ranges include zero.

The `symmetric` and `per_channel` flags affect weights only. Activations use
per-tensor asymmetric 8-bit parameters. Other operators are left floating point. Excluded
layers can consume a quantized output from a selected upstream Conv; exclusion
means no local quantization is inserted for that Conv.

The old `Quantizer::with_calibration` constructor is deprecated. Objects built
through it return `UnsupportedConfig` on quantization, preventing both silent
fallback and accidental use of activation ranges for weights. Its signature is
retained to provide an actionable migration error.

## Boundaries and compatibility

Dataset dimensions and byte capacities are checked before sample splitting or
generation. Activation sums, running means and second moments stay in f64;
the public mean/std getters still return f32. Histograms retain their existing
approximate range-estimation behavior.

`try_load_quantized_info` validates dimensions and scale/zero-point payload
lengths and returns typed errors. CLI validation/benchmark reports use this path.
The older `load_quantized_info` signature remains; malformed metadata causes a
warning and an empty list. Missing initializers retain scalar defaults; malformed
present initializers never allocate fallback vectors derived from their shapes.

`calibration` is enabled by default and includes tract/ndarray. Without it,
weight-only quantization, range math and datasets built from vectors remain
available. Optional features include `python`, `mmap`, and `safetensors-input`.
The `python` feature alone does not expose activation calibration functions.

`QuantConfig` and `QdqWeightInput` have public fields and implement `Default`.
Their field sets are frozen for v1.x: adding fields can break downstream exhaustive
literals. Future options must use separate types/new methods or a major release.
New extensible option types should use constructors/builders with private fields
or `#[non_exhaustive]` from introduction. `Default` alone does not grant compatible
field additions. Public result-only types and enums use `#[non_exhaustive]` where
already declared; `QuantRange` is sealed. Raw `onnx_proto` is doc-hidden and
explicitly outside the stable API contract.

Atomic saving uses a unique sibling temporary file, syncs it, then renames it.
The static path transforms a candidate model and publishes it only after checks.
Invalid configurations/data do not replace existing output files. The candidate
clone has a memory cost; this path does not claim zero-copy loading or large-model
memory optimization.

Unsupported external data and unpreserved sections are errors in static
calibration. The older weight-only save path retains its warning-based behavior.
The Conv path converts older models with `onnx_utils/opset.rs`; the matrix path requires opset 13.

## Validation

The experimental `quantize_static_matrix` path has separate graph/input planning
in `onnx_utils/matrix_calibrated.rs`, with a fixed FP32 `[1,K]` contract. It reuses
tract tensor statistics and the common activation-QDQ writer, selecting matrix
operators explicitly. The Conv entry point still selects Conv only. See
[MATRIX_CALIBRATION.md](MATRIX_CALIBRATION.md).

- Rust unit/property tests cover weight math, range optimization and ONNX utilities.
- `tests/integration.rs` covers weight saving, errors and rejection of legacy
  calibrated-weight calls.
- `tests/static_calibration.rs` runs actual tract inference on generated graphs;
  it checks dataset sensitivity, weight independence, per-channel settings, the automatic
  choice of a method, open input sizes, older opsets, filtering, shared edges, naming collisions
  and failure preservation.
- `tests/operator_selection.rs` covers weight roles, inferred axes, sharing,
  filters and mixed-bit propagation; `eval/operator_axes_smoke_test.py` checks
  MatMul/Gemm serialization, ONNX Runtime optimization parity and Python routing.
- `tests/matrix_calibration.rs` checks the separate matrix activation API through
  real inference. `eval/matrix_calibration_smoke_test.py` verifies held-out output
  error, runtime parity, integer kernels and documented fan-out fusion limits.
- `eval/ort_smoke_test.py` executes four weight-only storage configurations in ORT.
- `eval/opset_upgrade_smoke_test.py` raises the opset of a small model for every operator
  that changed between opset 7 and 21 and compares the outputs in ORT. It reads the ONNX
  schemas and fails if an operator that changed has no test.
- `eval/calibration_smoke_test.py` checks static Conv output accuracy on held-out
  synthetic samples with ORT optimizations enabled and disabled, all four range
  methods, CLI reports and Python API parity. It also measures the reported output errors in ORT,
  and runs models with open sizes on other batch and image sizes, at several opsets.
- `eval/cnn_evaluation.py` compares all three variants on labeled image data.
  The MNIST preset uses 1,000 training examples and all 10,000 held-out test images.
  See [the evaluation report](eval/CNN_EVALUATION.md) for results and limitations.
- `eval/vision_evaluation.py` measures accuracy and latency of three pretrained networks on
  labeled images. See [the vision report](eval/VISION_EVALUATION.md).
- `eval/speed_check.py` compares the speed of 18 calibrated networks with an earlier version and
  fails if one is more than 10% slower. Run it before a release, or start
  `.github/workflows/speed.yml`, which does the same on x64 and ARM. `test_speed_check.py` covers
  its decisions.
- `eval/benchmark_gpt2.py` delegates to `gpt2_evaluation.py` for a pinned WikiText-2
  INT8 evaluation. `weight_coverage.py` audits candidates and verifies them against
  actual Rust QDQ output, including unchanged initializers. Separate processes
  measure each variant; ORT profiling records executed matrix input types.
  `test_gpt2_evaluation.py` checks token accounting, loss math, gates and coverage.
  See [the bounded GPT-2 report](eval/GPT2_EVALUATION.md).
- `eval/validate_models.py` retains historical weight-only model evaluations.
  Weight-only results do not establish static activation calibration accuracy.

The synthetic checks are correctness regressions, not task-accuracy or speed
claims. Real-dataset accuracy and runtime profiling are still required before
promoting the activation path to a production stability promise.
