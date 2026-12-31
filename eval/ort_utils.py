"""ONNX Runtime CPU settings for static quantization evaluation."""
import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def large_sums_overflow():
    """Whether ONNX Runtime's default INT8 kernels cut off large sums on this CPU.

    They do on x64 CPUs without VNNI, because two products are added in 16 bits.
    """
    values = {"x_scale": np.float32(1), "x_zero": np.uint8(0),
              "w": np.full((1, 2, 1, 1), 127, np.int8), "w_scale": np.float32(1), "w_zero": np.int8(0),
              "y_scale": np.float32(2 * 255 * 127 / 200), "y_zero": np.uint8(0)}
    graph = helper.make_graph(
        [helper.make_node("QLinearConv", ["x", *values], ["y"])], "large_sum",
        [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 2, 1, 1])],
        [helper.make_tensor_value_info("y", TensorProto.UINT8, [1, 1, 1, 1])],
        [numpy_helper.from_array(np.asarray(value), name) for name, value in values.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run(None, {"x": np.full((1, 2, 1, 1), 255, np.uint8)})[0].item() != 200


# This option selects slower kernels that are always exact. Since version 1.25, ONNX Runtime also
# uses them on CPUs with VNNI, where they double the time and return the same outputs.
CPU_SESSION_CONFIG = {"session.x64quantprecision": "1"} if large_sums_overflow() else {}


def cpu_session_options():
    """Options with which optimized INT8 models are exact on this CPU, and as fast as possible.

    Graph fusion stays enabled.
    https://github.com/microsoft/onnxruntime/blob/v1.32.0/include/onnxruntime/core/session/onnxruntime_session_options_config_keys.h
    """
    options = ort.SessionOptions()
    for key, value in CPU_SESSION_CONFIG.items():
        options.add_session_config_entry(key, value)
    return options
