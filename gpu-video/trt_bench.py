#!/usr/bin/env python3
"""Build TensorRT engines and measure FP32, FP16, INT8, dynamic batch, and CUDA Graph."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnx
import tensorrt as trt
from cuda.bindings import runtime as cudart
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "tiny_frame.onnx"
ENGINE_DIR = ROOT / "models"
RESULT = ROOT / "results" / "trt_bench.json"

LOGGER = trt.Logger(trt.Logger.WARNING)
BATCH_MIN, BATCH_OPT, BATCH_MAX = 1, 4, 8
C, H, W = 3, 64, 64


def check(status):
    if isinstance(status, tuple):
        err = status[0]
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(str(err))
        if len(status) == 2:
            return status[1]
        return status[1:]
    if status != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(str(status))
    return None


def export_fp16(src: Path, dst: Path) -> None:
    model = onnx.load(str(src))
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32:
            init.CopyFrom(numpy_helper.from_array(arr.astype(np.float16), init.name))
    for value in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        tensor_type = value.type.tensor_type
        if tensor_type.elem_type == TensorProto.FLOAT:
            tensor_type.elem_type = TensorProto.FLOAT16
    onnx.save(model, str(dst))


def export_int8(src: Path, dst: Path, calib: np.ndarray) -> None:
    model = onnx.load(str(src))
    inits = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    input_scale = float(np.max(np.abs(calib)) / 127.0) or 1.0

    new_inits = [
        numpy_helper.from_array(np.array(input_scale, np.float32), "input_scale"),
        numpy_helper.from_array(np.array(0, np.int8), "input_zp"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "input_scale", "input_zp"], ["input_q"]),
        helper.make_node("DequantizeLinear", ["input_q", "input_scale", "input_zp"], ["input_dq"]),
    ]
    rename = {"input": "input_dq"}
    for node in model.graph.node:
        new_inputs = []
        for name in node.input:
            src_name = rename.get(name, name)
            if (
                src_name in inits
                and inits[src_name].dtype == np.float32
                and node.op_type in ("Conv", "Gemm")
            ):
                weight = inits[src_name]
                scale = float(np.max(np.abs(weight)) / 127.0) or 1.0
                quant = np.clip(np.round(weight / scale), -127, 127).astype(np.int8)
                q_name, s_name, z_name, dq_name = (
                    src_name + "_i8",
                    src_name + "_scale",
                    src_name + "_zp",
                    src_name + "_dq",
                )
                new_inits.extend(
                    [
                        numpy_helper.from_array(quant, q_name),
                        numpy_helper.from_array(np.array(scale, np.float32), s_name),
                        numpy_helper.from_array(np.array(0, np.int8), z_name),
                    ]
                )
                nodes.append(helper.make_node("DequantizeLinear", [q_name, s_name, z_name], [dq_name]))
                new_inputs.append(dq_name)
            elif src_name in inits:
                new_inits.append(numpy_helper.from_array(inits[src_name], src_name))
                new_inputs.append(src_name)
            else:
                new_inputs.append(src_name)
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        nodes.append(helper.make_node(node.op_type, new_inputs, list(node.output), name=node.name, **attrs))

    graph = helper.make_graph(nodes, "tiny_int8", model.graph.input, model.graph.output, new_inits)
    quantized = helper.make_model(graph, opset_imports=model.opset_import)
    quantized.ir_version = model.ir_version
    onnx.checker.check_model(quantized)
    onnx.save(quantized, str(dst))


def build_engine(onnx_path: Path) -> bytes:
    builder = trt.Builder(LOGGER)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, LOGGER)
    if not parser.parse(onnx_path.read_bytes()):
        errors = [parser.get_error(i).desc() for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parse failed: " + "; ".join(errors))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    profile = builder.create_optimization_profile()
    profile.set_shape("input", (BATCH_MIN, C, H, W), (BATCH_OPT, C, H, W), (BATCH_MAX, C, H, W))
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"engine build failed: {onnx_path}")
    return bytes(serialized)


class Runner:
    def __init__(self, engine_bytes: bytes) -> None:
        runtime = trt.Runtime(LOGGER)
        self.engine = runtime.deserialize_cuda_engine(engine_bytes)
        self.context = self.engine.create_execution_context()
        self.stream = check(cudart.cudaStreamCreate())
        self.input_dtype = self.engine.get_tensor_dtype("input")
        self.output_dtype = self.engine.get_tensor_dtype("logits")
        self.np_in = np.float16 if self.input_dtype == trt.DataType.HALF else np.float32
        self.np_out = np.float16 if self.output_dtype == trt.DataType.HALF else np.float32
        in_item = np.dtype(self.np_in).itemsize
        out_item = np.dtype(self.np_out).itemsize
        self.d_input = check(cudart.cudaMalloc(BATCH_MAX * C * H * W * in_item))
        self.d_output = check(cudart.cudaMalloc(BATCH_MAX * 10 * out_item))

    def infer(self, batch: np.ndarray) -> np.ndarray:
        batch = np.ascontiguousarray(batch, dtype=self.np_in)
        n = int(batch.shape[0])
        self.context.set_input_shape("input", tuple(batch.shape))
        check(
            cudart.cudaMemcpyAsync(
                self.d_input,
                batch.ctypes.data,
                batch.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                self.stream,
            )
        )
        self.context.set_tensor_address("input", int(self.d_input))
        self.context.set_tensor_address("logits", int(self.d_output))
        if not self.context.execute_async_v3(self.stream):
            raise RuntimeError("execute_async_v3 failed")
        out = np.empty((n, 10), dtype=self.np_out)
        check(
            cudart.cudaMemcpyAsync(
                out.ctypes.data,
                self.d_output,
                out.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                self.stream,
            )
        )
        check(cudart.cudaStreamSynchronize(self.stream))
        return out.astype(np.float32)

    def bench(self, batch: np.ndarray, iters: int = 80) -> float:
        for _ in range(8):
            self.infer(batch)
        start = time.perf_counter()
        for _ in range(iters):
            self.infer(batch)
        elapsed = time.perf_counter() - start
        return (batch.shape[0] * iters) / elapsed

    def bench_graph(self, batch: np.ndarray, iters: int = 80) -> float:
        batch = np.ascontiguousarray(batch, dtype=self.np_in)
        n = int(batch.shape[0])
        self.context.set_input_shape("input", tuple(batch.shape))
        self.context.set_tensor_address("input", int(self.d_input))
        self.context.set_tensor_address("logits", int(self.d_output))
        check(
            cudart.cudaMemcpy(
                self.d_input,
                batch.ctypes.data,
                batch.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
            )
        )
        for _ in range(3):
            self.context.execute_async_v3(self.stream)
        check(cudart.cudaStreamSynchronize(self.stream))

        check(
            cudart.cudaStreamBeginCapture(
                self.stream, cudart.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal
            )
        )
        self.context.execute_async_v3(self.stream)
        graph = check(cudart.cudaStreamEndCapture(self.stream))
        instantiated = check(cudart.cudaGraphInstantiate(graph, 0))
        graph_exec = instantiated[0] if isinstance(instantiated, tuple) else instantiated

        out = np.empty((n, 10), dtype=self.np_out)

        def once() -> None:
            check(
                cudart.cudaMemcpyAsync(
                    self.d_input,
                    batch.ctypes.data,
                    batch.nbytes,
                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                    self.stream,
                )
            )
            check(cudart.cudaGraphLaunch(graph_exec, self.stream))
            check(
                cudart.cudaMemcpyAsync(
                    out.ctypes.data,
                    self.d_output,
                    out.nbytes,
                    cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    self.stream,
                )
            )
            check(cudart.cudaStreamSynchronize(self.stream))

        for _ in range(5):
            once()
        start = time.perf_counter()
        for _ in range(iters):
            once()
        elapsed = time.perf_counter() - start
        return (n * iters) / elapsed


def ensure_engines() -> dict[str, Path]:
    ENGINE_DIR.mkdir(parents=True, exist_ok=True)
    fp16_onnx = ENGINE_DIR / "tiny_frame_fp16.onnx"
    int8_onnx = ENGINE_DIR / "tiny_frame_int8.onnx"
    rng = np.random.default_rng(0)
    calib = rng.random((32, C, H, W), dtype=np.float32)
    if not fp16_onnx.exists():
        export_fp16(MODEL, fp16_onnx)
    if not int8_onnx.exists():
        export_int8(MODEL, int8_onnx, calib)

    paths = {
        "fp32": ENGINE_DIR / "tiny_frame_fp32.engine",
        "fp16": ENGINE_DIR / "tiny_frame_fp16.engine",
        "int8": ENGINE_DIR / "tiny_frame_int8.engine",
    }
    sources = {"fp32": MODEL, "fp16": fp16_onnx, "int8": int8_onnx}
    for key, engine_path in paths.items():
        if not engine_path.exists():
            engine_path.write_bytes(build_engine(sources[key]))
    return paths


def main() -> None:
    paths = ensure_engines()
    rng = np.random.default_rng(1)
    one = rng.random((1, C, H, W), dtype=np.float32)
    eight = rng.random((8, C, H, W), dtype=np.float32)
    runners = {name: Runner(path.read_bytes()) for name, path in paths.items()}

    fp32_out = runners["fp32"].infer(one)
    result = {
        "fp32_batch1_fps": runners["fp32"].bench(one),
        "fp32_batch8_fps": runners["fp32"].bench(eight),
        "fp16_batch1_fps": runners["fp16"].bench(one),
        "fp16_batch8_fps": runners["fp16"].bench(eight),
        "int8_batch1_fps": runners["int8"].bench(one),
        "int8_batch8_fps": runners["int8"].bench(eight),
        "fp16_batch8_graph_fps": runners["fp16"].bench_graph(eight),
        "fp16_max_abs_vs_fp32": float(np.max(np.abs(runners["fp16"].infer(one) - fp32_out))),
        "int8_max_abs_vs_fp32": float(np.max(np.abs(runners["int8"].infer(one) - fp32_out))),
        "dynamic_batch_ok": list(runners["fp16"].infer(eight).shape) == [8, 10],
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
