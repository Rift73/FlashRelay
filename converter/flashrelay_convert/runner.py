"""Run a built FlashRelay TensorRT engine in a fresh process with NO plugin loaded.

Because every FlashRelay engine embeds the unified pure-CUDA plugin library at build time,
this process proves the `.engine` is 100% self-contained:

    python -m flashrelay_convert.runner check ENGINE GPU VERBOSE INPUT.npy OUTPUT.npy
    python -m flashrelay_convert.runner test  ENGINE GPU VERBOSE IMAGE     OUTPUT.png

check: one FP32 NCHW input in, the engine's output written as .npy.
test:  an RGB image upscaled into a PNG, plus median timing of 50 CUDA-graph replays
       after 20 warm-ups (excluding disk I/O).
"""

from __future__ import annotations

from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np
import tensorrt as trt

from .engine import logger
from .image import read_image
from .sizes import padded, size_text


class _CudaBindingsBackend:
    """Zero-PyTorch CUDA runtime backend via `cuda-bindings`."""

    def __init__(self, gpu: int) -> None:
        from cuda.bindings import runtime as cudart

        self.cudart = cudart
        self._ok(cudart.cudaSetDevice(gpu))
        self.stream = self._ok(cudart.cudaStreamCreate())
        self._x_dev: Any = None
        self._x_cap = 0
        self._y_dev: Any = None
        self._y_cap = 0

    def _ok(self, res: tuple[Any, ...]) -> Any:
        if res[0] != self.cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA error {res[0]}")
        return res[1] if len(res) == 2 else None

    def close(self) -> None:
        cudart = self.cudart
        for attr in ("_x_dev", "_y_dev"):
            ptr = getattr(self, attr, None)
            if ptr is not None:
                try:
                    cudart.cudaFree(ptr)
                except Exception:
                    pass
                setattr(self, attr, None)
        self._x_cap = 0
        self._y_cap = 0
        if getattr(self, "stream", None) is not None:
            try:
                cudart.cudaStreamDestroy(self.stream)
            except Exception:
                pass
            self.stream = None

    def __del__(self) -> None:
        self.close()

    def _ensure_bufs(self, x_nbytes: int, y_nbytes: int) -> tuple[Any, Any]:
        cudart = self.cudart
        if x_nbytes > self._x_cap or self._x_dev is None:
            if self._x_dev is not None:
                self._ok(cudart.cudaFree(self._x_dev))
                self._x_dev = None
                self._x_cap = 0
            self._x_dev = self._ok(cudart.cudaMalloc(x_nbytes))
            self._x_cap = x_nbytes
        if y_nbytes > self._y_cap or self._y_dev is None:
            if self._y_dev is not None:
                self._ok(cudart.cudaFree(self._y_dev))
                self._y_dev = None
                self._y_cap = 0
            self._y_dev = self._ok(cudart.cudaMalloc(y_nbytes))
            self._y_cap = y_nbytes
        return self._x_dev, self._y_dev

    def stream_ptr(self) -> int:
        return int(self.stream)

    def run_once(self, context: Any, in_name: str, out_name: str, x: np.ndarray) -> np.ndarray:
        cudart = self.cudart
        if not context.set_input_shape(in_name, x.shape):
            raise RuntimeError(f"TensorRT rejected input shape {x.shape} for {in_name!r}.")
        out_shape = tuple(int(d) for d in context.get_tensor_shape(out_name))
        if any(d <= 0 for d in out_shape):
            raise RuntimeError(f"TensorRT did not resolve output shape for {out_name!r}: {out_shape}.")
        y = np.empty(out_shape, np.float32)
        x_dev, y_dev = self._ensure_bufs(x.nbytes, y.nbytes)
        self._ok(cudart.cudaMemcpy(x_dev, x.ctypes.data, x.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice))
        if not context.set_tensor_address(in_name, int(x_dev)):
            raise RuntimeError(f"TensorRT failed to bind input address for {in_name!r}.")
        if not context.set_tensor_address(out_name, int(y_dev)):
            raise RuntimeError(f"TensorRT failed to bind output address for {out_name!r}.")
        if not context.execute_async_v3(int(self.stream)):
            raise RuntimeError("TensorRT failed to run the engine.")
        self._ok(cudart.cudaStreamSynchronize(self.stream))
        self._ok(cudart.cudaMemcpy(y.ctypes.data, y_dev, y.nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost))
        return y

    def replay_ms(self, context: Any) -> float:
        cudart = self.cudart
        mode = cudart.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal
        graph = replay = start = end = None
        try:
            self._ok(cudart.cudaStreamBeginCapture(self.stream, mode))
            launched = context.execute_async_v3(int(self.stream))
            graph = self._ok(cudart.cudaStreamEndCapture(self.stream))
            if not launched:
                raise RuntimeError("TensorRT failed to capture the engine in a CUDA graph.")
            replay = self._ok(cudart.cudaGraphInstantiate(graph, 0))
            for _ in range(20):
                self._ok(cudart.cudaGraphLaunch(replay, self.stream))
            self._ok(cudart.cudaStreamSynchronize(self.stream))
            start, end = self._ok(cudart.cudaEventCreate()), self._ok(cudart.cudaEventCreate())
            times: list[float] = []
            for _ in range(50):
                self._ok(cudart.cudaEventRecord(start, self.stream))
                self._ok(cudart.cudaGraphLaunch(replay, self.stream))
                self._ok(cudart.cudaEventRecord(end, self.stream))
                self._ok(cudart.cudaEventSynchronize(end))
                times.append(float(self._ok(cudart.cudaEventElapsedTime(start, end))))
            return statistics.median(times)
        finally:
            if end is not None:
                cudart.cudaEventDestroy(end)
            if start is not None:
                cudart.cudaEventDestroy(start)
            if replay is not None:
                cudart.cudaGraphExecDestroy(replay)
            if graph is not None:
                cudart.cudaGraphDestroy(graph)


class _TorchCudaBackend:
    """Fallback CUDA runtime backend when `cuda-bindings` is not installed."""

    def __init__(self, gpu: int) -> None:
        import torch

        self.torch = torch
        torch.cuda.set_device(gpu)
        self.device = torch.device(f"cuda:{gpu}")
        self.stream = torch.cuda.Stream(device=self.device)
        self._tensors: list[Any] = []

    def close(self) -> None:
        self._tensors.clear()

    def run_once(self, context: Any, in_name: str, out_name: str, x: np.ndarray) -> np.ndarray:
        torch = self.torch
        if not context.set_input_shape(in_name, x.shape):
            raise RuntimeError(f"TensorRT rejected input shape {x.shape} for {in_name!r}.")
        out_shape = tuple(int(d) for d in context.get_tensor_shape(out_name))
        if any(d <= 0 for d in out_shape):
            raise RuntimeError(f"TensorRT did not resolve output shape for {out_name!r}: {out_shape}.")
        x_t = torch.from_numpy(x).to(device=self.device, dtype=torch.float32).contiguous()
        y_t = torch.empty(out_shape, device=self.device, dtype=torch.float32)
        self._tensors = [x_t, y_t]
        if not context.set_tensor_address(in_name, int(x_t.data_ptr())):
            raise RuntimeError(f"TensorRT failed to bind input address for {in_name!r}.")
        if not context.set_tensor_address(out_name, int(y_t.data_ptr())):
            raise RuntimeError(f"TensorRT failed to bind output address for {out_name!r}.")
        if not context.execute_async_v3(int(self.stream.cuda_stream)):
            raise RuntimeError("TensorRT failed to run the engine.")
        self.stream.synchronize()
        return y_t.cpu().numpy()

    def replay_ms(self, context: Any) -> float:
        torch = self.torch
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(self.stream):
            graph.capture_begin()
            ok = context.execute_async_v3(int(self.stream.cuda_stream))
            graph.capture_end()
        if not ok:
            raise RuntimeError("TensorRT failed to capture the engine in a CUDA graph.")
        with torch.cuda.stream(self.stream):
            for _ in range(20):
                graph.replay()
        self.stream.synchronize()
        times: list[float] = []
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.stream):
            for _ in range(50):
                s_ev.record(self.stream)
                graph.replay()
                e_ev.record(self.stream)
                e_ev.synchronize()
                times.append(float(s_ev.elapsed_time(e_ev)))
        return statistics.median(times)


def _make_backend(gpu: int) -> Any:
    try:
        return _CudaBindingsBackend(gpu)
    except ImportError:
        return _TorchCudaBackend(gpu)


class Session:
    """One self-contained TensorRT engine with its context and stream."""

    def __init__(self, path: Path, gpu: int, verbose: bool) -> None:
        self.backend = _make_backend(gpu)
        self.runtime = trt.Runtime(logger(verbose))
        # Engines built with `plugins_to_serialize` embed native CUDA plugin code;
        # TensorRT requires explicit opt-in on the runtime before deserialization.
        if hasattr(self.runtime, "engine_host_code_allowed"):
            self.runtime.engine_host_code_allowed = True
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            self.backend.close()
            raise SystemExit(
                f"{path.name} could not be loaded; TensorRT's error is above. One"
                " possible cause: an engine loads only in the TensorRT version that"
                f" built it (this is {trt.__version__}) and on the GPU model it was"
                " built on; a damaged or incomplete file is another."
            )
        self.context = self.engine.create_execution_context()
        if self.context is None:
            self.backend.close()
            raise SystemExit(f"{path.name}: TensorRT failed to create an execution context.")
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        if len(inputs) != 1 or len(outputs) != 1:
            self.backend.close()
            raise SystemExit(f"{path.name}: expected 1 input and 1 output tensor, got {len(inputs)} and {len(outputs)}.")
        self.input, self.output = inputs[0], outputs[0]
        if (
            self.engine.get_tensor_dtype(self.input) != trt.float32
            or self.engine.get_tensor_dtype(self.output) != trt.float32
        ):
            self.backend.close()
            raise SystemExit(f"{path.name}: expected FP32 input and FP32 output tensors.")

    def close(self) -> None:
        self.backend.close()

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def bounds(self) -> tuple[tuple[int, int], tuple[int, int]]:
        shape = tuple(self.engine.get_tensor_shape(self.input))
        if -1 not in shape:
            return shape[2:], shape[2:]
        low, _, high = self.engine.get_tensor_profile_shape(self.input, 0)
        return tuple(low[2:]), tuple(high[2:])

    def run(self, x: np.ndarray) -> np.ndarray:
        return self.backend.run_once(self.context, self.input, self.output, x)

    def replay_ms(self) -> float:
        return self.backend.replay_ms(self.context)


def test(session: Session, image_path: Path, png: Path) -> None:
    from PIL import Image

    pixels, note = read_image(image_path)
    if note:
        print(note)
    size = pixels.shape[:2]
    low, high = session.bounds()
    if low == high:
        if size != low:
            raise SystemExit(
                f"{image_path.name} is {size_text(size)}, but this engine takes only"
                f" {size_text(low)} images (a fixed engine): resize or crop the image,"
                " or build an engine for its size or a size range."
            )
    elif not all(a <= b <= c for a, b, c in zip(low, padded(size), high, strict=True)):
        raise SystemExit(
            f"{image_path.name} is {size_text(size)} (padded to"
            f" {size_text(padded(size))}), outside this engine's range"
            f" {size_text(low)} to {size_text(high)}."
        )
    height, width = size
    pad_height, pad_width = padded(size)
    x = pixels.transpose(2, 0, 1)[None]
    pad_h, pad_w = pad_height - height, pad_width - width
    if pad_h or pad_w:
        mode = "reflect" if (height > pad_h and width > pad_w) else "edge"
        x = np.pad(x, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)), mode)
    y = session.run(np.ascontiguousarray(x))
    scale = y.shape[2] // pad_height
    y = y[0, :, : height * scale, : width * scale]
    out = (np.clip(y, 0, 1) * 255 + 0.5).astype(np.uint8).transpose(1, 2, 0)
    Image.fromarray(out).save(png)
    print(f"Test image: {png}")
    print(
        f"Engine time: {session.replay_ms():.2f} ms per {size_text((pad_height, pad_width))}"
        " image (median of 50 CUDA-graph replays after 20 warm-ups; reading and writing"
        " the image not included)"
    )


def main(mode: str, engine: str, gpu: str, verbose: str, source: str, target: str) -> None:
    with Session(Path(engine), int(gpu), verbose == "1") as session:
        if mode == "check":
            x = np.ascontiguousarray(np.load(source), dtype=np.float32)
            np.save(target, session.run(x))
        else:
            test(session, Path(source), Path(target))


if __name__ == "__main__":
    main(*sys.argv[1:])
