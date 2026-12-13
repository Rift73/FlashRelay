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
        self._bufs: list[Any] = []

    def _ok(self, res: tuple[Any, ...]) -> Any:
        if res[0] != self.cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA error {res[0]}")
        return res[1] if len(res) == 2 else None

    def stream_ptr(self) -> int:
        return int(self.stream)

    def run_once(self, context: Any, in_name: str, out_name: str, x: np.ndarray) -> np.ndarray:
        cudart = self.cudart
        context.set_input_shape(in_name, x.shape)
        y = np.empty(tuple(context.get_tensor_shape(out_name)), np.float32)
        x_dev = self._ok(cudart.cudaMalloc(x.nbytes))
        y_dev = self._ok(cudart.cudaMalloc(y.nbytes))
        self._bufs.extend((x_dev, y_dev))
        self._ok(cudart.cudaMemcpy(x_dev, x.ctypes.data, x.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice))
        context.set_tensor_address(in_name, int(x_dev))
        context.set_tensor_address(out_name, int(y_dev))
        if not context.execute_async_v3(int(self.stream)):
            raise RuntimeError("TensorRT failed to run the engine.")
        self._ok(cudart.cudaStreamSynchronize(self.stream))
        self._ok(cudart.cudaMemcpy(y.ctypes.data, y_dev, y.nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost))
        return y

    def replay_ms(self, context: Any) -> float:
        cudart = self.cudart
        mode = cudart.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal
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


class _TorchCudaBackend:
    """Fallback CUDA runtime backend when `cuda-bindings` is not installed."""

    def __init__(self, gpu: int) -> None:
        import torch

        self.torch = torch
        torch.cuda.set_device(gpu)
        self.device = torch.device(f"cuda:{gpu}")
        self.stream = torch.cuda.Stream(device=self.device)
        self._tensors: list[Any] = []

    def run_once(self, context: Any, in_name: str, out_name: str, x: np.ndarray) -> np.ndarray:
        torch = self.torch
        context.set_input_shape(in_name, x.shape)
        out_shape = tuple(context.get_tensor_shape(out_name))
        x_t = torch.from_numpy(x).to(device=self.device, dtype=torch.float32).contiguous()
        y_t = torch.empty(out_shape, device=self.device, dtype=torch.float32)
        self._tensors = [x_t, y_t]
        context.set_tensor_address(in_name, int(x_t.data_ptr()))
        context.set_tensor_address(out_name, int(y_t.data_ptr()))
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
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise SystemExit(
                f"{path.name} could not be loaded; TensorRT's error is above. One"
                " possible cause: an engine loads only in the TensorRT version that"
                f" built it (this is {trt.__version__}) and on the GPU model it was"
                " built on; a damaged or incomplete file is another."
            )
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.input = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.output = next(n for n in names if n != self.input)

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
    x = np.pad(x, ((0, 0), (0, 0), (0, pad_height - height), (0, pad_width - width)), "reflect")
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
    session = Session(Path(engine), int(gpu), verbose == "1")
    if mode == "check":
        x = np.ascontiguousarray(np.load(source), dtype=np.float32)
        np.save(target, session.run(x))
    else:
        test(session, Path(source), Path(target))


if __name__ == "__main__":
    main(*sys.argv[1:])
