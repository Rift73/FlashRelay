"""The flashrelay-convert command line."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

from . import UserError, __version__
from .checkpoint import detect_family, read_state
from .engine import (
    MAX_AUX_STREAMS,
    OUTPUT,
    build_engine,
    family_from_manifest,
    gpu_capability,
    gpu_name,
    gpu_names,
    input_name,
    plugin_family_from_manifest,
)
from .image import read_image
from .onnx_export import STATIC_SIZE, export_onnx, read_manifest
from .sizes import ALIGNMENT, MIN_SIDE, check_indexing, parse_size, size_text

CHECKPOINTS = (".safetensors", ".pth")
FIXED_EXAMPLE = "--size 576x576"

DESCRIPTION = """\
Convert a FlashRelay 2x image super-resolution model for NVIDIA TensorRT: into a
TensorRT-only ONNX file (--onnx), into a self-contained TensorRT engine with
FlashRelay's CUDA kernels embedded (--engine), or into both (default).

The ONNX holds FlashRelay's fused TensorRT plugin nodes: only this tool's engine
build can read it. Both models use the W8 reconstruction with Tensor Core
acceleration and FP32 I/O (auto-selecting BF16 residual trunk when checkpoint
activations exceed FP16's safe range). Denoise adds a final FP32 brightness correction.

<input> is a raw unfused FP32 FlashRelay checkpoint (.safetensors or .pth)
or an .onnx file written by this tool; from an .onnx file only an engine is built."""

EPILOG = f"""\
size:
  Any fixed WIDTHxHEIGHT with width and height >= {MIN_SIDE} and multiples of {ALIGNMENT}
  (default: 576x576; e.g. --size 720x540, --size 1280x720, --size 1920x1080).

precision:
  --precision auto (default) uses FP16 when checkpoint activations fit safely within
  FP16 bounds, and automatically switches the inter-block residual trunk to BF16
  (while keeping post-LayerNorm intra-block GEMMs and attention in FP16 Tensor Cores)
  when activations exceed 16,000.

check:
  After building an engine from a checkpoint, the engine is loaded in a fresh process
  (without external plugin files), run on a seeded test image (including CUDA graph
  replay), and compared against the PyTorch FP32 model on CPU when free RAM and time
  budget allow (otherwise a finite-output smoke test runs and is recorded in the
  .json sidecar). A failed check leaves the file as <name>.engine.failed.
  Pass --no-verify to skip the check.

examples:
  flashrelay-convert model.safetensors --size 576x576
  flashrelay-convert model.safetensors --size 720x540
  flashrelay-convert model.safetensors --size 720x540 --precision bf16
  flashrelay-convert model.safetensors --size 576x576 --test photo.png
  flashrelay-convert model_720x540.onnx"""


def output_name(model: str, shape: str, extension: str) -> str:
    return f"{model}_{shape}{extension}"


def model_name(onnx_stem: str) -> str:
    return re.sub(r"_(dynamic|\d+x\d+)(_(fp16|bf16))?$", "", onnx_stem)


def run_child(
    mode: str, engine: Path, args: argparse.Namespace, source: Path, target: Path, *, raise_on_error: bool = False
) -> None:
    env = dict(os.environ)
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "flashrelay_convert.runner",
            mode,
            str(engine),
            str(args.gpu),
            "1" if args.verbose else "0",
            str(source),
            str(target),
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    if done.returncode:
        if raise_on_error:
            raise RuntimeError(f"engine runner exited with status {done.returncode}")
        sys.exit(done.returncode)


def sidecar_contents(
    manifest: dict[str, Any],
    tensorrt_version: str,
    gpu: str,
    check: dict[str, Any] | None,
) -> dict[str, Any]:
    spec = manifest["specialization"]
    family = family_from_manifest(manifest)
    plugin_family = plugin_family_from_manifest(manifest)
    precision = str(spec.get("precision", manifest.get("tail", {}).get("tail_precision", "fp16")))
    return {
        "tool": f"flashrelay-convert {__version__}",
        "model": family,
        "plugin_family": plugin_family,
        "schema": manifest.get("schema"),
        "backend_revision": manifest.get("backend_revision"),
        "precision": precision,
        "topology": manifest.get("structure", {}).get("topology")
        or manifest.get("structure", {}).get("wiring"),
        "scale": spec["scale"],
        "max_aux_streams": MAX_AUX_STREAMS,
        "plugins": "embedded (requires IRuntime::setEngineHostCodeAllowed(true) / runtime.engine_host_code_allowed = True)",
        "input": {
            "name": input_name(spec),
            "layout": "NCHW, batch 1, RGB",
            "type": "float32",
            "values": "0 to 1",
            "size": size_text((spec["height"], spec["width"])),
            "size_format": "WIDTHxHEIGHT",
            "multiple_of": spec.get("alignment", ALIGNMENT),
        },
        "output": {
            "name": OUTPUT,
            "layout": "NCHW, batch 1, RGB",
            "type": "float32",
            "values": "about 0 to 1 (clip before converting to 8 bits)",
            "size": f"{spec['scale']} x the input's width and height",
        },
        "tensorrt": tensorrt_version,
        "gpu": gpu,
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "self_check": check,
    }


def self_check(
    engine: Path,
    args: argparse.Namespace,
    scale: int,
    state_key: str | None,
) -> dict[str, Any]:
    import numpy as np

    from . import reference

    wanted = args.size
    free = reference.free_gib()

    def acceptable(candidate: tuple[int, int]) -> bool:
        memory, seconds = reference.cost(scale, candidate)
        return reference.fits(memory, free) and seconds <= reference.RANGE_SECONDS

    size = reference.check_size(wanted, wanted, acceptable)
    x = reference.check_input(wanted)
    with tempfile.TemporaryDirectory(prefix="flashrelay-convert-") as temporary:
        source, result = Path(temporary, "x.npy"), Path(temporary, "y.npy")
        np.save(source, x)
        try:
            run_child("check", engine, args, source, result, raise_on_error=True)
        except RuntimeError as error:
            return {"passed": False, "compared": False, "failure": str(error)}
        output = np.load(result)

    if size is None:
        memory, seconds = reference.cost(scale, wanted)
        if not reference.fits(memory, free):
            reason = (
                f"the model on CPU would need about {memory:.1f} GiB"
                f" at {size_text(wanted)}, and {free:.1f} GiB of memory is free"
            )
        else:
            reason = (
                f"the CPU FP32 reference at {size_text(wanted)} is estimated at"
                f" {seconds:.0f} s (budget {reference.RANGE_SECONDS} s)"
            )
        if not bool(np.isfinite(output).all()):
            return {"passed": False, "compared": False, "failure": "the engine's output is not finite."}
        print(
            f"Self-check: numerical comparison skipped ({reason}); finite-output smoke test passed."
        )
        return {"passed": True, "compared": False, "smoke_only": True, "reason": reason}

    memory, seconds = reference.cost(scale, wanted)
    print(
        f"Self-check: running PyTorch FP32 reference on CPU at {size_text(wanted)},"
        f" about {memory:.1f} GiB"
        + (f" and about {seconds:.0f} s" if seconds > 20 else "")
        + " ...",
        flush=True,
    )
    expected = reference.reference_output(args.input.resolve(), scale, x, state_key=state_key)
    diff_l2 = reference.relative_l2(output, expected)
    db = reference.psnr_db(output, expected)
    allowed = reference.limit(wanted)
    check: dict[str, Any] = {
        "passed": bool(np.isfinite(output).all()) and (diff_l2 <= allowed),
        "compared": True,
        "relative_l2": round(diff_l2, 6),
        "psnr_db": round(db, 2),
        "limit": round(allowed, 6),
        "size": size_text(wanted),
    }
    if not check["passed"]:
        check["failure"] = (
            f"the engine differs from the PyTorch FP32 model by {diff_l2:.5f} (relative L2,"
            f" {db:.2f} dB PSNR), above the limit {allowed:.5f} at {size_text(wanted)}."
        )
        return check
    print(
        f"Self-check: passed, relative L2 {diff_l2:.5f} ({db:.2f} dB PSNR vs FP32;"
        f" limit {allowed:.5f} at {size_text(wanted)})"
    )
    return check


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flashrelay-convert",
        usage="flashrelay-convert <input> [--size WxH] [--precision auto|fp16|bf16] [options]",
        description=DESCRIPTION,
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,
        allow_abbrev=False,
    )
    parser.add_argument("input", type=Path, metavar="<input>", help=argparse.SUPPRESS)
    what = parser.add_argument_group("what to write (neither: both)")
    what.add_argument("-onnx", "--onnx", action="store_true", help="write the TensorRT-only ONNX")
    what.add_argument("-engine", "--engine", action="store_true", help="build the self-contained TensorRT engine")

    sizes = parser.add_argument_group("size and precision")
    sizes.add_argument(
        "-size", "--size", type=parse_size, default=STATIC_SIZE, metavar="WxH",
        help=f"fixed input size, multiples of {ALIGNMENT} >= {MIN_SIDE} (default: 576x576)",
    )
    sizes.add_argument(
        "-precision", "--precision", choices=("auto", "fp16", "bf16"), default="auto",
        help="residual trunk precision: auto (default), fp16, or bf16",
    )
    sizes.add_argument(
        "-backend", "--backend", choices=("auto", "static", "any"), default="auto",
        help="plugin backend: auto (default), static (576x576 FP16), or any (multi-arch SM 8.0-12.0+)",
    )

    model = parser.add_argument_group("model")
    model.add_argument(
        "-state-key", "--state-key", metavar="KEY",
        help="the entry of a .pth file that holds the weights",
    )

    other = parser.add_argument_group("output and checks")
    other.add_argument("-out", "--out", type=Path, metavar="FOLDER", help="folder to write into (default: input's folder)")
    other.add_argument("-test", "--test", type=Path, metavar="IMAGE", help="upscale IMAGE with the new engine and print its time per image")
    other.add_argument("-no-verify", "--no-verify", action="store_true", help="skip the check after the build")
    other.add_argument("-overwrite", "--overwrite", action="store_true", help="replace existing outputs from this run")
    other.add_argument("-gpu", "--gpu", type=int, default=0, metavar="INDEX", help="NVIDIA GPU index (default 0)")
    other.add_argument("-plugin-lib", "--plugin-lib", type=Path, metavar="LIB", help="override the bundled CUDA plugin library (.dll/.so)")
    other.add_argument("-verbose", "--verbose", action="store_true", help="show TensorRT warnings and information")
    other.add_argument("-h", "-help", "--help", action="help", help="print this help and exit")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    try:
        convert(parser, args)
    except UserError as error:
        sys.exit(f"flashrelay-convert: {error}")


def _check_existing(paths: list[Path], overwrite: bool) -> None:
    if overwrite:
        return
    present = [p for p in paths if p.exists()]
    if present:
        listed = ", ".join(p.name for p in present)
        raise UserError(f"Output already exists ({listed}); pass --overwrite to replace.")


def convert(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    suffix = args.input.suffix.lower()
    if suffix not in (*CHECKPOINTS, ".onnx"):
        parser.error(f"{args.input.name}: the input must be .safetensors, .pth or .onnx")
    if not args.input.is_file():
        parser.error(f"{args.input} does not exist")
    from_onnx = suffix == ".onnx"
    if from_onnx and args.onnx:
        parser.error("from an .onnx file only an engine can be built")
    write_onnx = (not from_onnx) and (args.onnx or not args.engine)
    write_engine = args.engine or not args.onnx
    if (args.test or args.no_verify) and not write_engine:
        parser.error("--test and --no-verify apply to an engine build")
    if from_onnx and args.state_key:
        parser.error("--state-key applies only to a checkpoint input")
    if from_onnx and (args.precision != "auto" or args.backend != "auto"):
        parser.error("--precision and --backend apply only to a checkpoint input (the .onnx already fixes both)")
    try:
        check_indexing("--size", args.size)
    except ValueError as err:
        parser.error(str(err))

    out_dir = (args.out or args.input.parent).resolve()
    if out_dir.exists() and not out_dir.is_dir():
        raise UserError(f"--out target {out_dir} is not a directory.")

    if args.test is not None and not args.test.is_file():
        raise UserError(f"Test image not found: {args.test}")

    trt_version = ""
    gpu_label = ""
    gpu_cap = (0, 0)
    if write_engine:
        import tensorrt as trt

        trt_version = str(trt.__version__)
        gpus = gpu_names()
        if not gpus:
            raise UserError("No NVIDIA GPU is usable; install or update the NVIDIA driver.")
        if args.gpu < 0 or args.gpu >= len(gpus):
            listed = ", ".join(f"{i}: {n}" for i, n in enumerate(gpus))
            raise UserError(f"--gpu {args.gpu} is out of range (available: {listed}).")
        gpu_label = gpu_name(args.gpu)
        gpu_cap = gpu_capability(args.gpu)

    onnx_bytes: bytes | None = None
    manifest: dict[str, Any]
    state_key_used: str | None = None

    if from_onnx:
        onnx_bytes = args.input.read_bytes()
        manifest = read_manifest(onnx_bytes)
        spec = manifest["specialization"]
        family = family_from_manifest(manifest)
        scale = int(spec["scale"])
        args.size = (int(spec["height"]), int(spec["width"]))
        base_name = model_name(args.input.stem)
        print(f"Model: {family} {scale}x ({args.input.name})")
    else:
        state, state_key_used = read_state(args.input, args.state_key)
        family, scale = detect_family(state)
        base_name = args.input.stem
        key_note = f", key {state_key_used!r}" if state_key_used else ""
        print(f"Model: {family} {scale}x ({args.input.name}{key_note})")

    if args.test is not None:
        pixels, _ = read_image(args.test)
        img_sz = pixels.shape[:2]
        if img_sz != args.size:
            raise UserError(
                f"{args.test.name} is {size_text(img_sz)}, but the fixed engine takes only"
                f" {size_text(args.size)} (resize/crop the image to {size_text(args.size)},"
                f" or build with --size {size_text((img_sz[0], img_sz[1]))})."
            )

    shape_tag = size_text(args.size)
    onnx_path = out_dir / output_name(base_name, shape_tag, ".onnx")
    engine_stem = output_name(base_name, shape_tag, f"_trt{trt_version}")
    engine_path = out_dir / f"{engine_stem}.engine"
    failed_path = out_dir / f"{engine_stem}.engine.failed"
    sidecar_path = out_dir / f"{engine_stem}.json"
    test_out_path = out_dir / f"{engine_stem}_{args.test.stem}.png" if args.test else None

    planned: list[Path] = []
    if write_onnx:
        planned.append(onnx_path)
    if write_engine:
        planned.extend((engine_path, failed_path, sidecar_path))
        if test_out_path is not None:
            planned.append(test_out_path)
    _check_existing(planned, args.overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not from_onnx:
        eff_backend = args.backend
        if (
            eff_backend == "auto"
            and write_engine
            and family == "flashrelay_details"
            and args.plugin_lib is None
            and gpu_cap < (12, 0)
        ):
            # Static flashrelay_details_trt_plugins targets SM 12.0+; automatically route
            # SM 8.0-8.9 GPUs (Ampere / Ada) to the multi-arch flashrelay_any plugin library.
            eff_backend = "any"
        print(f"Exporting ONNX ({shape_tag}) ...", flush=True)
        onnx_bytes, manifest = export_onnx(
            args.input,
            scale=scale,
            size=args.size,
            state_key=args.state_key,
            precision=args.precision,
            backend=eff_backend,
        )
        resolved_prec = manifest["specialization"].get("precision", "fp16")
        resolved_pf = plugin_family_from_manifest(manifest)
        if resolved_pf == "flashrelay_any":
            print(f"Backend: {resolved_pf} ({manifest['backend_revision']}, trunk precision: {resolved_prec})", flush=True)
        if write_onnx:
            onnx_path.write_bytes(onnx_bytes)
            print(f"ONNX: {onnx_path} ({len(onnx_bytes) / 1e6:.2f} MB)")

    if not write_engine:
        return

    assert onnx_bytes is not None
    print(f"Building TensorRT {trt_version} engine on GPU {args.gpu} ({gpu_label}) ...", flush=True)
    engine_bytes = build_engine(
        onnx_bytes,
        manifest,
        args.gpu,
        None,
        verbose=args.verbose,
        plugin_lib=args.plugin_lib,
    )

    fd, tmp_name = tempfile.mkstemp(dir=out_dir, prefix=f".{engine_stem}.", suffix=".engine.unchecked")
    staged_path = Path(tmp_name)
    staged_sidecar_path: Path | None = None
    try:
        with open(fd, "wb") as handle:
            handle.write(engine_bytes)

        check_record: dict[str, Any] | None = None
        if not from_onnx and not args.no_verify:
            check_record = self_check(staged_path, args, scale, state_key_used)
            if not check_record["passed"]:
                staged_path.replace(failed_path)
                raise UserError(
                    f"Self-check failed: {check_record['failure']}\n"
                    f"Engine kept for inspection as {failed_path}."
                )

        sidecar = sidecar_contents(manifest, trt_version, gpu_label, check_record)
        sidecar_text = json.dumps(sidecar, indent=2) + "\n"
        sfd, stmp = tempfile.mkstemp(dir=out_dir, prefix=f".{engine_stem}.", suffix=".json.tmp")
        staged_sidecar_path = Path(stmp)
        with open(sfd, "w", encoding="utf-8") as shandle:
            shandle.write(sidecar_text)

        staged_path.replace(engine_path)
        staged_sidecar_path.replace(sidecar_path)
    except BaseException:
        if staged_path.exists():
            staged_path.unlink(missing_ok=True)
        if staged_sidecar_path is not None and staged_sidecar_path.exists():
            staged_sidecar_path.unlink(missing_ok=True)
        raise

    failed_path.unlink(missing_ok=True)
    print(f"Engine: {engine_path} ({len(engine_bytes) / 1e6:.2f} MB)")
    print(f"Info:   {sidecar_path}")

    if args.test is not None and test_out_path is not None:
        run_child("test", engine_path, args, args.test, test_out_path)
