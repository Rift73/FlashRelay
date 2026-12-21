"""The flashrelay-convert command line."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

from . import UserError, __version__
from .checkpoint import detect, read_state
from .engine import OUTPUT, build_engine, gpu_name, gpu_names, input_name
from .image import read_image
from .onnx_export import export_onnx, read_manifest
from .sizes import (
    ALIGNMENT,
    RANGE_OPTIONS,
    check_indexing,
    check_order,
    padded,
    parse_size,
    size_text,
)

CHECKPOINTS = (".safetensors", ".pth")
FIXED_EXAMPLE = "--size 576x576"
RANGE_EXAMPLE = "--min 256x256 --opt 576x576 --max 1280x720"
CHOOSE = (
    f"type --size WxH for one fixed size (e.g. {FIXED_EXAMPLE}) or --min WxH --opt WxH"
    f" --max WxH for a size range (e.g. {RANGE_EXAMPLE})"
)

DESCRIPTION = """\
Convert a FlashRelay image super-resolution model for NVIDIA TensorRT: into a
TensorRT-only ONNX file (--onnx), into a self-contained TensorRT engine with
FlashRelay's CUDA kernels embedded (--engine), or into both (default).

The ONNX holds FlashRelay's TensorRT plugin nodes: only this tool's engine build
can read it. Precision is mixed: FP16 Tensor Core trunk with FP32 I/O.

<input> is a checkpoint (.safetensors or .pth) or an .onnx file written by this tool;
from an .onnx file only an engine is built."""

EPILOG = f"""\
sizes (required; there is no default):
  Sizes are written WIDTHxHEIGHT in pixels, both multiples of {ALIGNMENT}.
  From a checkpoint, give one of:
    --size WxH                       one fixed input size ({FIXED_EXAMPLE})
    --min WxH --opt WxH --max WxH    a dynamic ONNX and a range engine tuned for --opt
                                     ({RANGE_EXAMPLE})
  From an .onnx file:
    a fixed ONNX carries its size (omit --size, or pass the same size)
    a dynamic ONNX requires --min WxH --opt WxH --max WxH
  Rules: --min <= --opt <= --max in width and height; the largest size must satisfy
  32-bit kernel indexing (448 x (W/2) x (H/2) < 2^31).

check:
  After building an engine from a checkpoint, the engine is loaded in a fresh process
  (without external plugin files), run on a seeded test image (including CUDA graph
  replay), and compared against the PyTorch FP32 model on CPU when free RAM and time
  budget allow (otherwise a finite-output smoke test runs and is recorded in the
  .json sidecar). A failed check leaves the file as <name>.engine.failed.
  Pass --no-verify to skip the check.

examples:
  flashrelay-convert model.safetensors --size 576x576
  flashrelay-convert model.safetensors --size 576x576 --test photo.png
  flashrelay-convert net_g_ema.pth --min 256x256 --opt 576x576 --max 1280x720
  flashrelay-convert model_dynamic.onnx {RANGE_EXAMPLE}"""


def output_name(model: str, shape: str, extension: str) -> str:
    return f"{model}_{shape}{extension}"


def model_name(onnx_stem: str) -> str:
    return re.sub(r"_(dynamic|\d+x\d+)$", "", onnx_stem)


def run_child(
    mode: str, engine: Path, args: argparse.Namespace, source: Path, target: Path, *, raise_on_error: bool = False
) -> None:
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
        stdin=subprocess.DEVNULL,
        check=False,
    )
    if done.returncode:
        if raise_on_error:
            raise RuntimeError(f"engine runner exited with status {done.returncode}")
        sys.exit(done.returncode)


def sidecar_contents(
    manifest: dict[str, Any],
    profile: tuple[tuple[int, int], ...] | None,
    tensorrt_version: str,
    gpu: str,
    check: dict[str, Any] | None,
) -> dict[str, Any]:
    spec = manifest["specialization"]
    if profile is None:
        sizes: dict[str, Any] = {"size": size_text((spec["height"], spec["width"]))}
    else:
        sizes = {name: size_text(sz) for name, sz in zip(("min", "opt", "max"), profile)}
    return {
        "tool": f"flashrelay-convert {__version__}",
        "model": "flashrelay",
        "arch_version": int(spec.get("arch_version", 1)),
        "scale": spec["scale"],
        "plugins": "embedded (requires IRuntime::setEngineHostCodeAllowed(true) / runtime.engine_host_code_allowed = True)",
        "input": {
            "name": input_name(spec),
            "layout": "NCHW, batch 1, RGB",
            "type": "float32",
            "values": "0 to 1",
            **sizes,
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
    profile: tuple[tuple[int, int], ...] | None,
    scale: int,
    state_key: str | None,
    slow_gains_folded: bool,
    wn_folded: bool,
    arch_version: int = 1,
) -> dict[str, Any]:
    import numpy as np

    from . import reference

    wanted = args.size if profile is None else profile[1]
    free = reference.free_gib()

    def acceptable(candidate: tuple[int, int]) -> bool:
        memory, seconds = reference.cost(scale, candidate)
        return reference.fits(memory, free) and (
            profile is None or seconds <= reference.RANGE_SECONDS
        )

    smallest = wanted if profile is None else profile[0]
    size = reference.check_size(wanted, smallest, acceptable)
    x = reference.check_input(size or wanted)
    with tempfile.TemporaryDirectory(prefix="flashrelay-convert-") as temporary:
        source, result = Path(temporary, "x.npy"), Path(temporary, "y.npy")
        np.save(source, x)
        try:
            run_child("check", engine, args, source, result, raise_on_error=True)
        except RuntimeError as error:
            return {"passed": False, "compared": False, "failure": str(error)}
        output = np.load(result)

    if size is None:
        memory, seconds = reference.cost(scale, smallest)
        reason = (
            f"the model on CPU would need about {memory:.1f} GiB"
            + ("" if profile is None else f" and {seconds:.0f} s")
            + f" at {size_text(smallest)}, and {free:.1f} GiB of memory is free"
        )
        if not bool(np.isfinite(output).all()):
            return {"passed": False, "compared": False, "failure": "the engine's output is not finite."}
        print(
            f"Self-check: numerical comparison skipped ({reason}); finite-output smoke test passed."
        )
        return {"passed": True, "compared": False, "smoke_only": True, "reason": reason}

    memory, seconds = reference.cost(scale, size)
    if size != wanted:
        print(
            f"Self-check: at {size_text(size)}, the largest size up to --opt whose CPU"
            f" reference fits in free memory ({free:.1f} GiB) and takes at most"
            f" about {reference.RANGE_SECONDS} s"
        )
    print(
        f"Self-check: running PyTorch FP32 reference on CPU at {size_text(size)},"
        f" about {memory:.1f} GiB"
        + (f" and about {seconds:.0f} s" if seconds > 20 else "")
        + " ...",
        flush=True,
    )
    expected = reference.reference_output(
        args.input.resolve(),
        scale,
        x,
        state_key=state_key,
        slow_gains_folded=slow_gains_folded,
        wn_folded=wn_folded,
        arch_version=arch_version,
        legacy_fold_state=args.legacy_fold_state,
    )
    diff_l2 = reference.relative_l2(output, expected)
    db = reference.psnr_db(output, expected)
    allowed = reference.limit(size)
    check: dict[str, Any] = {
        "passed": bool(np.isfinite(output).all()) and (diff_l2 <= allowed),
        "compared": True,
        "relative_l2": round(diff_l2, 6),
        "psnr_db": round(db, 2),
        "limit": round(allowed, 6),
        "size": size_text(size),
    }
    if not check["passed"]:
        check["failure"] = (
            f"the engine differs from the PyTorch FP32 model by {diff_l2:.5f} (relative L2,"
            f" {db:.2f} dB PSNR), above the limit {allowed:.5f} at {size_text(size)}."
        )
        return check
    print(
        f"Self-check: passed, relative L2 {diff_l2:.5f} ({db:.2f} dB PSNR vs FP32;"
        f" limit {allowed:.5f} at {size_text(size)})"
    )
    return check


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flashrelay-convert",
        usage="flashrelay-convert <input> (--size WxH | --min WxH --opt WxH --max WxH) [options]",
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

    sizes = parser.add_argument_group("size (required, see 'sizes' below)")
    sizes.add_argument("-size", "--size", type=parse_size, metavar="WxH", help="one fixed input size")
    for option, label in zip(RANGE_OPTIONS, ("smallest", "optimal", "largest")):
        sizes.add_argument(
            option[1:], option, type=parse_size, metavar="WxH",
            help=f"the {label} size of a size range",
        )

    model = parser.add_argument_group("model")
    model.add_argument(
        "-state-key", "--state-key", metavar="KEY",
        help="the entry of a .pth file that holds the weights",
    )
    model.add_argument(
        "-legacy-fold-state", "--legacy-fold-state",
        choices=("auto", "raw", "slow_gains", "weight_norms", "fully_folded"),
        default=None,
        help="explicit fold state for unmarked legacy checkpoints (auto, raw, slow_gains, weight_norms, fully_folded)",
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
    if from_onnx and args.legacy_fold_state is not None:
        parser.error("--legacy-fold-state applies only to a checkpoint input")

    values = (args.min, args.opt, args.max)
    given = [option for option, value in zip(RANGE_OPTIONS, values) if value]
    if args.size and given:
        parser.error(f"--size and {given[0]} exclude each other: {CHOOSE}")
    if given and len(given) < len(RANGE_OPTIONS):
        missing = " and ".join(o for o in RANGE_OPTIONS if o not in given)
        parser.error(f"a size range needs all of --min, --opt and --max; {missing} missing (e.g. {RANGE_EXAMPLE})")
    profile: tuple[tuple[int, int], ...] | None = values if given else None
    if profile is not None:
        try:
            check_order(profile)
        except ValueError as error:
            parser.error(str(error))

    out_dir = (args.out or args.input.parent).resolve()
    if out_dir.exists() and not out_dir.is_dir():
        raise UserError(f"--out target {out_dir} is not a directory.")

    if args.test is not None and not args.test.is_file():
        raise UserError(f"Test image not found: {args.test}")

    trt_version = ""
    gpu_label = ""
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

    onnx_bytes: bytes | None = None
    manifest: dict[str, Any]
    state_key_used: str | None = None
    slow_gains_folded = False
    wn_folded = False
    arch_version = 1

    if from_onnx:
        onnx_bytes = args.input.read_bytes()
        manifest = read_manifest(onnx_bytes)
        spec = manifest["specialization"]
        scale = int(spec["scale"])
        dynamic = bool(spec.get("dynamic", False))
        if dynamic:
            if args.size is not None or profile is None:
                parser.error(f"a dynamic ONNX needs --min WxH --opt WxH --max WxH (e.g. {RANGE_EXAMPLE})")
            try:
                check_indexing("--max", profile[2])
            except ValueError as error:
                parser.error(str(error))
        else:
            fixed_size = (int(spec["height"]), int(spec["width"]))
            if profile is not None:
                parser.error(f"this ONNX is fixed to {size_text(fixed_size)}; do not pass --min/--opt/--max")
            if args.size is not None and args.size != fixed_size:
                parser.error(f"this ONNX is fixed to {size_text(fixed_size)}, not {size_text(args.size)}")
            try:
                check_indexing("--size", fixed_size)
            except ValueError as error:
                parser.error(str(error))
            args.size = fixed_size
        base_name = model_name(args.input.stem)
    else:
        if args.size is None and profile is None:
            parser.error(f"a size is required: {CHOOSE}")
        largest = args.size if args.size is not None else profile[2]
        assert largest is not None
        try:
            check_indexing("--size" if args.size is not None else "--max", largest)
        except ValueError as error:
            parser.error(str(error))
        state, state_key_used = read_state(args.input, args.state_key)
        scale, slow_gains_folded, wn_folded, arch_version = detect(
            state, legacy_fold_state=args.legacy_fold_state
        )
        base_name = args.input.stem
        key_note = f", key {state_key_used!r}" if state_key_used else ""
        if slow_gains_folded and wn_folded:
            fold_note = ", folded"
        elif slow_gains_folded:
            fold_note = ", slow-gains folded"
        elif wn_folded:
            fold_note = ", weight-norms folded"
        else:
            fold_note = ""
        legacy_note = ", legacy" if arch_version < 3 else ""
        print(f"Model: FlashRelay {scale}x ({args.input.name}{key_note}{fold_note}{legacy_note})")

    if args.test is not None:
        pixels, _ = read_image(args.test)
        img_sz = pixels.shape[:2]
        is_fixed_profile = profile is None or profile[0] == profile[2]
        if is_fixed_profile:
            fixed_target = args.size if profile is None else profile[0]
            assert fixed_target is not None
            if img_sz != fixed_target:
                raise UserError(
                    f"{args.test.name} is {size_text(img_sz)}, but the fixed engine takes only"
                    f" {size_text(fixed_target)} (resize/crop the image or build a range engine)."
                )
        else:
            pad_sz = padded(img_sz)
            if not all(a <= b <= c for a, b, c in zip(profile[0], pad_sz, profile[2], strict=True)):
                raise UserError(
                    f"{args.test.name} is {size_text(img_sz)} (padded to {size_text(pad_sz)}),"
                    f" outside --min {size_text(profile[0])} to --max {size_text(profile[2])}."
                )

    onnx_shape = "dynamic" if profile is not None else size_text(args.size)
    engine_shape = (
        f"{size_text(profile[0])}-{size_text(profile[1])}-{size_text(profile[2])}"
        if profile is not None
        else size_text(args.size)
    )
    onnx_path = out_dir / output_name(base_name, onnx_shape, ".onnx")
    engine_stem = output_name(base_name, engine_shape, f"_trt{trt_version}")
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
        print(f"Exporting ONNX ({onnx_shape}) ...", flush=True)
        onnx_bytes, manifest = export_onnx(
            args.input,
            scale=scale,
            size=None if profile is not None else args.size,
            state_key=args.state_key,
            slow_gains_folded=slow_gains_folded,
            wn_folded=wn_folded,
            arch_version=arch_version,
            legacy_fold_state=args.legacy_fold_state,
        )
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
        profile,
        verbose=args.verbose,
        plugin_lib=args.plugin_lib,
    )

    # Stage engine and sidecar before promoting so an existing working engine/sidecar pair is never torn.
    fd, tmp_name = tempfile.mkstemp(dir=out_dir, prefix=f".{engine_stem}.", suffix=".engine.unchecked")
    staged_path = Path(tmp_name)
    staged_sidecar_path: Path | None = None
    try:
        with open(fd, "wb") as handle:
            handle.write(engine_bytes)

        check_record: dict[str, Any] | None = None
        if not from_onnx and not args.no_verify:
            check_record = self_check(
                staged_path,
                args,
                profile,
                scale,
                state_key_used,
                slow_gains_folded,
                wn_folded,
                arch_version=arch_version,
            )
            if not check_record["passed"]:
                staged_path.replace(failed_path)
                raise UserError(
                    f"Self-check failed: {check_record['failure']}\n"
                    f"Engine kept for inspection as {failed_path}."
                )

        sidecar = sidecar_contents(manifest, profile, trt_version, gpu_label, check_record)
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
