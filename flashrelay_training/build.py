"""Build FlashRelay Six variable-batch SDPA libraries with the local Python venv. No torch import."""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BuildJob = tuple[str, str, tuple[str, ...]]

ROOT = Path(__file__).resolve().parent
SITE = (
    Path(sys.executable).parent.parent
    / "lib"
    / f"python{sys.version_info.major}.{sys.version_info.minor}"
    / "site-packages"
)
CUDA = Path("/usr/local/cuda-13.4")
TORCH = SITE / "torch/include"
CUTLASS = SITE / "tensorflow/include/external/cutlass_archive/include"
ATTN = Path("ATen/native/transformers/cuda/mem_eff_attention")
OVERLAYS = {
    "fpback": (
        "kernel_backward.h",
        "9ae7ecbdbe550205ccf80e40a821b905a2b9d613bd430f3d21e5d85b4709ee61",
    ),
    "fpfront": (
        "kernel_forward.h",
        "1d6fab90be671a5fa5e90c695c13ad161dd1a49c7f2f5b00503d8bedb7a2f3c3",
    ),
    "bfback": (
        "kernel_backward.h",
        "28e31e45fac5bd3b1889d7c95b216361c5d58dda984f4e5c882a37f0b60696ac",
    ),
    "bffront": (
        "kernel_forward.h",
        "03bc7c3d42b0f17416491ef86028e2556156e752b0398a84b8c4e4e5de569114",
    ),
}
# Library path relative to the loader's ROOT : source, private overlay, defines.
PROD = {
    "fp32_backward.so": ("fp32_backward.cu", "fpback", ()),
    "fp32_forward.so": ("fp32_forward.cu", "fpfront", ()),
    "bf16_backward.so": ("bf16_backward.cu", "bfback", ()),
    "bf16_forward.so": ("bf16_forward.cu", "bffront", ("BF211", "PAD211")),
}
CONTROLS = {
    "fp32_serial.so": ("fp32_backward.cu", "fpback", ("SERIAL_TEST",)),
    "bf16_serial.so": ("bf16_backward.cu", "bfback", ("SERIAL_TEST",)),
    "bf16_unpadded.so": ("bf16_forward.cu", "bffront", ("BF211",)),
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare() -> dict[str, bytes]:
    bases = {
        "torch": SITE / "torch",
        "attention": TORCH / ATTN,
        "cutlass": CUTLASS / "cutlass",
    }
    pins = (ROOT / "headers.sha256").read_text().splitlines()
    for line in pins:
        expected, name = line.split()
        base, rel = name.split("/", 1)
        path = bases[base] / rel
        actual = digest(path)
        if actual != expected:
            raise SystemExit(
                f"header mismatch: {path}: expected {expected}, got {actual}"
            )
    print(f"Verified {len(pins)} Torch/CUTLASS pins")
    headers = {}
    for key, (filename, expected) in OVERLAYS.items():
        # Explicit source and stdout: never patch site-packages or create a reject file.
        out = subprocess.check_output(
            [
                "patch",
                "--silent",
                "--batch",
                "--forward",
                "--fuzz=0",
                "--no-backup-if-mismatch",
                "--reject-file=-",
                "--output=-",
                str(TORCH / ATTN / filename),
                str(ROOT / f"patches/{key}.patch"),
            ]
        )
        actual = hashlib.sha256(out).hexdigest()
        if actual != expected:
            raise SystemExit(
                f"overlay mismatch: {key}: expected {expected}, got {actual}"
            )
        print(f"{key}: {actual}")
        headers[key] = out
    return headers


def identity() -> str:
    nvcc_version = json.loads((CUDA / "version.json").read_text())["cuda_nvcc"][
        "version"
    ]
    if nvcc_version != "13.4.92":
        raise SystemExit(f"expected CUDA nvcc 13.4.92, got {nvcc_version}")
    files = [
        "build.py",
        "headers.sha256",
        *(v[0] for v in PROD.values()),
        *(f"patches/{k}.patch" for k in OVERLAYS),
    ]
    inputs = {name: digest(ROOT / name) for name in files}
    for tool in (
        CUDA / "bin/nvcc",
        CUDA / "bin/ptxas",
        CUDA / "nvvm/bin/cicc",
        Path("/usr/bin/g++"),
    ):
        inputs[str(tool)] = digest(tool)
    inputs["site"] = str(SITE)
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def command(job: BuildJob, overlay: Path, dest: Path) -> list[str]:
    source, key, defines = job
    # FP32 entry points lack explicit visibility; do not hide them.
    host = "-fPIC,-fvisibility=hidden" if key.startswith("bf") else "-fPIC"
    return [
        str(CUDA / "bin/nvcc"),
        "-std=c++20",
        "-O3",
        "-DNDEBUG",
        "-arch=sm_120",
        "--expt-relaxed-constexpr",
        "--extended-lambda",
        "-Xptxas=-v",
        f"-Xcompiler={host}",
        "-shared",
        "-cudart=shared",
        "-Xlinker=-rpath",
        f"-Xlinker={CUDA}/lib64",
        f"-I{overlay / key}",
        f"-I{TORCH}",
        f"-I{CUTLASS}",
        *("-D" + d for d in defines),
        str(ROOT / source),
        "-o",
        str(dest),
    ]


def verify(target: Path, jobs: dict[str, BuildJob], key: str) -> None:
    recorded = json.loads((target / "manifest.json").read_text())
    actual = {name: digest(target / name) for name in jobs}
    if recorded != {"build": key, "libraries": actual}:
        raise SystemExit(
            f"stale or modified library set: {target}; quarantine it before rebuilding"
        )
    print(f"Verified {len(jobs)} libraries: {target}")


def compile_one(job: BuildJob, overlay: Path, dest: Path, temp: Path) -> None:
    args = command(job, overlay, dest)
    print(shlex.join(args), flush=True)
    subprocess.run(
        args,
        cwd=temp,
        check=True,
        stdin=subprocess.DEVNULL,
        env={"PATH": f"{CUDA}/bin:/usr/bin:/bin", "LC_ALL": "C", "TMPDIR": str(temp)},
    )
    exports = {
        "fpback": {"fr6_init", "fr6_backward_windows", "fr6_far_backward"},
        "fpfront": {"fr6_init", "fr6_forward"},
        "bfback": {"fr6_init", "fr6_backward_windows"},
        "bffront": {"fr6_init", "fr6_forward"},
    }
    syms = subprocess.check_output(["nm", "-D", "--defined-only", dest], text=True)
    missing = exports[job[1]] - {
        line.split()[-1] for line in syms.splitlines() if line.strip()
    }
    if missing:
        raise SystemExit(f"{dest} lacks required exports: {sorted(missing)}")


def publish(
    target: Path,
    jobs: dict[str, BuildJob],
    key: str,
    headers: dict[str, bytes],
    base: Path | None = None,
) -> None:
    if target.exists():
        verify(target, jobs, key)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        temp = Path(work)
        overlay, stage = temp / "include", temp / "libs"
        stage.mkdir()
        for variant, data in headers.items():
            path = overlay / variant / ATTN / OVERLAYS[variant][0]
            path.parent.mkdir(parents=True)
            path.write_bytes(data)
        for name, job in jobs.items():
            if base and name in PROD:
                shutil.copyfile(base / name, stage / name)
            else:
                compile_one(job, overlay, stage / name, temp)
        if key != identity():
            raise SystemExit(
                "build inputs changed during compilation; refusing to publish"
            )
        manifest = {
            "build": key,
            "libraries": {name: digest(stage / name) for name in jobs},
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(target)
    verify(target, jobs, key)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dry-run", "build", "verify", "enable"))
    parser.add_argument(
        "--controls",
        action="store_true",
        help="include both serial and unpadded BF16 controls",
    )
    # Accepted for compatibility with existing deployment commands. One build covers all sizes.
    parser.add_argument("--lq", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    headers = prepare()
    key = identity()
    root = ROOT / "build" / key
    prod = root / "prod"
    target = root / "checks" if args.controls else prod
    jobs = PROD | CONTROLS if args.controls else PROD
    if args.action == "dry-run":
        for name, job in jobs.items():
            print(
                shlex.join(
                    command(job, Path("<private-include>"), Path("<stage>") / name)
                )
            )
        print(f"Planned {len(jobs)} libraries: {target}")
    elif args.action in ("verify", "enable"):
        verify(target, jobs, key)
        if args.action == "enable":
            if args.controls:
                verify(prod, PROD, key)
            selected = ROOT / "build/active-windows.json"
            with tempfile.NamedTemporaryFile(dir=selected.parent, delete=False) as f:
                f.write((prod / "manifest.json").read_bytes())
            os.replace(f.name, selected)
            print(f"Enabled for eligible local training: {selected}")
    else:
        publish(prod, PROD, key, headers)
        if args.controls:
            publish(target, jobs, key, headers, prod)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"FlashRelay build failed: {error}") from error
