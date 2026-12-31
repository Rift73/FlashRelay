"""Build the multi-arch, arbitrary-size, BF16/FP16 FlashRelay W8 TensorRT IPluginV3 library."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "details"))
from build_plugins import audit_binary, find_cuobjdump, find_nvcc, find_trt_include  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build multi-arch arbitrary-size BF16/FP16 FlashRelay TensorRT IPluginV3 library"
    )
    ap.add_argument("--trt-include", default=None, help="Directory containing NvInferRuntime.h / NvInferRuntimePlugin.h")
    ap.add_argument("--nvcc", default=None, help="Path to nvcc")
    ap.add_argument("--arches", default="80,86,89,120", help="Comma-separated SM targets (default: 80,86,89,120)")
    ap.add_argument("--no-ptx", action="store_true", help="Omit PTX fallback for highest arch")
    ap.add_argument("--out", default=None, help="Output .dll / .so path")
    ap.add_argument("--jobs", type=int, default=4, help="Accepted for CLI compatibility with top-level build_plugins.py")
    ap.add_argument("--audit", action="store_true", help="Run cuobjdump zero-spill & zero .local audit")
    args = ap.parse_args()

    src_dir = Path(__file__).resolve().parent
    bin_dir = src_dir.parent.parent / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    is_win = platform.system() == "Windows"
    out_path = (
        Path(args.out)
        if args.out
        else bin_dir / ("flashrelay_any_trt_plugins.dll" if is_win else "libflashrelay_any_trt_plugins.so")
    )

    nvcc = find_nvcc(args.nvcc)
    trt_inc = find_trt_include(args.trt_include)
    arches = [a.strip() for a in args.arches.split(",") if a.strip()]

    gencodes: list[str] = []
    if len(arches) == 1 and args.no_ptx:
        gencodes = [f"-arch=sm_{arches[0]}"]
    else:
        for sm in arches:
            gencodes += ["-gencode", f"arch=compute_{sm},code=sm_{sm}"]
        if not args.no_ptx and arches:
            top = arches[-1]
            gencodes += ["-gencode", f"arch=compute_{top},code=compute_{top}"]

    t0 = time.time()
    print(
        f"[BUILD] Platform={platform.system()} | nvcc={nvcc} | SMs={','.join(arches)}{'+PTX' if not args.no_ptx else ''}",
        flush=True,
    )
    src = src_dir / "flashrelay_any_v3.cu"
    with tempfile.TemporaryDirectory(prefix="flashrelay_any_build_") as tmp:
        tmp_dir = Path(tmp)
        staged_out = tmp_dir / out_path.name
        cmd = [nvcc, "-std=c++17", "-O3", *gencodes, "-shared", "--cudart=static"]
        if is_win:
            cmd += ["-DNOMINMAX", "-Xcompiler", "/MD,/EHsc,/O2,/utf-8"]
        else:
            cmd += ["-Xcompiler=-fPIC,-fvisibility=hidden", "-Xlinker=-z,defs", "-Xlinker=-s", "-Xlinker=--build-id=none"]
            ver_map = src_dir / "local.map"
            if ver_map.is_file():
                cmd += [f"-Xlinker=--version-script={ver_map}"]
        cmd += [f"-I{src_dir}", f"-I{trt_inc}", str(src), "-o", str(staged_out)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"nvcc failed on flashrelay_any_v3.cu:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        print(f"  [OK] flashrelay_any_v3.cu -> {staged_out.name}", flush=True)

        if args.audit:
            cuobjdump = find_cuobjdump(nvcc)
            if not cuobjdump:
                raise FileNotFoundError("cuobjdump not found for --audit")
            audit_binary(staged_out, cuobjdump, expected_arches=arches, expect_ptx=not args.no_ptx)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(staged_out, out_path)

    print(f"[DONE] Built {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
