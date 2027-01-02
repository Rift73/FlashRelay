"""Build the multi-arch, arbitrary-size, BF16/FP16 FlashRelay W8 TensorRT IPluginV3 library.

Splits fast-math compute kernels (`any_fast_kernels.cu`, compiled with `--use_fast_math`)
from strict-IEEE pixel/reduction/reconstruction/registry code (`flashrelay_any_v3.cu`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "details"))
from build_plugins import audit_binary, find_cuobjdump, find_nvcc, find_trt_include  # noqa: E402

SOURCES = (
    ("any_fast_kernels.cu", True),
    ("any_strict_kernels.cu", False),
    ("flashrelay_any_v3.cu", False),
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build multi-arch arbitrary-size BF16/FP16 FlashRelay TensorRT IPluginV3 library"
    )
    ap.add_argument("--trt-include", default=None, help="Directory containing NvInferRuntime.h / NvInferRuntimePlugin.h")
    ap.add_argument("--nvcc", default=None, help="Path to nvcc")
    ap.add_argument("--arches", default="80,86,89,120", help="Comma-separated SM targets (default: 80,86,89,120)")
    ap.add_argument("--no-ptx", action="store_true", help="Omit PTX fallback for highest arch")
    ap.add_argument("--out", default=None, help="Output .dll / .so path")
    ap.add_argument("--jobs", type=int, default=4, help="Parallel nvcc compilation workers")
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

    # Always emit explicit -gencode flags (note: `-arch=sm_XX` implicitly includes PTX in nvcc!).
    gencodes: list[str] = []
    for sm in arches:
        gencodes += ["-gencode", f"arch=compute_{sm},code=sm_{sm}"]
    if not args.no_ptx and arches:
        # Emit both baseline PTX (for intervening major archs like SM 9.x) and top-arch PTX.
        top = arches[-1]
        if len(arches) > 1 and "80" in arches and top != "80":
            gencodes += ["-gencode", "arch=compute_80,code=compute_80"]
        gencodes += ["-gencode", f"arch=compute_{top},code=compute_{top}"]

    t0 = time.time()
    print(
        f"[BUILD] Platform={platform.system()} | nvcc={nvcc} | SMs={','.join(arches)}{'+PTX' if not args.no_ptx else ''}",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="flashrelay_any_build_") as tmp:
        tmp_dir = Path(tmp)
        obj_ext = ".obj" if is_win else ".o"
        objs: dict[str, Path] = {}

        def compile_one(cu_name: str, fast_math: bool) -> tuple[str, Path]:
            src = src_dir / cu_name
            obj = tmp_dir / (Path(cu_name).stem + obj_ext)
            cmd = [nvcc, "-std=c++17", "-O3", *gencodes]
            if fast_math:
                cmd += ["--use_fast_math"]
            if is_win:
                cmd += ["-DNOMINMAX", "-Xcompiler", "/MD,/EHsc,/O2,/utf-8"]
            else:
                cmd += ["-Xcompiler=-fPIC,-fvisibility=hidden"]
            cmd += [f"-I{src_dir}", f"-I{trt_inc}", "-c", str(src), "-o", str(obj)]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(
                    f"nvcc failed on {cu_name}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                )
            return cu_name, obj

        with ThreadPoolExecutor(max_workers=max(1, min(args.jobs, len(SOURCES)))) as pool:
            futs = [pool.submit(compile_one, cu, fm) for cu, fm in SOURCES]
            for fut in as_completed(futs):
                cu_name, obj = fut.result()
                objs[cu_name] = obj
                fm_tag = "fast_math" if dict(SOURCES)[cu_name] else "strict"
                print(f"  [OK] {cu_name:24s} ({fm_tag:9s}) -> {obj.name}", flush=True)

        ordered_objs = [objs[cu] for cu, _ in SOURCES]
        staged_out = tmp_dir / out_path.name
        link_cmd = [nvcc, *gencodes, "-shared", "--cudart=static"]
        if is_win:
            link_cmd += ["-Xcompiler", "/MD"]
        else:
            link_cmd += ["-Xlinker=-z,defs", "-Xlinker=-s", "-Xlinker=--build-id=none"]
            ver_map = src_dir / "local.map"
            if ver_map.is_file():
                link_cmd += [f"-Xlinker=--version-script={ver_map}"]
        link_cmd += [str(o) for o in ordered_objs] + ["-o", str(staged_out)]
        res = subprocess.run(link_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"nvcc link failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )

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
