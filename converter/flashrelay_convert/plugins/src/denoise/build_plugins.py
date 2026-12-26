"""Cross-platform builder and multi-SM zero-spill auditor for the unified FlashRelay TensorRT plugin library.

Compiles all FlashRelay pure-CUDA IPluginV3 plugins into ONE self-contained
library with static CUDA runtime (`--cudart static`) and zero link-time dependency
on `nvinfer` (header-only IPluginV3 ABI):
  - Windows: `../bin/flashrelay_trt_plugins.dll`
  - Linux  : `../bin/libflashrelay_trt_plugins.so`

Note: `fr_contour.cu` is intentionally compiled WITHOUT `--use_fast_math` to preserve
exact `erff`, `tanhf`, and FP32 opponent-chroma transport precision.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time

SOURCES = (
    "fr_attn_far_w32.cu",
    "fr_attn_near_w8.cu",
    "fr_attn_near_w8_late.cu",
    "fr_bifocal_attn.cu",
    "fr_chart_bridge.cu",
    "fr_contour.cu",
    "fr_fused_ffn.cu",
    "fr_multitap_readout.cu",
    "fr_norm_gemm.cu",
    "fr_norm_gemm_late.cu",
    "fr_phase_crossing.cu",
    "fr_plugin_registry.cu",
    "fr_regional_atd.cu",
    "fr_reverse_proj.cu",
    "fr_rms_condition.cu",
    "fr_smooth_query.cu",
    "fr_spatial_ffn.cu",
    "fr_stem_pack.cu",
    "fr_tile_routed_attn.cu",
    "fr_transformer_block.cu",
)

NO_FAST_MATH_SOURCES = frozenset({"fr_contour.cu"})


def _cuda_version_key(path: Path) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", path.name)]
    return tuple(nums) if nums else (0,)


def find_nvcc(explicit: str | None) -> str:
    if explicit:
        return explicit
    if platform.system() == "Windows":
        base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if base.exists():
            versions = sorted(base.glob("v*"), key=_cuda_version_key, reverse=True)
            for v in versions:
                cand = v / "bin" / "nvcc.exe"
                if cand.exists():
                    return str(cand)
        found = shutil.which("nvcc")
        if found:
            return found
    else:
        for cand in ("/usr/local/cuda/bin/nvcc", "/usr/bin/nvcc"):
            if Path(cand).exists():
                return cand
        found = shutil.which("nvcc")
        if found:
            return found
    raise FileNotFoundError("nvcc not found; pass --nvcc or add CUDA bin to PATH.")


def find_cuobjdump(nvcc_path: str) -> str | None:
    p = Path(nvcc_path).with_name("cuobjdump.exe" if platform.system() == "Windows" else "cuobjdump")
    if p.exists():
        return str(p)
    return shutil.which("cuobjdump")


def find_trt_include(explicit: str | None) -> str:
    if explicit:
        p = Path(explicit)
        if (p / "NvInfer.h").exists():
            return str(p)
        raise FileNotFoundError(f"NvInfer.h not found in {explicit}")
    for key in ("TENSORRT_INCLUDE_DIR", "TRT_INCLUDE_DIR"):
        val = os.environ.get(key)
        if val and (Path(val) / "NvInfer.h").exists():
            return val
    for root in (
        Path("/usr/include"),
        Path("/usr/include/x86_64-linux-gnu"),
        Path("/usr/local/include"),
        Path("/usr/local/tensorrt/include"),
    ):
        if (root / "NvInfer.h").exists():
            return str(root)
    raise FileNotFoundError("NvInfer.h not found; pass --trt-include or set TENSORRT_INCLUDE_DIR.")


def audit_binary(
    binary: Path,
    cuobjdump: str,
    expected_arches: list[str] | None = None,
    expect_ptx: bool = False,
) -> None:
    print(f"\n[AUDIT] {binary.name} ({binary.stat().st_size / 1e6:.2f} MB) ...", flush=True)
    res = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(binary)], text=True)
    entries = [line.strip() for line in res.splitlines() if "REG:" in line]
    if not entries:
        raise RuntimeError(f"Audit failed: no CUDA kernel resource entries found in {binary.name}!")
    if expected_arches:
        elf_list = subprocess.check_output([cuobjdump, "--list-elf", str(binary)], text=True)
        missing = [sm for sm in expected_arches if f"sm_{sm}" not in elf_list]
        if missing:
            raise RuntimeError(f"Audit failed: missing requested SM cubins {missing} in {binary.name}!")
    ptx_local = 0
    if expect_ptx:
        ptx_list = subprocess.check_output([cuobjdump, "--list-ptx", str(binary)], text=True)
        if ".ptx" not in ptx_list:
            raise RuntimeError(f"Audit failed: missing embedded PTX fallback in {binary.name}!")
        ptx_dump = subprocess.check_output([cuobjdump, "--dump-ptx", str(binary)], text=True)
        ptx_local = len(re.findall(r"^\s*\.local\b", ptx_dump, flags=re.MULTILINE))
    spills = [e for e in entries if ("STACK:0 " not in e or "LOCAL:0 " not in e)]
    sass = subprocess.check_output([cuobjdump, "-sass", str(binary)], text=True)
    ldlstl = re.findall(r"\b(?:LDL|STL)(?:\.[A-Z0-9]+)*\b", sass)
    print(
        f"[AUDIT] entries={len(entries)} | spills={len(spills)} | ldl_stl={len(ldlstl)} | ptx_local={ptx_local}",
        flush=True,
    )
    if spills:
        for s in spills[:20]:
            print(f"  SPILL: {s}", flush=True)
        raise RuntimeError(f"Audit failed: {len(spills)} spilled kernel entries found!")
    if ldlstl:
        raise RuntimeError(f"Audit failed: {len(ldlstl)} LDL/STL instructions found!")
    if ptx_local:
        raise RuntimeError(f"Audit failed: {ptx_local} .local allocations found in PTX!")
    print("[AUDIT] PASS — 100% 0 STACK, 0 LOCAL, 0 LDL/STL, 0 PTX .local across all architectures.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build unified FlashRelay pure-CUDA TensorRT IPluginV3 library")
    ap.add_argument("--trt-include", default=None, help="Directory containing NvInfer.h / NvInferRuntimePlugin.h")
    ap.add_argument("--nvcc", default=None, help="Path to nvcc")
    ap.add_argument("--arches", default="75,80,86,89,120", help="Comma-separated SM targets")
    ap.add_argument("--no-ptx", action="store_true", help="Omit PTX fallback for highest arch")
    ap.add_argument("--out", default=None, help="Output .dll / .so path")
    ap.add_argument("--jobs", type=int, default=4, help="Parallel nvcc compilation workers")
    ap.add_argument("--audit", action="store_true", help="Run cuobjdump zero-spill & zero LDL/STL audit")
    args = ap.parse_args()

    src_dir = Path(__file__).resolve().parent
    bin_dir = src_dir.parent.parent / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    is_win = platform.system() == "Windows"
    out_path = Path(args.out) if args.out else bin_dir / (
        "flashrelay_denoise_trt_plugins.dll" if is_win else "libflashrelay_denoise_trt_plugins.so"
    )

    nvcc = find_nvcc(args.nvcc)
    trt_inc = find_trt_include(args.trt_include)
    arches = [a.strip() for a in args.arches.split(",") if a.strip()]

    gencodes: list[str] = []
    for sm in arches:
        gencodes += ["-gencode", f"arch=compute_{sm},code=sm_{sm}"]
    if not args.no_ptx and arches:
        top = arches[-1]
        gencodes += ["-gencode", f"arch=compute_{top},code=compute_{top}"]

    base_flags = [
        nvcc,
        "-O3",
        "-std=c++17",
        "-DFR_UNIFIED_PLUGIN_LIB",
        "--cudart", "static",
        "-t", "4",
        f"-I{src_dir}",
        f"-I{trt_inc}",
        *gencodes,
    ]
    if is_win:
        base_flags += ["-DNOMINMAX", "-Xcompiler", "/MD,/EHsc,/O2"]
    else:
        base_flags += ["-Xcompiler", "-fPIC"]

    t0 = time.time()
    print(f"[BUILD] Platform={platform.system()} | nvcc={nvcc} | SMs={','.join(arches)}{'+PTX' if not args.no_ptx else ''}", flush=True)
    with tempfile.TemporaryDirectory(prefix="flashrelay_build_") as tmp:
        tmp_dir = Path(tmp)
        obj_ext = ".obj" if is_win else ".o"
        objs: list[Path] = []

        def compile_one(cu_name: str) -> tuple[str, Path]:
            src = src_dir / cu_name
            obj = tmp_dir / (Path(cu_name).stem + obj_ext)
            flags = list(base_flags)
            if cu_name not in NO_FAST_MATH_SOURCES:
                flags.insert(2, "--use_fast_math")
            cmd = [*flags, "-c", str(src), "-o", str(obj)]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(
                    f"nvcc failed on {cu_name}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                )
            return cu_name, obj

        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = [pool.submit(compile_one, cu) for cu in SOURCES]
            for fut in as_completed(futs):
                cu_name, obj = fut.result()
                objs.append(obj)
                fm = "strict" if cu_name in NO_FAST_MATH_SOURCES else "fast_math"
                print(f"  [OK] {cu_name:30s} ({fm:9s}) -> {obj.name}", flush=True)

        obj_map = {o.stem: o for o in objs}
        ordered_objs = [obj_map[Path(cu).stem] for cu in SOURCES]

        staged_out = tmp_dir / out_path.name
        link_cmd = [nvcc, "--shared", "--cudart", "static", *gencodes]
        if is_win:
            link_cmd += ["-Xcompiler", "/MD"]
        else:
            link_cmd += ["-Xcompiler", "-fPIC"]
            ver_map = src_dir / "local.map"
            if ver_map.is_file():
                link_cmd += [f"-Xlinker=--version-script={ver_map}"]
        link_cmd += [str(o) for o in ordered_objs] + ["-o", str(staged_out)]
        print(f"[LINK] {len(ordered_objs)} objects -> {out_path.name} ...", flush=True)
        res = subprocess.run(link_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc link failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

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
