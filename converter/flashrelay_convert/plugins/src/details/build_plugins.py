"""Build the two-platform FlashRelay W8 TensorRT IPluginV3 library.

The entry and trunk blocks use different parameter layouts. Keep both specializations;
the static 576x576 graph uses 33 common creators and a Denoise-only readout. Registry and the per-pixel,
projection and exit units in NO_FAST_MATH_SOURCES use their original IEEE math flags.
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
    "entry_far.cu",
    "fr_attn_near_w8.cu",
    "entry_bifocal.cu",
    "fr_multitap_readout.cu",
    "fr_norm_gemm.cu",
    "fr_regional_atd.cu",
    "fr_reverse_proj.cu",
    "fr_rms_condition.cu",
    "entry_query.cu",
    "fr_spatial_ffn.cu",
    "entry_block.cu",
    "eca.cu",
    "conv_gate.cu",
    "fr_fused_ffn.cu",
    "fr_tile_routed_attn.cu",
    "fr_attn_far_w32.cu",
    "fr_bifocal_attn.cu",
    "fr_detail_head_gate.cu",
    "fr_smooth_query.cu",
    "fr_transformer_block.cu",
    "fr_attn_near_w8_late.cu",
    "fr_norm_gemm_late.cu",
    "synthesis.cu",
    "chart.cu",
    "cross.cu",
    "residual.cu",
    "stem_cross.cu",
    "conv_cross.cu",
    "hr_writer.cu",
    "hr_prime.cu",
    "tail_attention.cu",
    "fr_plugin_registry.cu",
)
NO_FAST_MATH_SOURCES = frozenset({
    "../denoise/luma_guard.cu",
    "eca.cu",
    "conv_gate.cu",
    "synthesis.cu",
    "chart.cu",
    "residual.cu",
    "hr_writer.cu",
    "hr_prime.cu",
    "tail_attention.cu",
    "fr_plugin_registry.cu",
})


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
        for cand in ("/usr/local/cuda-13.4/bin/nvcc", "/usr/local/cuda/bin/nvcc", "/usr/bin/nvcc"):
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
        Path("/usr/include/x86_64-linux-gnu"),
        Path("/usr/include"),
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
    local_spills = [e for e in entries if "LOCAL:0 " not in e]
    stack_entries = [e for e in entries if "STACK:0 " not in e]
    print(
        f"[AUDIT] entries={len(entries)} | local_spills={len(local_spills)} | stack_frames={len(stack_entries)} | ptx_local={ptx_local}",
        flush=True,
    )
    if local_spills:
        for s in local_spills[:20]:
            print(f"  LOCAL SPILL: {s}", flush=True)
        raise RuntimeError(f"Audit failed: {len(local_spills)} local-memory spill entries found!")
    if ptx_local:
        raise RuntimeError(f"Audit failed: {ptx_local} .local allocations found in PTX!")
    print("[AUDIT] PASS — 0 LOCAL spills, 0 PTX .local allocations across all targets.", flush=True)


def main(*, denoise: bool = False) -> None:
    ap = argparse.ArgumentParser(description="Build unified FlashRelay pure-CUDA TensorRT IPluginV3 library")
    ap.add_argument("--trt-include", default=None, help="Directory containing NvInfer.h / NvInferRuntimePlugin.h")
    ap.add_argument("--nvcc", default=None, help="Path to nvcc")
    ap.add_argument("--arches", default="75,80,86,89,120" if denoise else "80,86,89,120", help="Comma-separated SM targets")
    ap.add_argument("--no-ptx", action="store_true", help="Omit PTX fallback for highest arch")
    ap.add_argument("--out", default=None, help="Output .dll / .so path")
    ap.add_argument("--jobs", type=int, default=4, help="Parallel nvcc compilation workers")
    ap.add_argument("--audit", action="store_true", help="Run cuobjdump zero-spill & zero LDL/STL audit")
    args = ap.parse_args()

    src_dir = Path(__file__).resolve().parent
    bin_dir = src_dir.parent.parent / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    is_win = platform.system() == "Windows"
    family = "denoise" if denoise else "details"
    sources = (*SOURCES, "../denoise/luma_guard.cu") if denoise else SOURCES
    out_path = Path(args.out) if args.out else bin_dir / (
        f"flashrelay_{family}_trt_plugins.dll" if is_win else f"libflashrelay_{family}_trt_plugins.so"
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
            # Emit both a baseline PTX (for intervening major archs like SM 9.x) and top-arch PTX.
            top = arches[-1]
            if len(arches) > 1 and "80" in arches and top != "80":
                gencodes += ["-gencode", "arch=compute_80,code=compute_80"]
            gencodes += ["-gencode", f"arch=compute_{top},code=compute_{top}"]

    t0 = time.time()
    print(
        f"[BUILD] Platform={platform.system()} | nvcc={nvcc} | SMs={','.join(arches)}{'+PTX' if not args.no_ptx else ''}",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="flashrelay_build_") as tmp:
        tmp_dir = Path(tmp)
        obj_ext = ".obj" if is_win else ".o"
        objs: list[Path] = []

        def compile_one(cu_name: str) -> tuple[str, Path]:
            src = src_dir / cu_name
            obj = tmp_dir / (Path(cu_name).stem + obj_ext)
            strict = cu_name in NO_FAST_MATH_SOURCES
            flags = [nvcc, "-std=c++17", "-O3", *gencodes]
            if denoise and cu_name == "fr_plugin_registry.cu":
                flags += ["-DFR_DENOISE"]
            if not strict:
                flags += ["--use_fast_math", "-DFR_UNIFIED_PLUGIN_LIB", "--cudart", "static"]
            if is_win:
                flags += ["-DNOMINMAX", "-Xcompiler", "/MD,/EHsc,/O2,/utf-8"]
            else:
                if strict:
                    flags += ["-Xcompiler=-fPIC,-fvisibility=hidden"]
                else:
                    flags += ["-Xcompiler", "-fPIC"]
            flags += [f"-I{src_dir}", f"-I{trt_inc}", "-c", str(src), "-o", str(obj)]
            res = subprocess.run(flags, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(
                    f"nvcc failed on {cu_name}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                )
            return cu_name, obj

        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = [pool.submit(compile_one, cu) for cu in sources]
            for fut in as_completed(futs):
                cu_name, obj = fut.result()
                objs.append(obj)
                fm = "strict" if cu_name in NO_FAST_MATH_SOURCES else "fast_math"
                print(f"  [OK] {cu_name:30s} ({fm:9s}) -> {obj.name}", flush=True)

        obj_map = {o.stem: o for o in objs}
        ordered_objs = [obj_map[Path(cu).stem] for cu in sources]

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
