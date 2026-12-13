#!/usr/bin/env bash
# Creates ./venv with everything flashrelay-convert needs on Linux / WSL2.
# Usage: ./install_venv.sh [11.4.0.106 | 11.3.0.99 | 11.2.1.2]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${HERE}/venv"
TRT="${1:-11.4.0.106}"

case "${TRT}" in
  11.4.0.106|11.3.0.99|11.2.1.2) ;;
  *)
    echo "TensorRT ${TRT} is not offered: choose 11.4.0.106, 11.3.0.99, or 11.2.1.2." >&2
    exit 1
    ;;
esac

check_py() {
  "$1" -c "import sys; sys.exit(not ((3, 12) <= sys.version_info[:2] <= (3, 14) and sys.maxsize > 2**32))" >/dev/null 2>&1
}

if [[ -x "${VENV}/bin/python" ]]; then
  if ! check_py "${VENV}/bin/python"; then
    echo "Existing venv Python is unsupported (requires 64-bit Python 3.12-3.14). Delete ${VENV} and re-run." >&2
    exit 1
  fi
else
  PY_SYS=""
  for cand in python3.14 python3.13 python3.12 python3; do
    p="$(command -v "${cand}" || true)"
    if [[ -n "${p}" ]] && check_py "${p}"; then
      PY_SYS="${p}"
      break
    fi
  done
  if [[ -z "${PY_SYS}" ]]; then
    echo "No usable 64-bit Python 3.12, 3.13, or 3.14 found on PATH." >&2
    exit 1
  fi
  echo "Creating venv with ${PY_SYS} ..."
  "${PY_SYS}" -m venv "${VENV}"
fi

PY="${VENV}/bin/python"
echo "Installing PyTorch (CPU) ..."
"${PY}" -m pip install --disable-pip-version-check \
  --index-url https://download.pytorch.org/whl/cpu \
  "torch>=2.6"
echo "Installing ONNX, CUDA bindings and helper packages ..."
"${PY}" -m pip install --disable-pip-version-check \
  -r "${HERE}/requirements.txt"

echo "Installing TensorRT ${TRT} ..."
if ! "${PY}" -c "import sys; from importlib.metadata import version; sys.exit(version('tensorrt_cu13_libs') != sys.argv[1])" "${TRT}" >/dev/null 2>&1; then
  "${PY}" -m pip install --disable-pip-version-check --force-reinstall --no-deps \
    --extra-index-url https://pypi.nvidia.com \
    "tensorrt_cu13_libs==${TRT}" "tensorrt_cu13_bindings==${TRT}"
  "${PY}" -m pip install --disable-pip-version-check --force-reinstall --no-deps \
    "tensorrt-cu13==${TRT}"
fi

"${PY}" - "${HERE}" <<'PYEOF'
import pathlib, stat, sys, sysconfig
home = pathlib.Path(sys.argv[1]).resolve()
purelib = pathlib.Path(sysconfig.get_paths()["purelib"])
(purelib / "flashrelay_convert.pth").write_text(str(home) + "\n", encoding="utf-8")
launcher = pathlib.Path(sys.executable).with_name("flashrelay-convert")
launcher.write_text(
    "#!/usr/bin/env bash\n"
    'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
    'exec "${SCRIPT_DIR}/python" -m flashrelay_convert "$@"\n',
    encoding="utf-8",
    newline="\n",
)
launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
PYEOF

echo "Checking the installation ..."
"${PY}" -m flashrelay_convert.environment
echo ""
echo "Done. Activate with: source \"${VENV}/bin/activate\""
echo "Then run:            flashrelay-convert model.safetensors --size 576x576"