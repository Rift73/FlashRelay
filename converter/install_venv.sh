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

if [[ ! -x "${VENV}/bin/python" ]]; then
  PY_SYS="$(command -v python3 || true)"
  if [[ -z "${PY_SYS}" ]]; then
    echo "No python3 found on PATH." >&2
    exit 1
  fi
  echo "Creating venv with ${PY_SYS} ..."
  "${PY_SYS}" -m venv "${VENV}"
fi

PY="${VENV}/bin/python"
echo "Installing PyTorch (CPU), ONNX, CUDA bindings and helper packages ..."
"${PY}" -m pip install --disable-pip-version-check \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r "${HERE}/requirements.txt"

echo "Installing TensorRT ${TRT} ..."
"${PY}" -m pip uninstall --disable-pip-version-check -y -q \
  tensorrt-cu13 tensorrt_cu13_bindings tensorrt_cu13_libs || true
"${PY}" -m pip install --disable-pip-version-check \
  --extra-index-url https://pypi.nvidia.com \
  "tensorrt_cu13_libs==${TRT}" "tensorrt_cu13_bindings==${TRT}"
"${PY}" -m pip install --disable-pip-version-check --no-deps \
  "tensorrt-cu13==${TRT}"

"${PY}" - "${HERE}" <<'PYEOF'
import os, pathlib, stat, sys, sysconfig
home = pathlib.Path(sys.argv[1]).resolve()
purelib = pathlib.Path(sysconfig.get_paths()["purelib"])
(purelib / "flashrelay_convert.pth").write_text(str(home) + "\n", encoding="utf-8")
launcher = pathlib.Path(sys.executable).with_name("flashrelay-convert")
launcher.write_text(f"#!/usr/bin/env bash\nexec \"{sys.executable}\" -m flashrelay_convert \"$@\"\n", encoding="utf-8")
launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
PYEOF

echo "Checking the installation ..."
"${PY}" -m flashrelay_convert.environment
echo ""
echo "Done. Activate with: source \"${VENV}/bin/activate\""
echo "Then run:            flashrelay-convert model.safetensors --size 576x576"
