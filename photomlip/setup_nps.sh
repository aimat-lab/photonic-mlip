#!/usr/bin/env bash
# Build the photomlip venv on the NPS: locked dependencies (CPU torch, ase, the npubench backends next door) plus the
# Q.ANT toolkit wheel, as npubench/setup_nps.sh does. Usage (on the NPS): bash ~/photonic_MLIP/photomlip/setup_nps.sh
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
source ../npubench/nps_env.sh

uv sync --frozen --extra npu
# The toolkit wheel is not on PyPI. Since 2.4.1 (NPS upgrade 2026-11-25) it is one abi3 wheel (cp311-abi3) for all
# Pythons; a _backend.cpython-31x-*.so left over from an older per-version wheel must be removed first (toolkit release note).
find .venv -type f -name "_backend.cpython-31[23]-x86_64-linux-gnu.so" -path "*qant_native_computing_toolkit*" -delete
TOOLKIT_WHEEL=$(ls /opt/qant/toolkit/qant_native_computing_toolkit-*-linux_x86_64.whl | sort -V | tail -1)
uv pip install --python .venv/bin/python "$TOOLKIT_WHEEL" "pylibiio>=0.25,<1" pyserial toml
.venv/bin/python -c "import qant_native_computing_toolkit as q, torch, ase, npubench; print('toolkit', q.__file__, 'torch', torch.__version__)"
