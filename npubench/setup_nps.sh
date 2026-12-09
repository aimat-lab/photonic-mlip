#!/usr/bin/env bash
# Build the npubench venv on the NPS: locked dependencies from uv.lock plus the Q.ANT toolkit wheel.
# Usage (on the NPS): bash ~/photonic_MLIP/npubench/setup_nps.sh
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
source ./nps_env.sh

uv sync --frozen --extra npu
# The toolkit wheel is not on PyPI (later syncs must use --inexact or they remove it). Since 2.4.1 (NPS upgrade 2026-11-25) it is one abi3 wheel (cp311-abi3) for all
# Pythons; a _backend.cpython-31x-*.so left over from an older per-version wheel must be removed first (toolkit release note).
find .venv -type f -name "_backend.cpython-31[23]-x86_64-linux-gnu.so" -path "*qant_native_computing_toolkit*" -delete
TOOLKIT_WHEEL=$(ls /opt/qant/toolkit/qant_native_computing_toolkit-*-linux_x86_64.whl | sort -V | tail -1)
uv pip install --python .venv/bin/python "$TOOLKIT_WHEEL" "pylibiio>=0.25,<1"
.venv/bin/python -c "import qant_native_computing_toolkit as q; print('toolkit', q.__file__)"
