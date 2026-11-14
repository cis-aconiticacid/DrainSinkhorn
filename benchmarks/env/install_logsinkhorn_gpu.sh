#!/usr/bin/env bash
# Install LogSinkhornGPU (the CUDA cell solver of the GPU domain-decomposition code; method logsinkhorn of bench_inference.py grids) at
# the pinned revision. Its setup.py hard-codes TORCH_CUDA_ARCH_LIST="7.0 7.5+PTX"; only that build flag is
# changed, to ARCH (8.0 for the A100).
# Usage: bash install_logsinkhorn_gpu.sh PYTHON WORKDIR [ARCH]
set -euo pipefail
PY=$1
WORK=$2
ARCH=${3:-8.0}
REF=58ac43cce9cbbda66381f7c47ab05443edc8049c
mkdir -p "$WORK"
git -C "$WORK" clone -q https://github.com/OTGroupGoe/LogSinkhornGPU.git logsinkhorn-upstream
git -C "$WORK/logsinkhorn-upstream" checkout -q --detach "$REF"
"$PY" - "$WORK/logsinkhorn-upstream/setup.py" "$ARCH" <<'PY'
import sys
from pathlib import Path
path, arch = Path(sys.argv[1]), sys.argv[2]
source = path.read_text(encoding="utf-8")
old = 'os.environ["TORCH_CUDA_ARCH_LIST"] = "7.0 7.5+PTX"'
if source.count(old) != 1:
    raise SystemExit("unexpected setup.py")
path.write_text(source.replace(old, f'os.environ["TORCH_CUDA_ARCH_LIST"] = "{arch}"'), encoding="utf-8")
PY
"$PY" -m pip install "pykeops==2.3"
MAX_JOBS=${MAX_JOBS:-16} "$PY" -m pip install --no-build-isolation --no-deps "$WORK/logsinkhorn-upstream"
