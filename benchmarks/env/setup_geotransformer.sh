#!/usr/bin/env bash
# Prepare a GeoTransformer checkout (qinzheng93/GeoTransformer e7a135a) for patch-capture and the patch benchmarks:
# its pure-Python dependencies go to WORK/pydeps, its CPU extension is built in place, and open3d is replaced by
# open3d_shim.py, which only reads and writes the KPConv kernel-point cache (the kernel points are model
# parameters and the checkpoint overwrites them). WORK/prepared (prepare_inputs.py patch-pairs) must exist.
# Afterwards put WORK/shim and WORK/pydeps on PYTHONPATH for patch-capture and the patch step.
# Usage: bash benchmarks/env/setup_geotransformer.sh PYTHON GEOTRANSFORMER WORK
set -euo pipefail
PY=$1
GEO=$2
WORK=$3
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK/pydeps" "$WORK/shim/open3d"
"$PY" -m pip install -q --target "$WORK/pydeps" easydict ipython ipdb matplotlib einops coloredlogs
cp "$HERE/open3d_shim.py" "$WORK/shim/open3d/__init__.py"
(cd "$GEO" && PYTHONPATH="$WORK/pydeps" "$PY" setup.py build_ext --inplace)
# Dataset root in GeoTransformer's layout: data/test/<scene>/cloud_bin_<i>.pth and metadata/.
ln -sfn "$GEO/data/3DMatch/metadata" "$WORK/prepared/metadata"
