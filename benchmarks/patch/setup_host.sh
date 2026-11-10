#!/usr/bin/env bash
# Prepare GeoTransformer (qinzheng93/GeoTransformer e7a135a) for the 3DMatch capture and the patch benchmarks:
# pure-Python dependencies go to $WORK/pydeps, the CPU extension is built in place, and open3d is replaced by
# open3d_shim.py (it only reads and writes the KPConv kernel-point cache; the kernel points are model
# parameters and are overwritten by the checkpoint). $WORK/prepared (from prepare_pairs.py) must exist.
# Usage: bash setup_host.sh PYTHON GEOTRANSFORMER_REPO WORK
set -euo pipefail
PY=$1
GEO=$2
WORK=$3
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK/pydeps" "$WORK/shim/open3d"
"$PY" -m pip install -q --target "$WORK/pydeps" easydict ipython ipdb matplotlib einops coloredlogs
cp "$HERE/open3d_shim.py" "$WORK/shim/open3d/__init__.py"
cd "$GEO"
PYTHONPATH="$WORK/pydeps" "$PY" setup.py build_ext --inplace >"$WORK/build_ext.log" 2>&1
ls geotransformer/ext*.so
# Dataset root in GeoTransformer's layout: data/test/<scene>/cloud_bin_<i>.pth and metadata/.
ln -sfn "$GEO/data/3DMatch/metadata" "$WORK/prepared/metadata"
ls "$WORK/prepared"
