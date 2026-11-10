#!/usr/bin/env bash
set -euo pipefail

# DrainSinkhorn source root (the release root, with src/ and benchmarks/); run this script from there
SOLVER=$(cd "${SOLVER:-.}" && pwd)
# source revision written into the results
SOLVER_REF=${SOLVER_REF:-$(git -C "$SOLVER" rev-parse HEAD 2>/dev/null || true)}
# opponents' code; these commands expect geotransformer (a GeoTransformer checkout)
OPPONENTS=${OPPONENTS:-opponents}
# package folders installed with pip --target: triton-3.7.1 (Triton 3.7.1), ota-pydeps (pyarrow 25.0.1)
ENVS=${ENVS:-envs}
# prepared inputs (this script writes DATA/patch: prepared, pydeps, shim, capture)
DATA=${DATA:-data}
# results
OUT=${OUT:-results}
# cuDNN of the Python environment (pip package nvidia-cudnn), preloaded for the runs that load OTT-JAX next to PyTorch
CUDNN=${CUDNN:-$(python -c 'import pathlib, sysconfig; print(pathlib.Path(sysconfig.get_path("purelib")) / "nvidia" / "cudnn" / "lib")')}
test -f "$CUDNN/libcudnn.so.9" || { echo "libcudnn.so.9 not found in $CUDNN; set CUDNN" >&2; exit 1; }

mkdir -p "$DATA/patch" "$OPPONENTS/geotransformer/weights" "$OUT/table1c"
GEO=$(cd "$OPPONENTS/geotransformer" && pwd)
W=$(cd "$DATA/patch" && pwd)
WEIGHTS=$GEO/weights/geotransformer-3dmatch.pth.tar
PATHS=$ENVS/triton-3.7.1:$ENVS/ota-pydeps

# Table 1(c) inputs: 3DMatch test fragments, 32 pairs (first 4 per scene), GeoTransformer setup and weights
python benchmarks/patch/fetch_3dmatch_test.py "$W/raw"
cp "$GEO/data/3DMatch/metadata/3DMatch.pkl" "$W/"
python benchmarks/patch/prepare_pairs.py "$W/prepared" 4 "$W"
bash benchmarks/patch/setup_host.sh python "$GEO" "$W"
test -s "$WEIGHTS" || curl -fL --retry 5 -o "$WEIGHTS" \
  https://github.com/qinzheng93/GeoTransformer/releases/download/1.0.0/geotransformer-3dmatch.pth.tar

# Table 1(c) inputs: patch-matching problems captured from GeoTransformer on the 32 pairs
env PYTHONPATH="$W/shim:$W/pydeps" python benchmarks/patch/capture_geotransformer.py --repo "$GEO" \
  --dataset-root "$W/prepared" --weights "$WEIGHTS" --pairs "$W/prepared/pairs.json" --out "$W/capture"

# Table 1(c), alone: patch-matching layer, every method on the captured problems
env XLA_PYTHON_CLIENT_PREALLOCATE=false LD_PRELOAD="$CUDNN/libcudnn.so.9" \
  LD_LIBRARY_PATH="$CUDNN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" PYTHONPATH="$PATHS" \
  python -m benchmarks.bench_layer patch --problems "$W/capture" --geo-repo "$GEO" --blocks 5 --warmup 3 \
  --inner-repeat 10 --arms geo_official,drain,pot,ott_jax --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" \
  --arm-env "{\"default\": \"$PATHS\"}" --output "$OUT/table1c/J_R3real_geo.json"

# Table 1(c), in model: GeoTransformer inference and training steps with each OT layer inside
env PYTHONPATH="$ENVS/triton-3.7.1:$W/shim:$W/pydeps" python -m benchmarks.bench_step patch --repo "$GEO" \
  --dataset-root "$W/prepared" --weights "$WEIGHTS" --pairs "$W/prepared/pairs.json" --solver "$SOLVER" \
  --out "$OUT/table1c/r3_e2e.json"
