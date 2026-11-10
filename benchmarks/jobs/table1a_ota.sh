#!/usr/bin/env bash
set -euo pipefail

# DrainSinkhorn source root (the release root, with src/ and benchmarks/); run this script from there
SOLVER=$(cd "${SOLVER:-.}" && pwd)
# source revision written into the results
SOLVER_REF=${SOLVER_REF:-$(git -C "$SOLVER" rev-parse HEAD 2>/dev/null || true)}
# package folders installed with pip --target: triton-3.7.1 (Triton 3.7.1), ota-pydeps (pyarrow 25.0.1)
ENVS=${ENVS:-envs}
# prepared inputs (this script writes DATA/ota)
DATA=${DATA:-data}
# results
OUT=${OUT:-results}
# cuDNN of the Python environment (pip package nvidia-cudnn), preloaded for the runs that load OTT-JAX next to PyTorch
CUDNN=${CUDNN:-$(python -c 'import pathlib, sysconfig; print(pathlib.Path(sysconfig.get_path("purelib")) / "nvidia" / "cudnn" / "lib")')}
test -f "$CUDNN/libcudnn.so.9" || { echo "libcudnn.so.9 not found in $CUDNN; set CUDNN" >&2; exit 1; }

REV=cf0b22332314a937e9dc8a1957b21725430bb41d
SHARDS=(val-00000-of-00002-c4f2e391ee4aba11.parquet val-00001-of-00002-7af5414a3b178949.parquet)
D=$DATA/ota/data
WEIGHTS=$D/fcos_resnet50_fpn_coco-99b0c9b7.pth
PATHS=$ENVS/triton-3.7.1:$ENVS/ota-pydeps
ARM_ENV="{\"default\": \"$PATHS\"}"
RUN_ENV=(XLA_PYTHON_CLIENT_PREALLOCATE=false LD_PRELOAD="$CUDNN/libcudnn.so.9"
         LD_LIBRARY_PATH="$CUDNN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" PYTHONPATH="$PATHS")
mkdir -p "$D" "$OUT/table1a"

# Table 1(a) inputs: pyarrow, COCO val2017 parquet shards, FCOS weights
python -m pip install --no-deps --target "$ENVS/ota-pydeps" pyarrow==25.0.1
for f in "${SHARDS[@]}"; do
  test -s "$D/$f" || curl -fL --retry 5 --retry-delay 5 -o "$D/$f" \
    "https://huggingface.co/datasets/detection-datasets/coco/resolve/$REV/data/$f"
done
test -s "$WEIGHTS" || curl -fL --retry 5 -o "$WEIGHTS" https://download.pytorch.org/models/fcos_resnet50_fpn_coco-99b0c9b7.pth

# Table 1(a) inputs: OTA problems of 320 images, 16 images per padded tensor (capture) and 2 (capture_pg2)
env PYTHONPATH="$ENVS/ota-pydeps" python benchmarks/ota/capture_ota.py --shape-stats-only --parquet "$D"/val-*.parquet \
  --out-dir "$DATA/ota/shapes"
env PYTHONPATH="$ENVS/ota-pydeps" python benchmarks/ota/capture_ota.py --parquet "$D"/val-*.parquet --weights "$WEIGHTS" \
  --out-dir "$DATA/ota/capture" --num-images 320
env PYTHONPATH="$ENVS/ota-pydeps" python benchmarks/ota/capture_ota.py --parquet "$D"/val-*.parquet --weights "$WEIGHTS" \
  --out-dir "$DATA/ota/capture_pg2" --num-images 320 --pad-group-size 2

# Table 1(a): OTA layer alone, 2 images per call and 16 images per call
env "${RUN_ENV[@]}" python -m benchmarks.bench_layer ota --problems "$DATA/ota/capture_pg2/problems" --batches 0-19 \
  --call-size 2 --blocks 5 --warmup 3 --inner-repeat 10 --arms ota_official,ota_padded,drain,pot,ott_jax \
  --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" --arm-env "$ARM_ENV" --output "$OUT/table1a/J_R2p_ota.json"
env "${RUN_ENV[@]}" python -m benchmarks.bench_layer ota --problems "$DATA/ota/capture/problems" --batches 0-19 \
  --blocks 5 --warmup 3 --inner-repeat 10 --arms ota_official,ota_padded,drain,pot,ott_jax \
  --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" --arm-env "$ARM_ENV" --output "$OUT/table1a/J_R2f_ota.json"

# Section 5.2 and appendix padded shapes: OTT-JAX padded to one fixed shape (ott_jax_bucketed)
env "${RUN_ENV[@]}" python -m benchmarks.bench_layer ota --problems "$DATA/ota/capture_pg2/problems" --batches 0-19 \
  --call-size 2 --blocks 5 --warmup 3 --inner-repeat 10 --arms drain,ott_jax,ott_jax_bucketed \
  --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" --arm-env "$ARM_ENV" --output "$OUT/table1a/J_R2p_ota_bucket.json"
env "${RUN_ENV[@]}" python -m benchmarks.bench_layer ota --problems "$DATA/ota/capture/problems" --batches 0-19 \
  --blocks 5 --warmup 3 --inner-repeat 10 --arms drain,ott_jax,ott_jax_bucketed \
  --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" --arm-env "$ARM_ENV" --output "$OUT/table1a/J_R2f_ota_bucket.json"

# Table 1(a), last column: share of the official training step taken by the assignment, 2 images per call
i=0
for steps in 0-4 5-9 10-14 15-19; do
  env "${RUN_ENV[@]}" python -m benchmarks.bench_step ota --problems "$DATA/ota/capture_pg2/problems" \
    --parquet "$D/${SHARDS[0]}" "$D/${SHARDS[1]}" --weights "$WEIGHTS" --solver "$SOLVER" --step-batch "$steps" \
    --step-offset 0,2,4,6,8,10,12,14 --step-images 2 --output "$OUT/table1a/J_R2p_step_share_$i.json"
  i=$((i + 1))
done

# Table 1(a), last column: share of the official training step taken by the assignment, 16 images per call
env "${RUN_ENV[@]}" python -m benchmarks.bench_step ota --problems "$DATA/ota/capture/problems" \
  --parquet "$D/${SHARDS[0]}" "$D/${SHARDS[1]}" --weights "$WEIGHTS" --solver "$SOLVER" --step-batch 0-19 \
  --step-offset 0 --step-images 16 --output "$OUT/table1a/J_R2f_step_share_0.json"
