#!/usr/bin/env bash
set -euo pipefail

# DrainSinkhorn source root (the release root, with src/ and benchmarks/); run this script from there
SOLVER=$(cd "${SOLVER:-.}" && pwd)
# source revision written into the results
SOLVER_REF=${SOLVER_REF:-$(git -C "$SOLVER" rev-parse HEAD 2>/dev/null || true)}
# opponents' code; these commands expect triton-sinkhorn, mhc-proj, tilelang-overlay (TileLang, pip --target),
# geotransformer and DM-Count
OPPONENTS=${OPPONENTS:-opponents}
# package folders installed with pip --target: triton-3.7.1 (Triton 3.7.1), ota-pydeps (pyarrow 25.0.1)
ENVS=${ENVS:-envs}
# prepared inputs, written by table1a_ota.sh, table1b_mhc.sh, table1c_patch.sh and whole_steps.sh
DATA=${DATA:-data}
# results
OUT=${OUT:-results}
# GPU model of this run, used in the output folder; the paper ran a100 (A100-SXM4-80GB), h100 (H100 80GB HBM3), l40s (L40S)
GPU=${GPU:-a100}
# cuDNN of the Python environment (pip package nvidia-cudnn), preloaded for the runs that load OTT-JAX next to PyTorch
CUDNN=${CUDNN:-$(python -c 'import pathlib, sysconfig; print(pathlib.Path(sysconfig.get_path("purelib")) / "nvidia" / "cudnn" / "lib")')}
test -f "$CUDNN/libcudnn.so.9" || { echo "libcudnn.so.9 not found in $CUDNN; set CUDNN" >&2; exit 1; }

T=$ENVS/triton-3.7.1
O=$OUT/rebuttal/$GPU
CUDNN_ENV=(LD_PRELOAD="$CUDNN/libcudnn.so.9" LD_LIBRARY_PATH="$CUDNN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}")
OTA_ENV=(XLA_PYTHON_CLIENT_PREALLOCATE=false "${CUDNN_ENV[@]}" PYTHONPATH="$T:$ENVS/ota-pydeps")
OTA_ARM_ENV="{\"default\": \"$T:$ENVS/ota-pydeps\"}"
MHC_ARM_ENV="{\"default\": \"$T\", \"pytorch\": \"\", \"pytorch_compiled\": \"\", \"pytorch_graphs\": \"\",\
 \"tilelang\": \"$OPPONENTS/tilelang-overlay\", \"tilelang_graph\": \"$OPPONENTS/tilelang-overlay\"}"
STEP_ARM_ENV="{\"default\": \"$T\", \"pytorch\": \"\", \"pytorch_compiled\": \"\", \"tilelang\": \"$OPPONENTS/tilelang-overlay\"}"
GEO=$OPPONENTS/geotransformer
W=$DATA/patch
mkdir -p "$O"

# Rebuttal, mHC layer on each GPU (Table 1(b) cells): synthetic logits, n = 4
for cell in "16384 1" "131072 1" "1048576 1" "16384 10" "131072 10" "1048576 10"; do
  set -- $cell
  python -m benchmarks.bench_layer mhc \
    --arms drain,drain_unchecked,drain_graph,pytorch,pytorch_compiled,pytorch_graphs,triton_sinkhorn,triton_sinkhorn_graph,tilelang,tilelang_graph \
    --n 4 --batch "$1" --sigma "$2" --blocks 5 --inner-repeat 10 --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" \
    --opponents "$OPPONENTS" --arm-env "$MHC_ARM_ENV" --output "$O/mhc_cell_n4_b$1_s$2.json"
done

if [ "$GPU" = a100 ]; then
  # Rebuttal, whole training steps (Table e2e, A100): mHC GPT step run eagerly (15 blocks) and as one CUDA graph (5 blocks)
  python -m benchmarks.bench_step mhc --mode eager --arms pytorch,pytorch_compiled,drain,triton_sinkhorn,tilelang \
    --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" --opponents "$OPPONENTS" --data "$DATA/mhc_data" \
    --blocks 15 --warmup 3 --steps 20 --arm-env "$STEP_ARM_ENV" --output "$O/mhc_e2e_eager_b15.json"
  python -m benchmarks.bench_step mhc --mode graph --arms pytorch,pytorch_compiled,drain,triton_sinkhorn,tilelang \
    --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" --opponents "$OPPONENTS" --data "$DATA/mhc_data" \
    --blocks 5 --warmup 3 --steps 20 --arm-env "$STEP_ARM_ENV" --output "$O/mhc_e2e_graph.json"

  # Rebuttal, mHC 2,500-step training (A100): official loop, DrainSinkhorn, TileLang, seeds 0, 1, 2
  for seed in 0 1 2; do
    for arm in pytorch drain tilelang; do
      case $arm in
        pytorch) arm_path= ;;
        drain) arm_path=$T ;;
        tilelang) arm_path=$OPPONENTS/tilelang-overlay ;;
      esac
      env PYTHONPATH="$arm_path" python -m benchmarks.train --arm "$arm" --seed "$seed" --steps 2500 --eval-every 100 \
        --eval-batches 64 --data "$DATA/mhc_data" --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" \
        --opponents "$OPPONENTS" --output "$O/mhc_long_${arm}_s${seed}.json"
    done
  done
fi

# Rebuttal, training layers on each GPU: OTA (Table 1(a)), layer alone with 2 and 16 images per call, share of the step
env "${OTA_ENV[@]}" python -m benchmarks.bench_layer ota --problems "$DATA/ota/capture_pg2/problems" --batches 0-19 \
  --call-size 2 --blocks 5 --warmup 3 --inner-repeat 10 --arms ota_official,ota_padded,drain,pot,ott_jax \
  --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" --arm-env "$OTA_ARM_ENV" --output "$O/ota_pg2.json"
env "${OTA_ENV[@]}" python -m benchmarks.bench_layer ota --problems "$DATA/ota/capture/problems" --batches 0-19 \
  --blocks 5 --warmup 3 --inner-repeat 10 --arms ota_official,ota_padded,drain,pot,ott_jax \
  --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" --arm-env "$OTA_ARM_ENV" --output "$O/ota_full.json"
env "${OTA_ENV[@]}" python -m benchmarks.bench_step ota --problems "$DATA/ota/capture_pg2/problems" \
  --parquet "$DATA"/ota/data/val-*.parquet --weights "$DATA/ota/data/fcos_resnet50_fpn_coco-99b0c9b7.pth" \
  --solver "$SOLVER" --step-batch 0-19 --step-offset 0,2,4,6,8,10,12,14 --step-images 2 --output "$O/ota_step_pg2.json"
env "${OTA_ENV[@]}" python -m benchmarks.bench_step ota --problems "$DATA/ota/capture/problems" \
  --parquet "$DATA"/ota/data/val-*.parquet --weights "$DATA/ota/data/fcos_resnet50_fpn_coco-99b0c9b7.pth" \
  --solver "$SOLVER" --step-batch 0-19 --step-offset 0 --step-images 16 --output "$O/ota_step_full.json"

# Rebuttal, training layers on each GPU: GeoTransformer patch matching (Table 1(c)), alone and in the model
env XLA_PYTHON_CLIENT_PREALLOCATE=false "${CUDNN_ENV[@]}" PYTHONPATH="$T:$ENVS/ota-pydeps" \
  python -m benchmarks.bench_layer patch --problems "$W/capture" --geo-repo "$GEO" --blocks 5 --warmup 3 \
  --inner-repeat 10 --arms geo_official,drain,pot,ott_jax --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" \
  --arm-env "$OTA_ARM_ENV" --output "$O/geo_cell.json"
env XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$T:$W/shim:$W/pydeps" python -m benchmarks.bench_step patch \
  --repo "$GEO" --dataset-root "$W/prepared" --weights "$GEO/weights/geotransformer-3dmatch.pth.tar" \
  --pairs "$W/prepared/pairs.json" --solver "$SOLVER" --out "$O/geo_e2e.json"

# Rebuttal, training layers on each GPU: DM-Count training step and its OT loss alone (Table e2e)
env XLA_PYTHON_CLIENT_PREALLOCATE=false "${CUDNN_ENV[@]}" python -m benchmarks.bench_step dmcount --arms official,drain \
  --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" --dmcount "$OPPONENTS/DM-Count" --crops "$DATA/dmcount/crops.npz" \
  --blocks 5 --warmup 2 --repeat 5 --arm-env "{\"default\": \"$T\", \"official\": \"\"}" --output "$O/dmc.json"
