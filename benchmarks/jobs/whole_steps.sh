#!/usr/bin/env bash
set -euo pipefail

# DrainSinkhorn source root (the release root, with src/ and benchmarks/); run this script from there
SOLVER=$(cd "${SOLVER:-.}" && pwd)
# source revision written into the results
SOLVER_REF=${SOLVER_REF:-$(git -C "$SOLVER" rev-parse HEAD 2>/dev/null || true)}
# opponents' code; these commands expect triton-sinkhorn, mhc-proj, tilelang-overlay (TileLang, pip --target) and DM-Count
OPPONENTS=${OPPONENTS:-opponents}
# package folders installed with pip --target: triton-3.7.1 (Triton 3.7.1)
ENVS=${ENVS:-envs}
# prepared inputs (this script writes DATA/mhc_data_2groups and DATA/dmcount)
DATA=${DATA:-data}
# results
OUT=${OUT:-results}
# cuDNN of the Python environment (pip package nvidia-cudnn), preloaded for the DM-Count runs as in the paper runs
CUDNN=${CUDNN:-$(python -c 'import pathlib, sysconfig; print(pathlib.Path(sysconfig.get_path("purelib")) / "nvidia" / "cudnn" / "lib")')}
test -f "$CUDNN/libcudnn.so.9" || { echo "libcudnn.so.9 not found in $CUDNN; set CUDNN" >&2; exit 1; }

CUDNN_ENV=(LD_PRELOAD="$CUDNN/libcudnn.so.9" LD_LIBRARY_PATH="$CUDNN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}")
mkdir -p "$DATA/dmcount" "$OUT/whole_steps"

# Whole training steps, mHC inputs: FineWeb-Edu tokens (training row groups 0 and 1, held-out row group 725)
python -m benchmarks.mhc.prepare_data --out "$DATA/mhc_data_2groups" --train-groups 2

# Whole training steps (Table e2e), mHC GPT optimizer step, every step run eagerly
python -m benchmarks.bench_step mhc --mode eager --arms pytorch,pytorch_compiled,drain,triton_sinkhorn,tilelang \
  --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" --opponents "$OPPONENTS" --data "$DATA/mhc_data_2groups" \
  --blocks 5 --warmup 3 --steps 20 \
  --arm-env "{\"default\": \"$ENVS/triton-3.7.1\", \"pytorch\": \"\", \"pytorch_compiled\": \"\", \"tilelang\": \"$OPPONENTS/tilelang-overlay\"}" \
  --output "$OUT/whole_steps/E2E_mhc_gpt_step.json"

# Whole training steps, DM-Count inputs: 80 crops of 512 x 512 (4 per annotated preview image)
python -m benchmarks.dmcount.step prepare --dmcount "$OPPONENTS/DM-Count" --crops-per-image 4 --output "$DATA/dmcount/crops.npz"

# Whole training steps (Table e2e) and appendix DM-Count: training step and its OT loss alone
env "${CUDNN_ENV[@]}" python -m benchmarks.bench_step dmcount --arms official,drain --solver "$SOLVER" \
  --solver-source-ref "$SOLVER_REF" --dmcount "$OPPONENTS/DM-Count" --crops "$DATA/dmcount/crops.npz" \
  --blocks 5 --warmup 2 --repeat 5 --arm-env "{\"default\": \"$ENVS/triton-3.7.1\", \"official\": \"\"}" \
  --output "$OUT/whole_steps/E2E_dmcount.json"

# Appendix DM-Count: iterations the official solver actually runs on the same batches
env "${CUDNN_ENV[@]}" python -m benchmarks.dmcount.official_iterations --dmcount "$OPPONENTS/DM-Count" \
  --crops "$DATA/dmcount/crops.npz" --output "$OUT/whole_steps/DIAG_dmcount_official_iters.json"
