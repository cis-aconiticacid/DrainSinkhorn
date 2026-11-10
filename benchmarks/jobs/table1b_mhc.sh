#!/usr/bin/env bash
set -euo pipefail

# DrainSinkhorn source root (the release root, with src/ and benchmarks/); run this script from there
SOLVER=$(cd "${SOLVER:-.}" && pwd)
# source revision written into the results
SOLVER_REF=${SOLVER_REF:-$(git -C "$SOLVER" rev-parse HEAD 2>/dev/null || true)}
# opponents' code; the mHC commands expect triton-sinkhorn, mhc-proj and tilelang-overlay (TileLang, pip --target)
OPPONENTS=${OPPONENTS:-opponents}
# package folders installed with pip --target: triton-3.7.1 (Triton 3.7.1)
ENVS=${ENVS:-envs}
# prepared inputs (this script writes DATA/mhc_data, DATA/mhc_captures, DATA/mhc_inputs)
DATA=${DATA:-data}
# results
OUT=${OUT:-results}

ARMS=drain,drain_unchecked,drain_graph,pytorch,pytorch_compiled,pytorch_graphs,triton_sinkhorn,triton_sinkhorn_graph
ARMS=$ARMS,mhc_proj_sinkhorn,tilelang,tilelang_graph,mhc_proj_newton
ARM_ENV="{\"default\": \"$ENVS/triton-3.7.1\", \"pytorch\": \"\", \"pytorch_compiled\": \"\", \"pytorch_graphs\": \"\",\
 \"tilelang\": \"$OPPONENTS/tilelang-overlay\", \"tilelang_graph\": \"$OPPONENTS/tilelang-overlay\"}"
mkdir -p "$OUT/table1b"

# Table 1(b) inputs: FineWeb-Edu tokens (training row groups 0-39, held-out row group 725)
python -m benchmarks.mhc.prepare_data --out "$DATA/mhc_data"

# Table 1(b) inputs: mHC GPT trained 2,500 steps with its own loop, Sinkhorn inputs captured on the way
python -m benchmarks.train --arm pytorch --seed 1337 --data "$DATA/mhc_data" --capture-steps 0,100,500,1250,2500 \
  --capture-dir "$DATA/mhc_captures" --eval-every 2500 --eval-batches 8 --output "$DATA/mhc_captures/train_log.json"
python -m benchmarks.mhc.stats --captures "$DATA/mhc_captures" --out "$DATA/mhc_captures"
python -m benchmarks.mhc.select_inputs --captures "$DATA/mhc_captures" --out "$DATA/mhc_inputs"

# Table 1(b): captured inputs at step 2,500 (all 16 sublayers in one call; sublayers 5, 9, 14)
for name in all16 layer05_hard layer09_medium layer14_easy; do
  python -m benchmarks.bench_layer mhc --arms "$ARMS" --n 4 --logits "$DATA/mhc_inputs/mhc_step2500_$name.npz" \
    --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" --opponents "$OPPONENTS" --arm-env "$ARM_ENV" \
    --output "$OUT/table1b/J_R1_$name.json"
done

# Table 1(b) and appendix sigma = 1 / sigma = 10 tables: synthetic logits, n = 4
for batch in 1048576 131072 16384; do
  for sigma in 1 10; do
    python -m benchmarks.bench_layer mhc --arms "$ARMS" --n 4 --batch "$batch" --sigma "$sigma" \
      --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" --opponents "$OPPONENTS" --arm-env "$ARM_ENV" \
      --output "$OUT/table1b/J_R1_n4_b${batch}_s${sigma}.json"
  done
done

# Table 1(b) and appendix sigma = 1 / sigma = 10 tables: synthetic logits, n = 8
for batch in 131072 16384; do
  for sigma in 1 10; do
    python -m benchmarks.bench_layer mhc --arms "$ARMS" --n 8 --batch "$batch" --sigma "$sigma" \
      --solver "$SOLVER" --solver-source-ref "$SOLVER_REF" --opponents "$OPPONENTS" --arm-env "$ARM_ENV" \
      --output "$OUT/table1b/J_R1_n8_b${batch}_s${sigma}.json"
  done
done
