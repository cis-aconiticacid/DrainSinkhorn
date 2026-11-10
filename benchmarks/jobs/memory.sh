#!/usr/bin/env bash
set -euo pipefail

# DrainSinkhorn source root (the release root, with src/ and benchmarks/); run this script from there
SOLVER=$(cd "${SOLVER:-.}" && pwd)
# opponents' code; these commands expect geotransformer (a GeoTransformer checkout)
OPPONENTS=${OPPONENTS:-opponents}
# package folders installed with pip --target: triton-3.7.1 (Triton 3.7.1), ota-pydeps (pyarrow 25.0.1)
ENVS=${ENVS:-envs}
# prepared inputs (reads DATA/patch/capture, written by table1c_patch.sh)
DATA=${DATA:-data}
# results
OUT=${OUT:-results}

P=$DATA/patch/capture
mkdir -p "$OUT/memory"

# Section 3.3 and appendix memory: peak memory of one forward and backward, mHC n = 4 and the GeoTransformer patch layer
env PYTHONPATH="$ENVS/triton-3.7.1:$ENVS/ota-pydeps" python -m benchmarks.bench_memory --solver "$SOLVER" \
  --mhc-arms drain,pytorch --geo-repo "$OPPONENTS/geotransformer" \
  --pairs "$P/pair0000.npz" "$P/pair0506.npz" "$P/pair0870.npz" "$P/pair1546.npz" --output "$OUT/memory/memory_fixed.json"
env PYTHONPATH= python -m benchmarks.bench_memory --solver "$SOLVER" --mhc-arms pytorch_compiled \
  --output "$OUT/memory/memory_compiled.json"

# Both runs in one file (the file the memory numbers are read from)
python -c 'import json, sys; json.dump({"schema": "fixed_iteration_memory_v1", "source_dir": sys.argv[1], "runs": [json.load(open(p)) for p in sys.argv[2:]]}, open(sys.argv[1] + "/memory.json", "w"), indent=1)' \
  "$OUT/memory" "$OUT/memory/memory_fixed.json" "$OUT/memory/memory_compiled.json"
