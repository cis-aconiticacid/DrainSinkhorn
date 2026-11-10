#!/usr/bin/env bash
set -euo pipefail

# package folders installed with pip --target: triton-3.7.1 (Triton 3.7.1)
ENVS=${ENVS:-envs}
# prepared inputs (the Table 2 inputs, the @DATA@ root of the Table 2 manifests)
DATA=${DATA:-data}
# results
OUT=${OUT:-results}
# Table 2 manifests
MANIFESTS=${MANIFESTS:-benchmarks/manifests/table2}
# cuDNN of the Python environment (pip package nvidia-cudnn), preloaded for the runs that load OTT-JAX next to PyTorch
CUDNN=${CUDNN:-$(python -c 'import pathlib, sysconfig; print(pathlib.Path(sysconfig.get_path("purelib")) / "nvidia" / "cudnn" / "lib")')}
test -f "$CUDNN/libcudnn.so.9" || { echo "libcudnn.so.9 not found in $CUDNN; set CUDNN" >&2; exit 1; }

TABLE2=()
for task in domdec_tile04 domdec_tile08 domdec_tile16 mot17_bucket016 mot17_bucket032 mot17_bucket064 mot17_window_b64_n1024; do
  TABLE2+=("$MANIFESTS/$task.json")
done
mkdir -p "$OUT/checks"

# Table 2, OTT-JAX in tolerance mode (abstract and conclusion claim): does returning n_iters slow it down
env LD_PRELOAD="$CUDNN/libcudnn.so.9" LD_LIBRARY_PATH="$CUDNN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  PYTHONPATH="$ENVS/triton-3.7.1" python -m benchmarks.diagnostics.ott_tolerance_niters --data-root "$DATA" \
  --output "$OUT/checks/ott_tolerance_niters.json" "${TABLE2[@]}"

# Table 2, GeomLoss step counts: smallest annealing-step count that passes the common gate, per workload
python -m benchmarks.diagnostics.geomloss_steps --data-root "$DATA" --output "$OUT/checks/geomloss_steps.json" "${TABLE2[@]}"
