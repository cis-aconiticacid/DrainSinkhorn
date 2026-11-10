#!/usr/bin/env bash
set -euo pipefail

# DrainSinkhorn source root (the release root, with src/ and benchmarks/); run this script from there
SOLVER=$(cd "${SOLVER:-.}" && pwd)
# results
OUT=${OUT:-results}
# cuDNN of the Python environment (pip package nvidia-cudnn), preloaded for the runs that load OTT-JAX next to PyTorch
CUDNN=${CUDNN:-$(python -c 'import pathlib, sysconfig; print(pathlib.Path(sysconfig.get_path("purelib")) / "nvidia" / "cudnn" / "lib")')}
test -f "$CUDNN/libcudnn.so.9" || { echo "libcudnn.so.9 not found in $CUDNN; set CUDNN" >&2; exit 1; }

mkdir -p "$OUT/large_coupling"
OUT=$(cd "$OUT" && pwd)
RUN_ENV=(PYTHONPATH="$SOLVER/src:$SOLVER" LD_PRELOAD="$CUDNN/libcudnn.so.9"
         LD_LIBRARY_PATH="$CUDNN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}")

# Appendix additional inference results (large couplings): n = 1024 and 4096, d = 3, 64, 3072
for n in 1024 4096; do
  for d in 3 64 3072; do
    env "${RUN_ENV[@]}" python -m benchmarks.bench_large_coupling pair --n "$n" --dimension "$d" --seed 20260924 \
      --source-root "$SOLVER" --output "$OUT/large_coupling/A5fs_large_coupling_n${n}_d${d}" --warmup 3 --repeat 20 \
      --timeout 900
  done
done

# Appendix additional inference results (large couplings): n = 16384, d = 3, 64, 3072
for d in 3 64 3072; do
  env "${RUN_ENV[@]}" python -m benchmarks.bench_large_coupling pair --n 16384 --dimension "$d" --seed 20260924 \
    --source-root "$SOLVER" --output "$OUT/large_coupling/A5fs_large_coupling_n16384_d${d}" --warmup 1 --repeat 5 \
    --timeout 900
done
