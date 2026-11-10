#!/usr/bin/env bash
# OTT-JAX arms need the venv cuDNN preloaded. Source this before bench_solve: source configure_cudnn_env.sh MANIFEST
# (BENCH_ROOT is the directory holding venv/, /opt/bench in benchmark.def).

manifest=${1:?source configure_cudnn_env.sh MANIFEST}
bench_root=${BENCH_ROOT:-/opt/bench}
venv_python="$bench_root/venv/bin/python"

needs_jax=$("$venv_python" - "$manifest" <<'PY'
import json
import sys

arms = json.load(open(sys.argv[1], encoding="utf-8"))["backends"]
print(int(any(arm["module"].endswith("ott_jax") for arm in arms)))
PY
)
if [[ "$needs_jax" != 1 ]]; then
  return 0
fi

cudnn_dir=$("$venv_python" - <<'PY'
import sysconfig
from pathlib import Path

print(Path(sysconfig.get_path("purelib")) / "nvidia" / "cudnn" / "lib")
PY
)
cudnn_so="$cudnn_dir/libcudnn.so.9"
if [[ ! -f "$cudnn_so" ]]; then
  printf 'OTT-JAX CUDA manifest requires the venv cuDNN library: %s\n' "$cudnn_so" >&2
  return 1
fi

case " ${LD_PRELOAD:-} " in
  *" $cudnn_so "*) ;;
  *) export LD_PRELOAD="$cudnn_so${LD_PRELOAD:+ $LD_PRELOAD}" ;;
esac
case ":${LD_LIBRARY_PATH:-}:" in
  *":$cudnn_dir:"*) ;;
  *) export LD_LIBRARY_PATH="$cudnn_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
esac
printf 'OTT-JAX cuDNN preloaded from %s\n' "$cudnn_so"
