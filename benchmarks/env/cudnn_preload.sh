#!/usr/bin/env bash
# OTT-JAX next to PyTorch needs the cuDNN of the Python environment (pip package nvidia-cudnn) preloaded;
# without it JAX picks up an incompatible cuDNN. Source this before a run with OTT-JAX (or DM-Count) methods:
#   source benchmarks/env/cudnn_preload.sh [PYTHON]
python_bin=${1:-python}
cudnn_dir=$("$python_bin" -c 'import pathlib, sysconfig; print(pathlib.Path(sysconfig.get_path("purelib")) / "nvidia" / "cudnn" / "lib")')
if [[ ! -f "$cudnn_dir/libcudnn.so.9" ]]; then
  echo "libcudnn.so.9 not found in $cudnn_dir" >&2
  return 1 2>/dev/null || exit 1
fi
export LD_PRELOAD="$cudnn_dir/libcudnn.so.9${LD_PRELOAD:+ $LD_PRELOAD}"
export LD_LIBRARY_PATH="$cudnn_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
