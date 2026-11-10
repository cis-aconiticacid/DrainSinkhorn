"""Time a fixed-iteration training layer alone, every method against the same FP64 map (Table 1).

  python -m benchmarks.bench_layer mhc   ...   Table 1(b): mHC Birkhoff projection, 20 iterations,
                                               forward and forward+backward (benchmarks/mhc/layer.py)
  python -m benchmarks.bench_layer ota   ...   Table 1(a): OTA label assignment, 50 iterations
                                               (benchmarks/ota/layer.py)
  python -m benchmarks.bench_layer patch ...   Table 1(c), alone: GeoTransformer patch matching, 100 iterations
                                               (benchmarks/patch/layer.py)

Each method runs in its own process; outer blocks rotate the method order on one GPU. The arguments after the
task are those of the task's ``cell`` command (``python -m benchmarks.bench_layer <task> --help``).
"""

import importlib
import sys

TASKS = {"mhc": "benchmarks.mhc.layer", "ota": "benchmarks.ota.layer", "patch": "benchmarks.patch.layer"}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in TASKS:
        sys.exit(__doc__)
    task = sys.argv[1]
    sys.argv = [f"bench_layer {task}", "cell", *sys.argv[2:]]
    importlib.import_module(TASKS[task]).main()


if __name__ == "__main__":
    main()
