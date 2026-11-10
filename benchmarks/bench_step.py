"""Time whole training steps with each OT implementation inside the model.

  python -m benchmarks.bench_step mhc     ...  mHC GPT optimizer step, --mode eager or graph
                                               (Table "Whole training steps"; benchmarks/mhc/step.py)
  python -m benchmarks.bench_step ota     ...  OTA assignment inside the official training step: its share
                                               of the step (Table 1(a), last column; benchmarks/ota/layer.py)
  python -m benchmarks.bench_step patch   ...  GeoTransformer inference and training steps, OT timed inside
                                               the model (Table 1(c), in model; benchmarks/patch/e2e_geotransformer.py)
  python -m benchmarks.bench_step dmcount ...  DM-Count training step and its OT loss alone
                                               (Table "Whole training steps"; benchmarks/dmcount/step.py)

The arguments after the task are those of the task's script (``python -m benchmarks.bench_step <task> --help``).
"""

import importlib
import sys

TASKS = {"mhc": ("benchmarks.mhc.step", "cell"), "ota": ("benchmarks.ota.layer", "step-share"),
         "patch": ("benchmarks.patch.e2e_geotransformer", None), "dmcount": ("benchmarks.dmcount.step", "cell")}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in TASKS:
        sys.exit(__doc__)
    task = sys.argv[1]
    module, action = TASKS[task]
    sys.argv = [f"bench_step {task}", *([action] if action else []), *sys.argv[2:]]
    importlib.import_module(module).main()


if __name__ == "__main__":
    main()
