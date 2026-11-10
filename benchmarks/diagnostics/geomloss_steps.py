"""Smallest GeomLoss ot_batch annealing-step count that passes the common gate, per Table 2 workload.

GeomLoss 0.3.1 ot.solve_batch has no tolerance stop; max_iter sets the length of its epsilon-annealing
schedule. Table 2 used per-workload counts (max_iter_by_case in the frozen manifests). For each workload
manifest this script runs the unmodified adapter at a grid of step counts, applies the task's own
consumer (the common two-sided l1 gate of 2e-3), and records pass/fail, the worst l1, and the median
time of a few calls, so the counts used in Table 2 can be compared with the smallest passing count.

Usage (controller root on PYTHONPATH):
  python geomloss_steps_sweep.py --output out.json [--steps 500,1000,...] [--repeat 3] MANIFEST.json [...]
"""

from __future__ import annotations

import argparse
import importlib
import json
import statistics
import time
from pathlib import Path

import torch

from benchmarks.bench_solve import _read_manifest

DEFAULT_STEPS = "500,1000,2000,3000,5000,7500,10000,15000,20000,30000,40000"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifests", nargs="+")
    parser.add_argument("--steps", default=DEFAULT_STEPS)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--data-root", default="data", help="replaces @DATA@ in the manifests")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    from benchmarks.backends import geomloss_native

    rows = []
    for path in args.manifests:
        manifest = _read_manifest(Path(path), {"@DATA@": args.data_root})
        task = manifest["tasks"][0]
        used = next(b for b in manifest["backends"] if b["id"] == "geomloss_ot_batch")["config"]
        module = importlib.import_module(task["module"])
        config = task["config"]
        request = module.build_request(config, device=device, rank=0, world_size=1)
        request.validate()
        grid = sorted(set(int(s) for s in args.steps.split(",")))
        cells = []
        for steps in grid:
            backend = geomloss_native.create_backend({"mode": "ot_batch", "max_iter": steps}, device=device)
            times = []
            for _ in range(args.repeat + 1):
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = backend.solve(request)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
            quality = module.consume_and_validate(request, result, config)
            cells.append({"steps": steps, "quality_pass": bool(quality.get("quality_pass")),
                          "maximum_marginal_l1": quality.get("maximum_marginal_l1"),
                          "median_seconds": statistics.median(times[1:])})
            print(json.dumps({"task": task["id"], **cells[-1]}), flush=True)
            del result
        passing = [c["steps"] for c in cells if c["quality_pass"]]
        rows.append({"task": task["id"], "table2_config": used, "grid": cells,
                     "smallest_passing": min(passing) if passing else None,
                     "passes_monotone": passing == [c["steps"] for c in cells if c["steps"] >= (min(passing) if passing else 0)]})
    json.dump({"schema": "geomloss_steps_sweep_v1", "rows": rows, "steps": args.steps, "repeat": args.repeat,
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
               "geomloss": __import__("geomloss").__version__, "manifests": args.manifests},
              open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()
