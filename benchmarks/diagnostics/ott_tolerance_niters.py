"""Does returning n_iters slow OTT-JAX in the tolerance-mode inference workloads (Table 2)?

For each workload manifest, builds the request with the task module and times, in one process and in
alternating order:
  A  the unmodified adapter (adapters/ott_jax.py): jit(vmap(Sinkhorn)) returning f, g, n_iters;
  B  the same solver configuration returning only f, g.
It also records whether A and B return identical potentials. In tolerance mode the convergence check
decides when the loop stops, so B should not be faster; this measures it.

Usage (controller root on PYTHONPATH, cuDNN environment as in run_all.sh):
  python ott_tolerance_niters_diag.py --data-root DATA --output out.json MANIFEST.json [...]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

from benchmarks.bench_solve import _read_manifest


def _artifact(path: str, data_root: str) -> str:
    if os.path.exists(path):
        return path
    marker = "data/"
    return os.path.join(data_root, path[path.index(marker) + len(marker):]) if marker in path else path


def _variant_without_iters(adapter, request, epsilon):
    """The adapter's solver configuration (see _compiled_solve), returning only f and g."""
    n_iters = request.iterations or request.max_iterations
    solver = adapter.sinkhorn.Sinkhorn(
        lse_mode=True,
        threshold=float(request.tolerance or 0.0),
        norm_error=1,
        inner_iterations=request.check_every,
        min_iterations=n_iters if request.iterations is not None else 0,
        max_iterations=n_iters,
        implicit_diff=None,
    )
    if request.cost is not None:
        def one(cost, a, b):
            geom = adapter.geometry.Geometry(cost_matrix=cost, epsilon=epsilon, scale_cost=1.0)
            out = solver(adapter.linear_problem.LinearProblem(geom, a=a, b=b))
            return out.f, out.g
    else:
        def one(x, y, a, b):
            geom = adapter.pointcloud.PointCloud(x, y, epsilon=epsilon, scale_cost=1.0 / request.cost_scale,
                                                 batch_size=adapter.online_batch_size)
            out = solver(adapter.linear_problem.LinearProblem(geom, a=a, b=b))
            return out.f, out.g
    return adapter.jax.jit(adapter.jax.vmap(one))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifests", nargs="+")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    import importlib
    from benchmarks.backends import ott_jax
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    adapter = ott_jax.create_backend({}, device=device)
    rows = []
    for manifest_path in args.manifests:
        manifest = _read_manifest(Path(manifest_path), {"@DATA@": args.data_root})
        task = manifest["tasks"][0]
        config = dict(task["config"], artifact=_artifact(task["config"]["artifact"], args.data_root))
        module = importlib.import_module(task["module"])
        request = module.build_request(config, device=device, rank=0, world_size=1)
        request.validate()
        epsilon = ott_jax._epsilon(request.epsilon)
        arrays = (request.cost, request.a, request.b) if request.cost is not None else (request.x, request.y, request.a, request.b)
        if request.cost is not None and request.cost.ndim == 2:
            arrays = (request.cost.unsqueeze(0).expand(request.a.shape[0], -1, -1), request.a, request.b)
        solve_b = _variant_without_iters(adapter, request, epsilon)

        def run_a():
            return adapter.solve(request)

        def run_b():
            inputs = tuple(adapter.jax.dlpack.from_dlpack(t.contiguous()) for t in arrays)
            f, g = solve_b(*inputs)
            f.block_until_ready()
            g.block_until_ready()
            return torch.from_dlpack(f), torch.from_dlpack(g)

        def timed(fn):
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = fn()
            torch.cuda.synchronize()
            return time.perf_counter() - start, out

        for _ in range(args.warmup):
            run_a()
            run_b()
        times = {"A": [], "B": []}
        for index in range(args.rounds):
            for name in (("A", "B") if index % 2 == 0 else ("B", "A")):
                seconds, _ = timed(run_a if name == "A" else run_b)
                times[name].append(seconds)
        result_a = run_a()
        f_b, g_b = run_b()
        paired = [a / b for a, b in zip(times["A"], times["B"])]
        row = {"task": task["id"], "batch": int(request.a.shape[0]),
               "median_ms_A_with_n_iters": statistics.median(times["A"]) * 1e3,
               "median_ms_B_without": statistics.median(times["B"]) * 1e3,
               "ratio_A_over_B_median": statistics.median(paired),
               "ratio_A_over_B_min": min(paired), "ratio_A_over_B_max": max(paired),
               "max_abs_f_diff": float((result_a.f - f_b).abs().max()),
               "max_abs_g_diff": float((result_a.g - g_b).abs().max()),
               "iterations_max": int(result_a.iterations_per_problem.max()),
               "samples_ms": {k: [t * 1e3 for t in v] for k, v in times.items()}}
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "samples_ms"}), flush=True)
    json.dump({"schema": "ott_tolerance_niters_diag_v1", "rows": rows, "warmup": args.warmup,
               "rounds": args.rounds, "manifests": args.manifests, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(device), "ott": __import__("ott").__version__,
               "jax": adapter.jax.__version__, "controller_adapter": ott_jax.__file__},
              open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()
