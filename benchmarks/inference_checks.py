"""
Checks behind the inference tables. Not speed comparisons: each one answers one question about how a
method was run or how DrainSinkhorn executes.

Checks (paper place in brackets):
    geomloss-steps  [Table 2, GeomLoss column] GeomLoss 0.3.1 has no tolerance stop; max_iter sets the
                    length of its epsilon-annealing schedule. For each workload, run a grid of step
                    counts through the common consumer and report the smallest count that passes the
                    gate of 2e-3 (the counts in bench_inference.GEOMLOSS_STEPS) and its time.
    ott-niters      [Table 2, OTT-JAX column] Does returning n_iters slow OTT-JAX in tolerance mode?
                    Times the solver as benchmarked (f, g, n_iters) against the same solver returning
                    only f and g, alternating, in one process.
    profile         [Appendix, launches] One warmed mot-b16 call inside an NVTX range named
                    "profiled_solve", for Nsight Systems:
                        nsys profile --capture-range=nvtx --nvtx-capture=profiled_solve -o trace \\
                            python benchmarks/inference_checks.py profile --method drain --data data
                        nsys export --type sqlite trace.nsys-rep
                        python benchmarks/analyze.py nsys trace.sqlite
    occupancy       [Section 4, resident capacity] Registers, shared memory and the CUDA occupancy
                    limit of the resident kernel (programs per SM, times the SM count) for n = 16,
                    32, 64 and its three modes. A compiler query, not a timing.

Workloads, methods and the consumer are those of bench_inference.py.

Usage:
    python benchmarks/inference_checks.py geomloss-steps --data data --out results/checks
    python benchmarks/inference_checks.py ott-niters --data data --out results/checks
    python benchmarks/inference_checks.py occupancy --out results/checks
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import statistics
import sys
import time
from pathlib import Path

import torch

import bench_inference as bench

STEP_GRID = (500, 1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000, 30000, 40000)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return time.perf_counter() - start, out


def load(workload, data):
    file, eps, cap = bench.WORKLOADS[workload]
    return bench.load_npz(Path(data) / file, eps), bench.Settings(cap=cap)


def geomloss_steps(args):
    rows = []
    for workload in args.workloads:
        p, s = load(workload, args.data)
        for steps in STEP_GRID:
            solve = bench.make_geomloss(p, s, steps)
            seconds = []
            for _ in range(args.repeat + 1):  # the first call warms up
                elapsed, (f, g, _, _) = timed(solve)
                seconds.append(elapsed)
            worst = float(bench.consume(p, f, g).max())
            rows.append(dict(workload=workload, steps=steps, max_l1=worst, passed=worst <= bench.GATE,
                             median_ms=1e3 * statistics.median(seconds[1:])))
            print(json.dumps(rows[-1]), flush=True)
        passing = [r["steps"] for r in rows if r["workload"] == workload and r["passed"]]
        print(f"{workload}: smallest passing count {min(passing) if passing else None}, "
              f"used in Table 2: {bench.GEOMLOSS_STEPS[workload]}")
    write_rows(Path(args.out) / "geomloss_steps.csv", rows)


def ott_niters(args):
    rows = []
    for workload in args.workloads:
        p, s = load(workload, args.data)
        variants = {"with_n_iters": bench.make_ott(p, s), "without": bench.make_ott(p, s, return_iterations=False)}
        for _ in range(args.warmup):
            for solve in variants.values():
                solve()
        seconds = {name: [] for name in variants}
        for index in range(args.rounds):
            for name in (list(variants) if index % 2 == 0 else list(variants)[::-1]):
                seconds[name].append(timed(variants[name])[0])
        paired = [a / b for a, b in zip(seconds["with_n_iters"], seconds["without"])]
        rows.append(dict(workload=workload, with_n_iters_ms=1e3 * statistics.median(seconds["with_n_iters"]),
                         without_ms=1e3 * statistics.median(seconds["without"]),
                         ratio_median=statistics.median(paired), ratio_min=min(paired), ratio_max=max(paired)))
        print(json.dumps(rows[-1]), flush=True)
    write_rows(Path(args.out) / "ott_niters.csv", rows)


def profile(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    p, s = load("mot-b16", args.data)
    solve = bench.make_method(args.method, p, s, "mot-b16")
    for _ in range(3):
        solve()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push("profiled_solve")
    f, g, _, _ = solve()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    worst = float(bench.consume(p, f, g).max())
    print(json.dumps(dict(method=args.method, max_l1=worst, passed=worst <= bench.GATE)))


def occupancy(args):
    sys.path.insert(0, str(bench.ROOT / "src"))
    from drainsinkhorn._resident_triton import _adaptive_solve
    from triton.runtime import driver

    cuda = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
    query = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor
    query.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    rows = []
    for n in (16, 32, 64):
        torch.manual_seed(0)
        cost = torch.rand(8, n, n, device="cuda")
        a = torch.rand(8, n, device="cuda") + 0.1
        a = a / a.sum(1, keepdim=True)
        eps = torch.full((8,), 0.05, device="cuda")
        for mode in ("active", "static_checked", "static_fixed"):
            f, g, row, col = torch.empty_like(a), torch.empty_like(a), torch.empty_like(eps), torch.empty_like(eps)
            steps = torch.empty(8, device="cuda", dtype=torch.int64)
            passage = torch.empty_like(steps)
            compiled = _adaptive_solve[(8,)](
                cost, a, a, a.log(), a.log(), eps, f, g, row, col, steps, n, n, *cost.stride(), 500, 5, 1e-4, n, n,
                num_warps=4, EARLY_EXIT=mode == "active", CHECK_INSIDE=mode != "static_fixed",
                FIRST_PASS=None if mode == "active" else passage)
            threads = compiled.metadata.num_warps * driver.active.get_current_target().warp_size
            blocks = ctypes.c_int()
            query(ctypes.byref(blocks), ctypes.c_void_p(compiled.function), threads, compiled.metadata.shared)
            rows.append(dict(n=n, mode=mode, registers=compiled.n_regs, spills=compiled.n_spills,
                             shared_bytes=compiled.metadata.shared, threads=threads,
                             programs_per_sm=blocks.value, resident_programs=blocks.value * sm_count,
                             gpu=torch.cuda.get_device_name()))
            print(json.dumps(rows[-1]), flush=True)
    write_rows(Path(args.out) / "occupancy.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check", choices=("geomloss-steps", "ott-niters", "profile", "occupancy"))
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results/checks")
    parser.add_argument("--workloads", nargs="+", default=list(bench.WORKLOADS), choices=tuple(bench.WORKLOADS))
    parser.add_argument("--method", default="drain", help="profile: drain, ott or pot")
    parser.add_argument("--repeat", type=int, default=3, help="geomloss-steps: timed calls per count")
    parser.add_argument("--warmup", type=int, default=3, help="ott-niters")
    parser.add_argument("--rounds", type=int, default=20, help="ott-niters: alternating timed rounds")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    {"geomloss-steps": geomloss_steps, "ott-niters": ott_niters, "profile": profile,
     "occupancy": occupancy}[args.check](args)


if __name__ == "__main__":
    main()
