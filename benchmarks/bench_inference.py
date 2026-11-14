"""
Inference benchmark: batches of independent entropic OT problems solved to a tolerance.

USE CASE: inference
    An application hands over B independent OT problems at once and needs every one of them
    solved to a marginal tolerance before it uses the result: the cell problems of a
    domain-decomposition solver, detection association between two video frames, the comparison
    of two windows of detections, synthetic point clouds.

Modes (paper place in brackets):
    table2        [Table 2] DrainSinkhorn, OTT-JAX, POT and GeomLoss on the seven workloads.
    paths         [Table 3] Execution paths of DrainSinkhorn: indexed run to D_max, resident run to
                  D_max with checks, resident run to D_max without checks, resident with release,
                  indexed with release, masked.
    first-call    [Appendix, first call] First call of each method in a fresh process; block 0 starts
                  from empty compile caches, later blocks keep the on-disk caches.
    cap           [Appendix, iteration budget] Caps 500, 1000, 2000, 4000.
    tolerance     [Appendix, tolerance table] tau in {3e-5, 1e-4, 3e-4, 1e-3}, cap raised fivefold.
    check-every   [Appendix, tolerance table] DrainSinkhorn checking every q = 1, 2, 5, 10, 20 iterations.
    regroup       [Appendix, depth heterogeneity] The same instances regrouped by depth
                  (inputs from prepare_inputs.py regroup).
    point-clouds  [Point-cloud sweep] Synthetic clouds, d = 2, 3, 4, n = 16..512, B = 1, 16, 1024.
    grids         [Appendix, regular grids] Separable DrainSinkhorn against LogSinkhornGPU's cell solver.
    large         [Appendix, single large problems] One problem, N = 1024..16384, d = 3, 64, 3072,
                  DrainSinkhorn against FlashSinkhorn, OTT-JAX and POT.
    audit         [Appendix, FP64 audit] One untimed solve per method, residuals evaluated in FP64.

Workloads (prepare_inputs.py writes them under --data):
    dd-t4, dd-t8, dd-t16      domain-decomposition cells, 4x4, 8x8, 16x16 tiles of 64x64 images,
                              shared support, eps 0.01, cap 2000 (dd-t4) or 500
    mot-b16, mot-b32, mot-b64 MOT17 adjacent-frame association, padded to 16, 32, 64, eps 0.05, cap 500
    mot-win                   64 pairs of MOT17 detection windows of 1024 points, eps 0.05, cap 500

Compared methods (each runs as released):
    drain      DrainSinkhorn solve_batch, default route
    ott        OTT-JAX jit(vmap(Sinkhorn)), lse_mode, L1 error checked every check interval
    pot        POT ot.batch.solve_batch(solver="log_sinkhorn")
    geomloss   GeomLoss ot.solve_batch (epsilon annealing; its step count is set per workload)
    separable, logsinkhorn, flash and the execution paths of DrainSinkhorn: see METHODS below.

Cost convention: C_ij = s * ||x_i - y_j||^2 (s = 1 except the point-cloud sweep, s = 1/d).
Every method returns potentials that absorb the marginals, P_ij = exp((f_i + g_j - C_ij) / eps);
methods whose potentials are relative to a (x) b get eps * log(a) and eps * log(b) added.

Stopping: tolerance tau = 1e-4 on each instance's marginal residual, checked every 5 iterations,
up to the workload's cap. POT stops the whole batch on the L2 norm of its row residual, so it gets
tau / sqrt(n); OTT-JAX stops each instance on the L1 norm of its residual.

Accuracy gate: every timed call is followed by the same FP32 consumer, which rebuilds the plan from
f and g in row chunks and computes each instance's two-sided marginal L1 residual
max(|P 1 - a|_1, |P^T 1 - b|_1). A call passes when every instance is at most 2e-3. A method that
fails is marked in the output, not counted as a loss (analyze.py leaves its ratios out).

Timing: wall clock, torch.cuda.synchronize() before and after, from the inputs on the device to the
consumer's checked output; each method's own preparation (cost matrices, padding, layout, DLPack
transfer) is inside. CUDA events split the solve from the consumer. Each method runs in its own
fresh process. Outer blocks rotate the order of the methods; in each block a method runs --warmup
untimed calls, then --calls timed calls, and the block keeps their median. analyze.py pairs the
methods per block and reports medians, ranges and bootstrap intervals over blocks.

Output: OUT/results.csv, one row per (cell, block, method); audit mode writes OUT/audit.csv.

Usage (from the DrainSinkhorn root, after prepare_inputs.py dd and mot17):
    python benchmarks/bench_inference.py table2 --data data --out results/table2
    python benchmarks/bench_inference.py table2 --workloads mot-b16 --blocks 2 --calls 3 --out /tmp/t2
    python benchmarks/bench_inference.py paths --data data --out results/paths
    python benchmarks/bench_inference.py point-clouds --dims 2 --sizes 16 64 --out results/pc
    python benchmarks/bench_inference.py large --sizes 1024 4096 --dims 3 64 3072 --out results/large
    python benchmarks/analyze.py results/table2/results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
GATE = 2e-3          # two-sided marginal L1 per instance
TOLERANCE = 1e-4
CHECK_EVERY = 5

# ----------------------------------------------------------------------------
# Workloads
# ----------------------------------------------------------------------------
WORKLOADS = {
    # name: (file under --data, epsilon, cap)
    "dd-t4": ("domain_decomposition/domain_decomposition_tile_04.npz", 0.01, 2000),
    "dd-t8": ("domain_decomposition/domain_decomposition_tile_08.npz", 0.01, 500),
    "dd-t16": ("domain_decomposition/domain_decomposition_tile_16.npz", 0.01, 500),
    "mot-b16": ("mot17/mot17_association_bucket_016.npz", 0.05, 500),
    "mot-b32": ("mot17/mot17_association_bucket_032.npz", 0.05, 500),
    "mot-b64": ("mot17/mot17_association_bucket_064.npz", 0.05, 500),
    "mot-win": ("mot17/mot17_window_b64_n1024.npz", 0.05, 500),
}
RESIDENT_WORKLOADS = ("dd-t4", "dd-t8", "mot-b16", "mot-b32", "mot-b64")  # one instance fits on chip
INDEXED_WORKLOADS = ("dd-t16", "mot-win")

# GeomLoss 0.3.1 has no tolerance stop: max_iter sets the length of its epsilon-annealing schedule.
# These are the smallest counts on the grid 500..40000 whose output passes the gate
# (inference_checks.py geomloss-steps).
GEOMLOSS_STEPS = {"dd-t4": 40000, "dd-t8": 5000, "dd-t16": 1000, "mot-b16": 15000,
                  "mot-b32": 15000, "mot-b64": 5000, "mot-win": 3000}


@dataclass
class Problem:
    """B independent problems with squared-Euclidean cost s * ||x_i - y_j||^2."""
    x: torch.Tensor            # (B, n, d)
    y: torch.Tensor            # (B, m, d)
    a: torch.Tensor            # (B, n)
    b: torch.Tensor            # (B, m)
    eps: float
    cost_scale: float = 1.0
    shared_support: bool = False   # x and y are one support expanded over the batch (dd-*)
    consumer_chunk: int = 64
    barycentric: bool = False      # the consumer also maps x to its barycentric target (mot-win)


@dataclass
class Settings:
    tol: float = TOLERANCE
    cap: int = 500
    check: int = CHECK_EVERY


def load_npz(path, eps, device="cuda"):
    """A prepared workload file: dd (support_points, a, b), mot buckets (points, a, b), windows (points)."""
    with np.load(path) as z:
        arrays = {key: z[key] for key in z.files}
    tensor = lambda key: torch.as_tensor(arrays[key], dtype=torch.float32, device=device)
    a, b = tensor("a") if "a" in arrays else None, tensor("b") if "b" in arrays else None
    if "support_points" in arrays:
        support = tensor("support_points")
        x = y = support.unsqueeze(0).expand(a.shape[0], -1, -1)
        return Problem(x, y, a, b, eps, shared_support=True)
    x, y = tensor("source_points"), tensor("target_points")
    if a is None:  # detection windows: uniform weights, larger consumer chunk, barycentric output
        a = torch.full(x.shape[:2], 1.0 / x.shape[1], device=device)
        b = torch.full(y.shape[:2], 1.0 / y.shape[1], device=device)
        return Problem(x, y, a, b, eps, consumer_chunk=128, barycentric=True)
    return Problem(x, y, a, b, eps)


def synthetic_cloud(batch, n, dimension, regime, seed=20260924, device="cuda"):
    """Point-cloud sweep cell: Gaussian clouds; 'het' spreads scale and mass over the batch index."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(batch, n, dimension, generator=generator)
    y = torch.randn(batch, n, dimension, generator=generator)
    if regime == "het":  # the difficulty mix is fixed by batch index, not by measured depth
        y = y * torch.logspace(-0.7, 0.7, batch)[:, None, None]
        mass_scale = torch.logspace(-0.8, 0.8, batch)
    else:
        mass_scale = torch.ones(batch)
    a = torch.rand(batch, n, generator=generator).clamp_min_(1e-3).pow(mass_scale[:, None])
    b = torch.rand(batch, n, generator=generator).clamp_min_(1e-3).pow(mass_scale[:, None])
    a, b = a / a.sum(1, keepdim=True), b / b.sum(1, keepdim=True)
    return Problem(x.to(device), y.to(device), a.to(device), b.to(device), 0.1, cost_scale=1.0 / dimension)


def large_problem(n, dimension, seed=20260924):
    """One large coupling: Gaussian clouds, eps = 0.03 * median of a 128 x 128 sample of the cost."""
    torch.manual_seed(seed)
    x = torch.randn((1, n, dimension), device="cuda") / math.sqrt(dimension)
    y = torch.randn((1, n, dimension), device="cuda") / math.sqrt(dimension)
    sample = ((x[:, :128, None, :] - y[:, None, :128, :]) ** 2).sum(-1)
    eps = 0.03 * float(sample.median())
    a = torch.full((1, n), 1.0 / n, device="cuda")
    return Problem(x, y, a, a.clone(), eps)


def cost_chunk(p, start, stop):
    """FP32 cost rows [start, stop), by the norm expansion that POT and the fused kernels also use."""
    source = p.x[:, start:stop]
    return p.cost_scale * (source.square().sum(2, keepdim=True) + p.y.square().sum(2).unsqueeze(1)
                           - 2.0 * torch.bmm(source, p.y.transpose(1, 2)))


def consume(p, f, g):
    """The common FP32 consumer: plan from (f, g) in row chunks, marginals, transport cost and, for
    mot-win, the barycentric map. Returns each instance's two-sided marginal L1 residual."""
    batch, n = p.a.shape
    rows = torch.empty_like(p.a)
    cols = torch.zeros_like(p.b)
    transport = torch.zeros(batch, device=p.a.device)
    mapped = torch.empty_like(p.x) if p.barycentric else None
    for start in range(0, n, p.consumer_chunk):
        stop = min(start + p.consumer_chunk, n)
        cost = cost_chunk(p, start, stop)
        plan = torch.exp((f[:, start:stop, None] + g[:, None, :] - cost) / p.eps)
        rows[:, start:stop] = plan.sum(2)
        cols.add_(plan.sum(1))
        transport.add_((plan * cost).sum((1, 2)))
        if mapped is not None:
            mapped[:, start:stop] = torch.bmm(plan, p.y)
    if mapped is not None:
        mapped = mapped / p.a.clamp_min(1e-30).unsqueeze(2)
    return torch.maximum((rows - p.a).abs().sum(1), (cols - p.b).abs().sum(1))


def fp64_residuals(p, f, g, chunk=64):
    """Two-sided marginal L1 in FP64 on the returned (f, g). Both supports are translated by one common
    center (midpoint of the a- and b-weighted means) before the cost is formed, which avoids the
    cancellation of the FP32 norm expansion."""
    x, y, a, b = (t.double() for t in (p.x, p.y, p.a, p.b))
    center = 0.5 * ((x * a[..., None]).sum(1) / a.sum(1, keepdim=True)
                    + (y * b[..., None]).sum(1) / b.sum(1, keepdim=True))
    x, y = x - center[:, None], y - center[:, None]
    f, g = f.double(), g.double()
    rows = torch.empty_like(a)
    cols = torch.zeros_like(b)
    for start in range(0, x.shape[1], chunk):
        stop = min(start + chunk, x.shape[1])
        cost = p.cost_scale * (x[:, start:stop, None, :] - y[:, None, :, :]).square().sum(3)
        plan = torch.exp((f[:, start:stop, None] + g[:, None, :] - cost) / p.eps)
        rows[:, start:stop] = plan.sum(2)
        cols.add_(plan.sum(1))
    return torch.maximum((rows - a).abs().sum(1), (cols - b).abs().sum(1))


# ----------------------------------------------------------------------------
# Methods: make(name, problem, settings, options) -> solve() -> (f, g, iterations or None, route)
# ----------------------------------------------------------------------------
def _drainsinkhorn():
    sys.path.insert(0, str(ROOT / "src"))
    import drainsinkhorn
    return drainsinkhorn


# DrainSinkhorn execution paths (Table 3). The private keywords select one path of the same solver.
PATHS = {
    "drain": {},
    "resident-release": {"_route": "resident"},
    "resident-dmax-checked": {"_route": "resident", "_resident_mode": "static_checked"},
    "resident-dmax": {"_route": "resident", "_resident_mode": "static_fixed"},
    "indexed-release": {"_route": "geometry", "completion": "active"},
    "indexed-dmax": {"_route": "geometry", "completion": "static"},
    "masked": {"_route": "geometry", "completion": "masked"},
}


def make_drain(p, s, path="drain", separable=False, diagnostics=False):
    ds = _drainsinkhorn()
    keywords = dict(PATHS[path], geometry_execution="separable") if separable else dict(PATHS[path])
    side = math.isqrt(p.x.shape[1])  # separable: dd tiles are side x side grids
    scale = math.sqrt(p.cost_scale)

    def geometry():
        x, y = (p.x, p.y) if scale == 1.0 else (p.x * scale, p.y * scale)
        if separable:
            return ds.SquaredEuclideanGeometry(x, y, grid_shapes=((side, side), (side, side)))
        if p.shared_support:
            return ds.prepare_geometry(x, y, shared_source=True)
        return ds.SquaredEuclideanGeometry(x, y)

    def run(**extra):
        return ds.solve_batch(geometry(), p.a, p.b, p.eps, tolerance=s.tol, max_iterations=s.cap,
                              check_every=s.check, output="potentials", diagnostics=diagnostics,
                              **{**keywords, **extra})

    if "_resident_mode" in keywords:
        # Runs to D_max, the depth of the slowest instance, taken from one untimed run with release.
        reference = run(_resident_mode="active")
        keywords["_static_steps"] = int(reference.iterations_per_problem.max())

    def solve():
        result = run()
        return result.f, result.g, result.iterations_per_problem, result.backend
    return solve


def make_pot(p, s):
    import ot

    def solve():
        cost = ot.batch.dist_batch(p.x, p.y, metric="sqeuclidean")
        if p.cost_scale != 1.0:
            cost = cost * p.cost_scale
        # POT stops on the L2 norm of the row residual; ||r||_1 <= sqrt(n) ||r||_2, so tau / sqrt(n)
        # cannot stop before the common L1 gate would.
        solved = ot.batch.solve_batch(M=cost, reg=p.eps, a=p.a, b=p.b, max_iter=s.cap,
                                      tol=s.tol / math.sqrt(p.a.shape[1]), solver="log_sinkhorn",
                                      reg_type="entropy", grad="detach")
        log_u, log_v = solved.potentials
        steps = torch.full((p.a.shape[0],), int(solved.log["n_iter"]) + 1, device=p.a.device)
        return p.eps * log_u, p.eps * log_v, steps, "pot"
    return solve


def make_ott(p, s, return_iterations=True):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # PyTorch and JAX share the GPU
    import jax
    # JAX's default GPU matmul precision may use TF32; the consumer evaluates the cost in full FP32.
    jax.config.update("jax_default_matmul_precision", "highest")
    from ott.geometry import pointcloud
    from ott.problems.linear import linear_problem
    from ott.solvers.linear import sinkhorn

    # Tolerance runs: min_iterations=0, so OTT stops each instance as soon as its L1 error passes.
    solver = sinkhorn.Sinkhorn(lse_mode=True, threshold=s.tol, norm_error=1, inner_iterations=s.check,
                               min_iterations=0, max_iterations=s.cap, implicit_diff=None)

    def one(x, y, a, b):
        geom = pointcloud.PointCloud(x, y, epsilon=p.eps, scale_cost=1.0 / p.cost_scale)
        out = solver(linear_problem.LinearProblem(geom, a=a, b=b))
        return (out.f, out.g, out.n_iters) if return_iterations else (out.f, out.g)
    compiled = jax.jit(jax.vmap(one))

    def solve():
        # DLPack keeps the inputs on the GPU; contiguous() materializes the shared dd support.
        inputs = [jax.dlpack.from_dlpack(t.contiguous()) for t in (p.x, p.y, p.a, p.b)]
        out = compiled(*inputs)
        for value in out:
            value.block_until_ready()
        f, g = torch.from_dlpack(out[0]), torch.from_dlpack(out[1])
        return f, g, (torch.from_dlpack(out[2]) if return_iterations else None), "ott"
    return solve


def make_geomloss(p, s, steps):
    from geomloss import ot

    def solve():
        x, y = p.x, p.y
        cost = p.cost_scale * (x.square().sum(2, keepdim=True) + y.square().sum(2).unsqueeze(1)
                               - 2.0 * torch.bmm(x, y.transpose(1, 2)))
        solved = ot.solve_batch(cost, reg=p.eps, a=p.a, b=p.b, max_iter=steps)
        # GeomLoss potentials are relative to a (x) b.
        return (solved.potential_a + p.eps * p.a.log(), solved.potential_b + p.eps * p.b.log(), None,
                "geomloss")
    return solve


def make_logsinkhorn(p, s):
    """LogSinkhornGPU's CUDA image solver (the cell solver of the GPU domain decomposition code)."""
    import LogSinkhornGPU
    batch, n = p.a.shape
    side = math.isqrt(n)
    grid = p.x.reshape(batch, side, side, 2)
    axes = (grid[:, :, 0, 0].contiguous(), grid[:, 0, :, 1].contiguous())
    if s.cap % s.check:
        raise ValueError("LogSinkhornGPU advances in check-interval chunks; cap must be a multiple")

    def solve():
        solver = LogSinkhornGPU.LogSinkhornCudaImageOffset(
            p.a.reshape(batch, side, side), p.b.reshape(batch, side, side), (axes, axes), p.eps,
            max_error=s.tol, max_error_rel=True, max_iter=s.cap, inner_iter=s.check)
        solver.iterate_until_max_error()  # stops the whole batch on its aggregate L1 error
        # Its plan is exp((alpha + beta - C) / eps) * a * b: absorb the reference measures.
        f = solver.alpha.reshape_as(p.a) + p.eps * p.a.log()
        g = solver.beta.reshape_as(p.b) + p.eps * p.b.log()
        return f, g, torch.full((batch,), int(solver.Niter), device=p.a.device), "logsinkhorn"
    return solve


def make_flash(p, s):
    from flash_sinkhorn import SamplesLoss
    # FlashSinkhorn's own early stop: max |change of the potentials| < tau * eps, checked every 5.
    loss = SamplesLoss(loss="sinkhorn", p=2, debias=False, potentials=True, backend="symmetric",
                       normalize=False, half_cost=False, use_epsilon_scaling=False, eps=p.eps,
                       n_iters=s.cap, allow_tf32=False, autotune=True, threshold=s.tol * p.eps,
                       inner_iterations=s.check)

    def solve():
        f, g = loss(p.a, p.x, p.b, p.y)
        return f + p.eps * p.a.log(), g + p.eps * p.b.log(), None, "flash"
    return solve


def make_method(name, p, s, workload=""):
    if name in PATHS:
        return make_drain(p, s, path=name)
    if name == "drain-diag":  # the point-cloud sweep ran DrainSinkhorn with its default diagnostics=True
        return make_drain(p, s, diagnostics=True)
    if name == "separable":
        return make_drain(p, s, separable=True)
    if name.startswith("drain-q"):  # check-every mode: drain-q<q>
        return make_drain(p, Settings(s.tol, s.cap, int(name[len("drain-q"):])))
    if name == "pot":
        return make_pot(p, s)
    if name == "ott":
        return make_ott(p, s)
    if name == "geomloss":
        return make_geomloss(p, s, GEOMLOSS_STEPS[workload])
    if name == "logsinkhorn":
        return make_logsinkhorn(p, s)
    if name == "flash":
        return make_flash(p, s)
    raise ValueError(f"unknown method {name}")


# ----------------------------------------------------------------------------
# One method in one fresh process
# ----------------------------------------------------------------------------
def build_problem(cell):
    if cell["kind"] == "file":
        return load_npz(cell["path"], cell["eps"])
    if cell["kind"] == "cloud":
        return synthetic_cloud(cell["batch"], cell["n"], cell["dimension"], cell["regime"])
    return large_problem(cell["n"], cell["dimension"])


def timed_call(p, solve):
    """One call from the inputs on the device to the consumer's checked output."""
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    torch.cuda.synchronize()
    start = time.perf_counter()
    events[0].record()
    f, g, steps, route = solve()
    events[1].record()
    residual = consume(p, f, g)
    events[2].record()
    worst = float(residual.max())  # the gate reads one value back
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return dict(seconds=seconds, solve_ms=events[0].elapsed_time(events[1]),
                consumer_ms=events[1].elapsed_time(events[2]), worst=worst,
                passed=math.isfinite(worst) and worst <= GATE), residual, steps, route


def run_arm(spec):
    torch.backends.cuda.matmul.allow_tf32 = False  # every method and the consumer see full-FP32 costs
    cell, s = spec["cell"], Settings(**spec["settings"])
    p = build_problem(cell)
    solve = make_method(spec["method"], p, s, cell.get("workload", ""))
    if spec["mode"] == "audit":
        f, g, steps, route = solve()
        residual = fp64_residuals(p, f, g).cpu()
        return dict(instances=residual.numel(), passed=int((residual <= GATE).sum()),
                    within_tol=int((residual <= s.tol).sum()), median_l1=float(residual.median()),
                    p95_l1=float(torch.quantile(residual, 0.95)), max_l1=float(residual.max()), route=route)
    if spec["mode"] == "large":
        return run_large_arm(p, solve, spec)
    out = {}
    if spec["first_call"]:
        out["first_call_s"] = timed_call(p, solve)[0]["seconds"]
    for _ in range(spec["warmup"]):
        timed_call(p, solve)
    calls = []
    for index in range(spec["calls"]):
        record, residual, steps, route = timed_call(p, solve)
        calls.append(record)
        if index == 0:  # outputs repeat across calls; keep the per-instance view of the first
            residual = residual.cpu()
            out.update(instances=residual.numel(), within_tol=float((residual <= s.tol).float().mean()),
                       median_l1=float(residual.median()), route=route)
            if steps is not None:
                steps = steps.cpu().float()
                out.update(median_iterations=float(steps.median()), max_iterations=int(steps.max()),
                           at_cap=int((steps >= s.cap).sum()))
    out.update(median_ms=1e3 * statistics.median(c["seconds"] for c in calls),
               solve_ms=statistics.median(c["solve_ms"] for c in calls),
               consumer_ms=statistics.median(c["consumer_ms"] for c in calls),
               max_l1=max(c["worst"] for c in calls), passed=all(c["passed"] for c in calls))
    return out


def run_large_arm(p, solve, spec):
    """Single large problem: solver call only (the FP64 check is outside the timer)."""
    def call():
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = solve()
        torch.cuda.synchronize()
        return time.perf_counter() - start, out

    first_seconds, (f, g, _, route) = call()
    first = float(large_fp64_residual(p, f, g))
    for _ in range(spec["warmup"]):
        call()
    times = []
    for _ in range(spec["calls"]):
        seconds, (f, g, _, _) = call()
        times.append(seconds)
    final = float(large_fp64_residual(p, f, g))
    return dict(first_call_s=first_seconds, median_ms=1e3 * statistics.median(times), max_l1=max(first, final),
                passed=max(first, final) <= GATE, instances=1, route=route)


def large_fp64_residual(p, f, g, chunk=128):
    """Both marginals of one large coupling rebuilt in FP64 from the returned potentials."""
    x, y, f, g = p.x[0].double(), p.y[0].double(), f[0].double(), g[0].double()
    y2 = (y * y).sum(1)
    rows = torch.empty(x.shape[0], dtype=torch.float64, device=x.device)
    cols = torch.zeros(y.shape[0], dtype=torch.float64, device=x.device)
    for start in range(0, x.shape[0], chunk):
        xx = x[start:start + chunk]
        cost = (xx * xx).sum(1)[:, None] + y2[None] - 2 * (xx @ y.T)
        plan = torch.exp((f[start:start + chunk, None] + g[None] - cost) / p.eps)
        rows[start:start + chunk] = plan.sum(1)
        cols += plan.sum(0)
    return max(float((rows - p.a[0].double()).abs().sum()), float((cols - p.b[0].double()).abs().sum()))


# ----------------------------------------------------------------------------
# Modes: the cells and methods of each paper place
# ----------------------------------------------------------------------------
@dataclass
class Mode:
    methods: tuple
    warmup: int = 3
    blocks: int = 10
    calls: int = 20


MODES = {
    "table2": Mode(("drain", "ott", "pot", "geomloss")),
    "paths": Mode(("drain",)),  # methods depend on the workload, see cells_for
    "first-call": Mode(("drain", "pot", "ott"), blocks=6, calls=5),
    "cap": Mode(("pot", "drain")),
    "tolerance": Mode(("drain", "pot", "ott"), blocks=5, calls=10),
    "check-every": Mode(tuple(f"drain-q{q}" for q in (1, 2, 5, 10, 20)), blocks=5, calls=10),
    "regroup": Mode(("resident-release", "resident-dmax-checked", "pot")),
    "point-clouds": Mode(("drain-diag", "ott", "pot"), blocks=3, calls=10),
    "grids": Mode(("logsinkhorn", "separable")),
    "large": Mode(("drain", "flash", "ott", "pot"), blocks=1),
    "audit": Mode(("drain", "pot", "geomloss", "ott"), warmup=0, blocks=1, calls=0),
}
DEFAULT_WORKLOADS = {
    "cap": ("dd-t4", "mot-b16", "mot-b32"),
    "tolerance": ("dd-t4", "mot-b16"),
    "check-every": ("dd-t4", "mot-b16"),
    "regroup": ("dd-t4", "mot-b16", "mot-b32"),
    "grids": ("dd-t4", "dd-t8", "dd-t16"),
}


def file_cell(name, workload, data, path=None):
    file, eps, cap = WORKLOADS[workload]
    return dict(name=name, kind="file", workload=workload, path=str(path or Path(data) / file), eps=eps), cap


def cells_for(args):
    """[(cell, settings, methods)] for one mode."""
    mode, out = args.mode, []
    workloads = args.workloads or DEFAULT_WORKLOADS.get(mode, tuple(WORKLOADS))
    methods = tuple(args.methods) if args.methods else MODES[mode].methods
    if mode == "point-clouds":
        for d in args.dims or (2, 3, 4):
            for n in args.sizes or (16, 32, 64, 96, 128, 256, 512):
                shapes = [(16, "hom"), (16, "het"), (1024, "hom"), (1024, "het")]
                shapes += [(1, "hom")] if n in (16, 64, 128, 512) else []
                for batch, regime in shapes:
                    if args.batches and batch not in args.batches:
                        continue
                    cell = dict(name=f"pg_d{d}_n{n}_b{batch}_{regime}", kind="cloud", batch=batch, n=n,
                                dimension=d, regime=regime)
                    out.append((cell, Settings(cap=4000), methods))
        return out
    if mode == "large":
        for n in args.sizes or (1024, 4096, 16384):
            for d in args.dims or (3, 64, 3072):
                cell = dict(name=f"n{n}_d{d}", kind="large", n=n, dimension=d)
                out.append((cell, Settings(cap=500), methods))
        return out
    for workload in workloads:
        if mode == "regroup":
            folder = Path(args.data) / "regroup" / f"{workload}_b{args.group_size}"
            for path in sorted(folder.glob("*.npz")):
                cell, cap = file_cell(f"{workload}_b{args.group_size}/{path.stem}", workload, args.data, path)
                out.append((cell, Settings(cap=cap), methods))
            continue
        cell, cap = file_cell(workload, workload, args.data)
        if mode == "paths" and not args.methods:
            ladder = (("resident-release", "resident-dmax-checked", "resident-dmax", "indexed-release",
                       "indexed-dmax") if workload in RESIDENT_WORKLOADS else ("indexed-release", "masked",
                                                                               "indexed-dmax"))
            out.append((cell, Settings(cap=cap), ("drain",) + ladder))
        elif mode == "cap":
            for limit in (500, 1000, 2000, 4000):
                out.append((dict(cell, name=f"{workload}/cap{limit:04d}"), Settings(cap=limit), methods))
        elif mode == "tolerance":
            for tol in (3e-5, 1e-4, 3e-4, 1e-3):
                out.append((dict(cell, name=f"{workload}/tol{tol:g}"), Settings(tol=tol, cap=5 * cap), methods))
        elif mode == "audit" and workload in ("dd-t4", "dd-t8", "dd-t16") and args.with_grids:
            out.append((cell, Settings(cap=cap), methods + ("separable", "logsinkhorn")))
        else:
            out.append((cell, Settings(cap=cap), methods))
    return out


FIELDS = ("experiment", "cell", "block", "position", "method", "median_ms", "solve_ms", "consumer_ms",
          "first_call_s", "max_l1", "passed", "instances", "within_tol", "median_l1", "median_iterations",
          "max_iterations", "at_cap", "route", "error")
AUDIT_FIELDS = ("cell", "method", "instances", "passed", "within_tol", "median_l1", "p95_l1", "max_l1",
                "route", "error")


def launch(spec, env):
    """Run one method in a fresh process; its result is the last stdout line starting with RESULT."""
    command = [sys.executable, str(Path(__file__).resolve()), "_arm", json.dumps(spec)]
    done = subprocess.run(command, env=env, capture_output=True, text=True)
    for line in reversed(done.stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    lines = (done.stderr or done.stdout).strip().splitlines()
    return {"error": lines[-1] if lines else f"exit code {done.returncode}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=tuple(MODES) + ("_arm",))
    parser.add_argument("spec", nargs="?", help=argparse.SUPPRESS)
    parser.add_argument("--data", default="data", help="prepared inputs (prepare_inputs.py)")
    parser.add_argument("--out", default="results", help="output directory")
    parser.add_argument("--workloads", nargs="+", choices=tuple(WORKLOADS))
    parser.add_argument("--methods", nargs="+", help="override the mode's methods")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--calls", type=int, help="timed calls per method and block")
    parser.add_argument("--dims", type=int, nargs="+", help="point-clouds, large: dimensions")
    parser.add_argument("--sizes", type=int, nargs="+", help="point-clouds, large: points per side")
    parser.add_argument("--batches", type=int, nargs="+", help="point-clouds: batch sizes")
    parser.add_argument("--group-size", type=int, default=32, help="regroup: 32 or 1024")
    parser.add_argument("--with-grids", action="store_true", help="audit: add separable and LogSinkhornGPU on dd-*")
    args = parser.parse_args()
    if args.mode == "_arm":
        print("RESULT " + json.dumps(run_arm(json.loads(args.spec))), flush=True)
        return

    mode = MODES[args.mode]
    warmup = mode.warmup if args.warmup is None else args.warmup
    blocks = mode.blocks if args.blocks is None else args.blocks
    calls = mode.calls if args.calls is None else args.calls
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if args.mode == "first-call":
        cache = out_dir / "compile_cache"
        shutil.rmtree(cache, ignore_errors=True)  # block 0 starts with empty compile caches
        env.update(TRITON_CACHE_DIR=str(cache / "triton"), TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
                   JAX_COMPILATION_CACHE_DIR=str(cache / "jax"))
    audit = args.mode == "audit"
    path = out_dir / ("audit.csv" if audit else "results.csv")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=AUDIT_FIELDS if audit else FIELDS, extrasaction="ignore")
        writer.writeheader()
        for cell, settings, methods in cells_for(args):
            for block in range(blocks):
                shift = block % len(methods)
                order = methods[shift:] + methods[:shift]
                for position, method in enumerate(order):
                    if args.mode == "large" and args.calls is None:  # 3 warm-up and 20 timed calls, 1 and 5 at N = 16384
                        warmup, calls = (1, 5) if cell["n"] >= 16384 else (3, 20)
                    spec = dict(mode=args.mode, cell=cell, method=method, settings=vars(settings),
                                warmup=warmup, calls=calls, first_call=args.mode in ("first-call", "point-clouds"))
                    row = dict(experiment=args.mode, cell=cell["name"], block=block, position=position,
                               method=method, **launch(spec, env))
                    writer.writerow(row)
                    stream.flush()
                    shown = {k: row.get(k) for k in ("cell", "block", "method", "median_ms", "max_l1", "passed",
                                                      "error") if row.get(k) is not None}
                    print(json.dumps(shown), flush=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
