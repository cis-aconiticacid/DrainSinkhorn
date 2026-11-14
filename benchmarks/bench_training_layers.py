"""
Training-layer benchmark: fixed-iteration Sinkhorn layers inside training, timed alone (Table 1).

USE CASE: training
    A layer runs a fixed number K of Sinkhorn iterations on a batch of small problems in every training
    step, and the model was trained with exactly that K-step map. A replacement has to compute the same
    map, not just any solution of the OT problem.

Layers (paper place in brackets):
    ota     [Table 1(a)] OTA label assignment: per image a (G+1) x A cost (G boxes plus background,
            A anchors, up to 34,000), 50 iterations, eps 0.1, column (anchor) potential first.
            One call assigns the 16 images of a training step, or a GPU's 2 with --call-size 2.
            Inputs: prepare_inputs.py ota.
    mhc     [Table 1(b)] mHC residual mixing: 4x4 (or 8x8) Birkhoff projections, 20 iterations of
            exp(logits) row then column normalization, forward and forward+backward. Inputs are
            captured from the mHC GPT (train_mhc_gpt.py, prepare_inputs.py mhc-select) or synthetic
            logits ~ N(0, sigma^2).
    patch   [Table 1(c), alone] GeoTransformer fine matching: per scan pair 256 patch problems of
            64 x 64 scores plus a dustbin row and column (learned score alpha), 100 iterations,
            eps 1, row potential first. Inputs: prepare_inputs.py patch-capture.
    memory  [Section 3.3, appendix memory] Peak memory above the inputs of one forward and backward:
            mHC n = 4 at B = 4096, 65536, 1048576, and the patch layer on captured pairs.

Compared methods (each runs as released; arms reproduce the official K-step map unless noted):
    ota:   ota_official (the official per-image loop with the unmodified SinkhornDistance),
           ota_padded (the same updates batched over one zero-padded tensor), drain, pot, ott_jax,
           ott_jax_bucketed (every call padded to the largest shape of the run, so JAX compiles once).
    mhc:   drain, drain_unchecked (input checks off), drain_graph (CUDA graph replay), pytorch (the
           reference loop under autograd), pytorch_compiled (torch.compile), pytorch_graphs
           (torch.compile mode="reduce-overhead"), triton_sinkhorn, triton_sinkhorn_graph,
           mhc_proj_sinkhorn (n = 4), tilelang and tilelang_graph (TileLang-mHC, n = 4; its backward
           is an implicit gradient at its output, not the gradient of the 20-step map),
           mhc_proj_newton (a different projection, n = 4; listed, not the same map).
    patch: geo_official (the unmodified LearnableLogOptimalTransport), drain (behind the same
           interface: each problem compacted to its valid rows and columns plus the dustbin), pot,
           ott_jax.
    Methods that update the other potential first run on the transposed problem, which gives the same
    map; initial potentials differ only by a constant, which does not change the plan.

Accuracy gate (untimed, in block 0): the output against the official map evaluated in FP64.
    ota:   max |pi - pi_FP64| <= 1e-4, and the share of anchors whose OTA assignment changes.
    mhc:   forward max abs error <= 1e-4 and relative L2 error of the input gradient <= 1e-3.
    patch: max |exp(out) - exp(out_FP64)| <= 1e-4 over unmasked entries (exp(out) is (m + n) times
           the plan, so this is stricter than a gate on the plan) and the same masked entries.

Timing: wall clock with torch.cuda.synchronize() before and after each call, from the inputs on the
device to the layer's output in the official layout (and the input gradient for forward+backward),
including each method's own preparation: padding, compaction, transposes, layout conversion, input
checks. Each method runs in its own fresh process with its own PYTHONPATH (--arm-env); outer blocks
rotate the order. Per block: --warmup untimed calls, then --calls timed calls; the block keeps their
median (ota and patch: the median over calls of the per-call medians).

Output: OUT/<layer>_<cell>.csv, one row per (phase, block, method); analyze.py pairs the blocks.

Usage (from the DrainSinkhorn root):
    python benchmarks/bench_training_layers.py ota --problems data/ota/capture_pg2/problems --call-size 2 \\
        --arm-env '{"default": "envs/triton-3.7.1"}' --out results/layers
    python benchmarks/bench_training_layers.py mhc --logits data/mhc_inputs/mhc_step2500_all16.npz \\
        --opponents opponents --out results/layers
    python benchmarks/bench_training_layers.py mhc --n 4 --batch 1048576 --sigma 1 --opponents opponents
    python benchmarks/bench_training_layers.py patch --problems data/patch/capture --geo-repo GEOTRANSFORMER
    python benchmarks/bench_training_layers.py memory --geo-repo GEOTRANSFORMER --pairs data/patch/capture/pair0000.npz
    python benchmarks/analyze.py "results/layers/mhc_*.csv" --reference drain_graph drain
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FORWARD_GATE, GRADIENT_GATE = 1e-4, 1e-3


def _drainsinkhorn():
    sys.path.insert(0, str(ROOT / "src"))
    import drainsinkhorn
    return drainsinkhorn


def time_calls(fn, warmup, calls):
    """(first call seconds, timed samples): call 0 is the first, calls warmup.. are timed."""
    first, samples = None, []
    for index in range(warmup + calls):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if index == 0:
            first = elapsed
        if index >= warmup:
            samples.append(elapsed)
    return first, samples


def ott_solver(iterations, epsilon):
    """OTT-JAX jit(vmap(Sinkhorn)) returning the plan, with exactly `iterations` iterations."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # PyTorch and JAX share the GPU
    import jax
    jax.config.update("jax_default_matmul_precision", "highest")  # no TF32 in OTT's matmuls
    from ott.geometry import geometry
    from ott.problems.linear import linear_problem
    from ott.solvers.linear import sinkhorn
    # min_iterations = max_iterations: a fixed iteration count; threshold 0 never stops early.
    solver = sinkhorn.Sinkhorn(lse_mode=True, threshold=0.0, min_iterations=iterations,
                               max_iterations=iterations, inner_iterations=iterations)

    def one(cost, a, b):
        geom = geometry.Geometry(cost_matrix=cost, epsilon=epsilon, scale_cost=1.0)
        return solver(linear_problem.LinearProblem(geom, a=a, b=b))
    # The timed call returns only the plan: with a fixed count OTT's convergence checks feed only n_iters,
    # and XLA drops them when n_iters is not returned. The count is read in a separate untimed call.
    plan = jax.jit(jax.vmap(lambda c, a, b: one(c, a, b).matrix))
    count = jax.jit(jax.vmap(lambda c, a, b: one(c, a, b).n_iters))
    to_jax = lambda *tensors: [jax.dlpack.from_dlpack(t.contiguous()) for t in tensors]
    return plan, count, to_jax


# ----------------------------------------------------------------------------
# OTA label assignment: 50 iterations, column (anchor) potential first
# ----------------------------------------------------------------------------
OTA_ITERATIONS, OTA_EPS = 50, 0.1


def ota_inputs(args):
    """{call name: [dict(C, mu, nu)]}; one captured training step of 16 images, split into calls of --call-size."""
    files = {}
    for path in sorted(Path(args.problems).glob("b*_i*_*.npz")):
        step, position = map(int, re.match(r"b(\d+)_i(\d+)_", path.name).groups())
        files.setdefault(step, []).append((position, path))
    calls = {}
    for step in sorted(files):
        problems = [{k: torch.from_numpy(np.load(p)[k]).cuda() for k in ("C", "mu", "nu")} for _, p in sorted(files[step])]
        size = args.call_size or len(problems)
        for start in range(0, len(problems), size):
            calls[f"{step}-{start // size}"] = problems[start:start + size]
    return calls


def ota_pad(batch, transpose=False, fill=0.0, shape=None):
    """[B, R, A] cost ([B, A, R] transposed), marginals and masks of the real entries."""
    rows = shape[0] if shape else max(p["C"].shape[0] for p in batch)
    cols = shape[1] if shape else max(p["C"].shape[1] for p in batch)
    cost = batch[0]["C"].new_full((len(batch), rows, cols), fill)
    row_ok = torch.zeros((len(batch), rows), dtype=torch.bool, device="cuda")
    col_ok = torch.zeros((len(batch), cols), dtype=torch.bool, device="cuda")
    mu, nu = cost.new_zeros((len(batch), rows)), cost.new_zeros((len(batch), cols))
    for i, p in enumerate(batch):
        r, a = p["C"].shape
        cost[i, :r, :a], mu[i, :r], nu[i, :a] = p["C"], p["mu"], p["nu"]
        row_ok[i, :r], col_ok[i, :a] = True, True
    return (cost.transpose(1, 2).contiguous() if transpose else cost), mu, nu, row_ok, col_ok


def ota_unpad(plan, batch, transpose=False):
    return [plan[i, :p["C"].shape[1], :p["C"].shape[0]].t() if transpose else plan[i, :p["C"].shape[0], :p["C"].shape[1]]
            for i, p in enumerate(batch)]


def official_sinkhorn():
    sys.path.insert(0, str(HERE / "third_party"))
    from ota_official import SinkhornDistance
    return SinkhornDistance(eps=OTA_EPS, max_iter=OTA_ITERATIONS)


def ota_method(arm, bucket_shape):
    """run(batch) -> plans [(G+1), A]; and an untimed iteration count for OTT-JAX."""
    if arm == "ota_official":
        sinkhorn = official_sinkhorn()
        return (lambda batch: [sinkhorn(p["mu"], p["nu"], p["C"])[1] for p in batch]), None

    if arm == "ota_padded":
        # A practitioner's batched version of the official loop: the same updates, padded rows and
        # columns pinned to a -inf potential (zero mass, no contribution).
        def run(batch):
            cost, mu, nu, row_ok, col_ok = ota_pad(batch)
            log_mu, log_nu = torch.log(mu + 1e-8), torch.log(nu + 1e-8)
            neg_inf = torch.tensor(-float("inf"), device="cuda")
            u, v = torch.where(row_ok, 1.0, neg_inf), torch.where(col_ok, 1.0, neg_inf)
            for _ in range(OTA_ITERATIONS):
                m = (-cost + u.unsqueeze(-1) + v.unsqueeze(-2)) / OTA_EPS
                v = torch.where(col_ok, OTA_EPS * (log_nu - torch.logsumexp(m.transpose(-2, -1), -1)) + v, neg_inf)
                m = (-cost + u.unsqueeze(-1) + v.unsqueeze(-2)) / OTA_EPS
                u = torch.where(row_ok, OTA_EPS * (log_mu - torch.logsumexp(m, -1)) + u, neg_inf)
            return ota_unpad(torch.exp((-cost + u.unsqueeze(-1) + v.unsqueeze(-2)) / OTA_EPS), batch)
        return run, None

    if arm == "drain":
        ds = _drainsinkhorn()

        def run(batch):
            # Transposed views: DrainSinkhorn's row-then-column order on C^T is OTA's column-then-row order on C.
            result = ds.solve_batch([p["C"].t() for p in batch], [p["nu"] for p in batch], [p["mu"] for p in batch],
                                    OTA_EPS, iterations=OTA_ITERATIONS, output="plan")
            return [plan.t() for plan in result.plan]
        return run, None

    if arm == "pot":
        import ot

        def run(batch):
            # Transposed: POT updates its first marginal (here the anchors) first. POT starts from zero
            # potentials, so padded entries would enter its first update; cost 1e6 (OTA's own mask
            # value) gives them exactly zero mass.
            cost, mu, nu, row_ok, col_ok = ota_pad(batch, transpose=True, fill=1e6)
            a, b = torch.where(col_ok, nu + 1e-8, 0.0), torch.where(row_ok, mu + 1e-8, 0.0)  # OTA's log(m + 1e-8)
            solved = ot.batch.solve_batch(M=cost, reg=OTA_EPS, a=a, b=b, max_iter=OTA_ITERATIONS, tol=0.0,
                                          solver="log_sinkhorn", reg_type="entropy", grad="detach")
            return ota_unpad(solved.plan, batch, transpose=True)
        return run, None

    if arm in ("ott_jax", "ott_jax_bucketed"):
        plan, count, to_jax = ott_solver(OTA_ITERATIONS, OTA_EPS)
        shape = bucket_shape if arm == "ott_jax_bucketed" else None

        def inputs(batch):
            cost, mu, nu, row_ok, col_ok = ota_pad(batch, fill=1e6, shape=shape)  # same reason as pot
            return to_jax(cost, torch.where(row_ok, mu + 1e-8, 0.0), torch.where(col_ok, nu + 1e-8, 0.0))
        return (lambda batch: ota_unpad(torch.from_dlpack(plan(*inputs(batch))), batch)), \
            (lambda batch: np.asarray(count(*inputs(batch))).tolist())
    raise ValueError(arm)


def ota_assignment(pi):
    """OTA's matched_gt_inds: rows rescaled to max 1, then argmax over rows."""
    return (pi / pi.max(dim=1).values.unsqueeze(1)).argmax(dim=0)


def ota_arm(spec):
    args = argparse.Namespace(**spec["args"])
    calls = ota_inputs(args)
    bucket = (max(p["C"].shape[0] for c in calls.values() for p in c), max(p["C"].shape[1] for c in calls.values() for p in c))
    run, count = ota_method(spec["arm"], bucket)
    medians, firsts, errors, changed, anchors, iterations = [], [], [], 0, 0, set()
    for batch in calls.values():
        first, samples = time_calls(lambda: run(batch), args.warmup, args.calls)
        medians.append(statistics.median(samples))
        firsts.append(first)
        if spec["quality"]:
            reference = official_sinkhorn().double()
            for plan, p in zip(run(batch), batch):
                ref = reference(p["mu"].double(), p["nu"].double(), p["C"].double())[1]
                plan = plan.double()
                errors.append(float((plan - ref).abs().max()) if bool(torch.isfinite(plan).all()) else float("inf"))
                changed += int((ota_assignment(plan) != ota_assignment(ref)).sum())
                anchors += plan.shape[1]
            if count is not None:
                iterations.update(count(batch))
    row = dict(phase="forward", median_ms=1e3 * statistics.median(medians), first_call_s=firsts[0])
    if spec["quality"]:
        row.update(forward_error=max(errors), assignment_changed=changed / anchors,
                   passed=max(errors) <= FORWARD_GATE, iterations=sorted(iterations) or None)
    return [row]


# ----------------------------------------------------------------------------
# mHC: 20 iterations of exp(logits), rows then columns
# ----------------------------------------------------------------------------
MHC_ITERATIONS, MHC_EPS = 20, 0.1
N4_ONLY = ("mhc_proj_sinkhorn", "mhc_proj_newton", "tilelang", "tilelang_graph")
MHC_ARMS = ("drain,drain_unchecked,drain_graph,pytorch,pytorch_compiled,pytorch_graphs,triton_sinkhorn,"
            "triton_sinkhorn_graph,mhc_proj_sinkhorn,tilelang,tilelang_graph,mhc_proj_newton")


def mhc_inputs(args):
    if args.logits:
        data = np.load(args.logits)
        return torch.from_numpy(data["logits"]).float().cuda(), torch.from_numpy(data["upstream"]).float().cuda()
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    logits = torch.randn(args.batch, args.n, args.n, generator=generator) * args.sigma
    return logits.cuda(), torch.randn(args.batch, args.n, args.n, generator=generator).cuda()


def mhc_reference(logits):
    plan = logits.exp()
    for _ in range(MHC_ITERATIONS):
        plan = plan / plan.sum(dim=-1, keepdim=True)
        plan = plan / plan.sum(dim=-2, keepdim=True)
    return plan


def graphed(forward):
    """CUDA graph replay: the forward alone, and forward+backward through make_graphed_callables."""
    graphs = {}

    def run(values, upstream):
        backward = upstream is not None
        if backward not in graphs:
            if backward:
                graphs[backward] = torch.cuda.make_graphed_callables(forward, (values.detach().clone().requires_grad_(),))
            else:
                static = values.detach().clone()
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    forward(static)
                torch.cuda.current_stream().wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = forward(static)
                graphs[backward] = (graph, static, output)
        if backward:
            logits = values.detach().requires_grad_()
            output = graphs[backward](logits)
            return output, torch.autograd.grad((output * upstream).sum(), logits)[0]
        graph, static, output = graphs[backward]
        static.copy_(values)
        graph.replay()
        return output, None
    return run


def graphed_explicit(forward, backward_fn):
    """CUDA graph replay of an explicit forward and an explicit backward(upstream, output)."""
    graphs = {}

    def run(values, upstream):
        backward = upstream is not None
        if backward not in graphs:
            statics = (values.detach().clone(),) + ((upstream.detach().clone(),) if backward else ())
            fn = (lambda x, g: (lambda y: (y, backward_fn(g, y)))(forward(x))) if backward else (lambda x: (forward(x), None))
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                fn(*statics)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = fn(*statics)
            graphs[backward] = (statics, graph, outputs)
        statics, graph, outputs = graphs[backward]
        statics[0].copy_(values)
        if backward:
            statics[1].copy_(upstream)
        graph.replay()
        return outputs
    return run


def mhc_method(arm, n, opponents):
    """run(logits, upstream or None) -> (doubly stochastic output, input gradient or None)."""
    def autograd(forward):
        def run(values, upstream):
            logits = values.detach().requires_grad_(upstream is not None)
            output = forward(logits)
            return output, (None if upstream is None else torch.autograd.grad((output * upstream).sum(), logits)[0])
        return run

    def drain_forward(**extra):
        ds = _drainsinkhorn()

        def forward(logits):
            # Cost -eps * logits makes the Gibbs kernel exp(logits); uniform marginals 1/n, output scaled by n.
            a = torch.full((logits.shape[0], n), 1.0 / n, device=logits.device)
            return ds.solve(-MHC_EPS * logits, a, a, reg=MHC_EPS, iterations=MHC_ITERATIONS, output="plan",
                            grad="unroll" if logits.requires_grad else "detach", **extra).plan * n
        return forward

    def tilelang():
        sys.path.insert(0, str(Path(opponents) / "mhc-proj" / "benchmark"))
        from mhc.tilelang.tileexamples import sinkhorn_knopp_tileexamples_n4_backward as backward
        from mhc.tilelang.tileexamples import sinkhorn_knopp_tileexamples_n4_forward as forward
        return (lambda x: forward(x, max_iter=MHC_ITERATIONS)["T"]), (lambda g, y: backward(g, y)["D"])

    if arm == "drain":
        return autograd(drain_forward())
    if arm == "drain_unchecked":
        return autograd(drain_forward(validate=False))
    if arm == "drain_graph":  # training-loop practice: validate once, then replay CUDA graphs
        return graphed(drain_forward(validate=False))
    if arm == "pytorch":
        return autograd(mhc_reference)
    if arm == "pytorch_compiled":
        return autograd(torch.compile(mhc_reference))
    if arm == "pytorch_graphs":
        return autograd(torch.compile(mhc_reference, mode="reduce-overhead"))
    if arm in ("triton_sinkhorn", "triton_sinkhorn_graph"):
        sys.path.insert(0, str(Path(opponents) / "triton-sinkhorn"))
        from mhc.layer import FusedMHC
        return (graphed if arm.endswith("graph") else autograd)(FusedMHC(mhc_iters=MHC_ITERATIONS))
    if arm in ("mhc_proj_sinkhorn", "mhc_proj_newton"):
        # mHC-proj has no graph arm: its extension launches on cudaStreamPerThread, so torch.cuda.graph
        # records none of its kernels.
        sys.path.insert(0, str(Path(opponents) / "mhc-proj"))
        from mhc_proj import MHCProjectionN4, MHCSinkhornN4
        return autograd(MHCSinkhornN4(max_iter=MHC_ITERATIONS) if arm == "mhc_proj_sinkhorn" else MHCProjectionN4(tol=1e-6))
    if arm == "tilelang":
        forward, backward = tilelang()
        return lambda values, upstream: (lambda y: (y, None if upstream is None else backward(upstream, y)))(forward(values))
    if arm == "tilelang_graph":
        return graphed_explicit(*tilelang())
    raise ValueError(arm)


def mhc_arm(spec):
    args = argparse.Namespace(**spec["args"])
    values, upstream = mhc_inputs(args)
    run = mhc_method(spec["arm"], args.n, args.opponents)
    rows = []
    for phase, grad in (("forward", None), ("forward+backward", upstream)):
        def call():
            output, gradient = run(values, grad)
            del output, gradient
        first, samples = time_calls(call, args.warmup, args.calls)
        rows.append(dict(phase=phase, median_ms=1e3 * statistics.median(samples), first_call_s=first))
    if spec["quality"]:
        reference_input = values.double().requires_grad_()
        reference = mhc_reference(reference_input)
        reference_grad = torch.autograd.grad((reference * upstream.double()).sum(), reference_input)[0]
        output, gradient = run(values, upstream)
        output, gradient = output.detach().double(), gradient.double()
        forward_error = float((output - reference.detach()).abs().max())
        gradient_error = float((gradient - reference_grad).norm() / reference_grad.norm())
        finite = bool(torch.isfinite(output).all() and torch.isfinite(gradient).all())
        for row in rows:
            row.update(forward_error=forward_error, gradient_error=gradient_error,
                       passed=finite and forward_error <= FORWARD_GATE and gradient_error <= GRADIENT_GATE)
    return rows


def mhc_depths(args):
    """Untimed: iterations each problem needs for two-sided L1 <= 1e-4 (cap 500), and the residual at 20."""
    values, _ = mhc_inputs(args)
    plan = values.double().exp()
    depth = torch.full((values.shape[0],), 500, dtype=torch.int32, device="cuda")
    for step in range(1, 501):
        plan = plan / plan.sum(-1, keepdim=True)
        plan = plan / plan.sum(-2, keepdim=True)
        residual = torch.maximum((plan.sum(-1) - 1).abs().sum(-1), (plan.sum(-2) - 1).abs().sum(-1))
        depth[(depth == 500) & (residual <= 1e-4)] = step
        if step == MHC_ITERATIONS:
            at_k = residual.clone()
    depth = depth.cpu().float()
    return dict(depth_median=float(depth.median()), depth_max=float(depth.max()),
                not_converged_at_20=float((at_k > 1e-4).float().mean()), residual_at_20_max=float(at_k.max()),
                r_work=float(len(depth) * depth.max() / depth.sum()))


# ----------------------------------------------------------------------------
# GeoTransformer patch matching: 100 iterations, eps 1, row potential first
# ----------------------------------------------------------------------------
PATCH_ITERATIONS, MASKED = 100, -1e12


class DrainLogOptimalTransport(torch.nn.Module):
    """DrainSinkhorn behind GeoTransformer's LearnableLogOptimalTransport interface.

    forward(scores (B, M, N), row_masks (B, M), col_masks (B, N)) -> log matching scores (B, M+1, N+1):
    log(P) + log(m + n) on unmasked entries, dustbin last, -1e12 elsewhere (the official output).
    Patch masks are prefixes (k-nearest points sorted by distance), so each problem is compacted in place
    into a W-wide tile with the dustbin at row m and column n; entries beyond get zero mass. Sinkhorn is
    equivariant under this relabelling, so the K-step map is the same. W = 64 when every problem fits
    (m + 1 <= 64 and n + 1 <= 64), else M + 1; compaction and the scatter back are part of the module.
    """

    def __init__(self, solver, num_iterations, alpha=None, inf=1e12):
        super().__init__()
        self.solver, self.num_iterations, self.inf = solver, num_iterations, inf
        self.alpha = alpha if alpha is not None else torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, scores, row_masks=None, col_masks=None):
        batch, num_row, num_col = scores.shape
        device = scores.device
        if row_masks is None:
            row_masks = torch.ones(batch, num_row, dtype=torch.bool, device=device)
        if col_masks is None:
            col_masks = torch.ones(batch, num_col, dtype=torch.bool, device=device)
        m, n = row_masks.sum(1), col_masks.sum(1)
        fits = bool(((m < 64) & (n < 64)).all()) and num_row <= 64 and num_col <= 64
        width = 64 if fits else max(num_row, num_col) + 1
        idx = torch.arange(width, device=device)
        cost = torch.zeros(batch, width, width, device=device, dtype=scores.dtype)
        cost[:, :num_row, :num_col] = -scores
        row_dust = (idx[None, :, None] == m[:, None, None]) & (idx[None, None, :] <= n[:, None, None])
        col_dust = (idx[None, None, :] == n[:, None, None]) & (idx[None, :, None] <= m[:, None, None])
        cost = torch.where(row_dust | col_dust, -self.alpha, cost)
        total = (m + n).to(scores.dtype)
        a = torch.where(idx[None, :] < m[:, None], 1.0 / total[:, None],
                        torch.where(idx[None, :] == m[:, None], n.to(scores.dtype)[:, None] / total[:, None], 0.0))
        b = torch.where(idx[None, :] < n[:, None], 1.0 / total[:, None],
                        torch.where(idx[None, :] == n[:, None], m.to(scores.dtype)[:, None] / total[:, None], 0.0))
        result = self.solver.solve(cost, a, b, reg=1.0, iterations=self.num_iterations, output="potentials",
                                   grad="unroll" if torch.is_grad_enabled() else "detach")
        log_plan = result.f[:, :, None] + result.g[:, None, :] - cost
        # Back to the official layout: row i < M reads compacted row i, row M (dustbin) reads row m.
        rows = torch.cat([torch.arange(num_row, device=device).expand(batch, num_row), m[:, None]], 1).clamp(max=width - 1)
        cols = torch.cat([torch.arange(num_col, device=device).expand(batch, num_col), n[:, None]], 1).clamp(max=width - 1)
        out = log_plan.gather(1, rows[:, :, None].expand(batch, num_row + 1, width))
        out = out.gather(2, cols[:, None, :].expand(batch, num_row + 1, num_col + 1))
        ones = torch.ones(batch, 1, dtype=torch.bool, device=device)
        valid = torch.cat([row_masks, ones], 1)[:, :, None] & torch.cat([col_masks, ones], 1)[:, None, :]
        return torch.where(valid, out + torch.log(total)[:, None, None], torch.full_like(out, -self.inf))


def geo_official(alpha, geo_repo):
    if geo_repo not in sys.path:
        sys.path.insert(0, geo_repo)
    from geotransformer.modules.sinkhorn.learnable_sinkhorn import LearnableLogOptimalTransport
    module = LearnableLogOptimalTransport(PATCH_ITERATIONS).cuda()
    with torch.no_grad():
        module.alpha.fill_(alpha)
    return module


def patch_padded(scores, row_masks, col_masks, alpha):
    """The official padded problem as cost = -scores (dustbin last), zero mass on masked points."""
    batch, rows, cols = scores.shape
    cost = scores.new_full((batch, rows + 1, cols + 1), -alpha)
    cost[:, :rows, :cols] = -scores
    m, n = row_masks.sum(1).to(scores.dtype), col_masks.sum(1).to(scores.dtype)
    total = m + n
    a = torch.cat([row_masks.to(scores.dtype) / total[:, None], (n / total)[:, None]], 1)
    b = torch.cat([col_masks.to(scores.dtype) / total[:, None], (m / total)[:, None]], 1)
    return cost, a, b, total


def patch_official_layout(plan, row_masks, col_masks, total):
    ones = torch.ones_like(row_masks[:, :1])
    valid = torch.cat([row_masks, ones], 1)[:, :, None] & torch.cat([col_masks, ones], 1)[:, None, :]
    return torch.where(valid, torch.log(plan) + torch.log(total)[:, None, None], MASKED)


def patch_method(arm, alpha, geo_repo):
    """run(scores, row_masks, col_masks) -> the official output (B, M+1, N+1)."""
    if arm == "geo_official":
        return geo_official(alpha, geo_repo), None
    if arm == "drain":
        return DrainLogOptimalTransport(_drainsinkhorn(), PATCH_ITERATIONS, alpha=torch.tensor(alpha, device="cuda")), None
    if arm == "pot":
        import ot

        def run(scores, row_masks, col_masks):
            cost, a, b, total = patch_padded(scores, row_masks, col_masks, alpha)
            solved = ot.batch.solve_batch(M=cost, reg=1.0, a=a, b=b, max_iter=PATCH_ITERATIONS, tol=0.0,
                                          solver="log_sinkhorn", reg_type="entropy", grad="detach")
            return patch_official_layout(solved.plan, row_masks, col_masks, total)
        return run, None
    if arm == "ott_jax":
        plan, count, to_jax = ott_solver(PATCH_ITERATIONS, 1.0)

        def inputs(scores, row_masks, col_masks):
            # Transposed: OTT updates its second potential first.
            cost, a, b, total = patch_padded(scores, row_masks, col_masks, alpha)
            return to_jax(cost.transpose(1, 2), b, a), total

        def run(scores, row_masks, col_masks):
            values, total = inputs(scores, row_masks, col_masks)
            return patch_official_layout(torch.from_dlpack(plan(*values)).transpose(1, 2), row_masks, col_masks, total)
        return run, (lambda *t: np.asarray(count(*inputs(*t)[0])).tolist())
    raise ValueError(arm)


def patch_reference(scores, row_masks, col_masks, alpha, geo_repo):
    """The official module in FP64 (it allocates its marginals with the default dtype)."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        with torch.no_grad():
            return geo_official(alpha, geo_repo).double()(scores.double(), row_masks, col_masks)
    finally:
        torch.set_default_dtype(previous)


def patch_arm(spec):
    args = argparse.Namespace(**spec["args"])
    pairs = []
    for path in sorted(Path(args.problems).glob("pair*.npz")):
        z = np.load(path)
        pairs.append(tuple(torch.from_numpy(z[k]).cuda() for k in ("scores", "row_masks", "col_masks")))
        alpha = float(z["alpha"])  # one learned value, the same in every pair
    run, count = patch_method(spec["arm"], alpha, args.geo_repo)
    medians, firsts, errors, agree, iterations = [], [], [], True, set()
    with torch.no_grad():
        for scores, row_masks, col_masks in pairs:
            first, samples = time_calls(lambda: run(scores, row_masks, col_masks), args.warmup, args.calls)
            medians.append(statistics.median(samples))
            firsts.append(first)
            if spec["quality"]:
                out = run(scores, row_masks, col_masks).double()
                ref = patch_reference(scores, row_masks, col_masks, alpha, args.geo_repo)
                valid = ref > MASKED / 10
                error = (out.exp() - ref.exp()).abs()[valid]
                errors.append(float(error.max()) if bool(torch.isfinite(out[valid]).all()) else float("inf"))
                agree &= bool(((out > MASKED / 10) == valid).all())
                if count is not None:
                    iterations.update(count(scores, row_masks, col_masks))
    row = dict(phase="forward", median_ms=1e3 * statistics.median(medians), first_call_s=firsts[0])
    if spec["quality"]:
        row.update(forward_error=max(errors), passed=agree and max(errors) <= FORWARD_GATE,
                   iterations=sorted(iterations) or None)
    return [row]


# ----------------------------------------------------------------------------
# Peak memory of one forward and backward (one process, not timed)
# ----------------------------------------------------------------------------
def peak_bytes(fn):
    """Peak allocated bytes above the current allocation during fn(), after one warm-up call."""
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def memory(args):
    rows = []
    for batch in (4096, 65536, 1048576):  # mHC n = 4; memory depends only on the shape
        generator = torch.Generator(device="cuda").manual_seed(0)
        logits = torch.randn(batch, 4, 4, device="cuda", generator=generator)
        upstream = torch.randn(batch, 4, 4, device="cuda", generator=generator)
        for arm in args.arms.split(","):
            run = mhc_method(arm, 4, args.opponents)
            try:
                rows.append(dict(layer="mhc", cell=f"n4_b{batch}", method=arm, peak_mib=peak_bytes(lambda: run(logits, upstream)) / 2**20))
            except torch.OutOfMemoryError:
                rows.append(dict(layer="mhc", cell=f"n4_b{batch}", method=arm, peak_mib="out of memory"))
                torch.cuda.empty_cache()
            print(json.dumps(rows[-1]), flush=True)
    for path in args.pairs:
        z = np.load(path)
        scores = torch.from_numpy(z["scores"]).cuda()
        row_masks, col_masks = torch.from_numpy(z["row_masks"]).cuda(), torch.from_numpy(z["col_masks"]).cuda()
        official = geo_official(float(z["alpha"]), args.geo_repo)
        modules = {"geo_official": official,
                   "drain": DrainLogOptimalTransport(_drainsinkhorn(), PATCH_ITERATIONS, alpha=official.alpha)}
        upstream = torch.randn(scores.shape[0], scores.shape[1] + 1, scores.shape[2] + 1, device="cuda")
        for arm, module in modules.items():
            def forward_backward():
                s = scores.clone().requires_grad_()
                out = module(s, row_masks, col_masks)
                torch.autograd.grad((out.exp() * (out > -1e11) * upstream).sum(), s)
            rows.append(dict(layer="patch", cell=Path(path).stem, method=arm, peak_mib=peak_bytes(forward_backward) / 2**20))
            print(json.dumps(rows[-1]), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"memory_{args.arms.replace(',', '_')}.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("layer", "cell", "method", "peak_mib"))
        writer.writeheader()
        writer.writerows(rows)


# ----------------------------------------------------------------------------
# Blocks: each arm in its own process, order rotated per block
# ----------------------------------------------------------------------------
ARM = {"ota": ota_arm, "mhc": mhc_arm, "patch": patch_arm}
FIELDS = ("experiment", "cell", "phase", "block", "position", "method", "median_ms", "first_call_s", "passed",
          "forward_error", "gradient_error", "assignment_changed", "iterations", "error")


def cell_name(args):
    if args.layer == "mhc":
        return Path(args.logits).stem if args.logits else f"n{args.n}_b{args.batch}_s{args.sigma:g}"
    if args.layer == "ota":
        steps = len({p.name.split("_")[0] for p in Path(args.problems).glob("b*_i*_*.npz")})
        return f"coco_{steps}x16" + (f"_calls_of_{args.call_size}" if args.call_size else "")
    return f"3dmatch_{len(list(Path(args.problems).glob('pair*.npz')))}_pairs"


def run_blocks(args):
    arms = [a for a in args.arms.split(",") if args.layer != "mhc" or args.n == 4 or a not in N4_ONLY]
    arm_env = json.loads(args.arm_env)
    cell = cell_name(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{cell if cell.startswith(args.layer) else args.layer + '_' + cell}.csv"
    shared = {k: v for k, v in vars(args).items() if k not in ("arm_env", "spec")}
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for block in range(args.blocks):
            order = arms[block % len(arms):] + arms[:block % len(arms)]
            for position, arm in enumerate(order):
                env = dict(os.environ, PYTHONPATH=arm_env.get(arm, arm_env.get("default", "")))
                spec = dict(layer=args.layer, arm=arm, quality=block == 0, args=shared)
                done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "_arm", json.dumps(spec)],
                                      env=env, capture_output=True, text=True)
                result = next((json.loads(line[7:]) for line in reversed(done.stdout.splitlines())
                               if line.startswith("RESULT ")), None)
                if result is None:
                    lines = (done.stderr or done.stdout).strip().splitlines()
                    result = [dict(error=lines[-1] if lines else f"exit code {done.returncode}")]
                for row in result:
                    row = dict(experiment=args.layer, cell=cell, block=block, position=position, method=arm, **row)
                    writer.writerow(row)
                    print(json.dumps({k: row.get(k) for k in ("cell", "phase", "block", "method", "median_ms",
                                                              "passed", "error") if row.get(k) is not None}), flush=True)
                stream.flush()
    if args.layer == "mhc":
        print("depth:", json.dumps(mhc_depths(args)))
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("layer", choices=("ota", "mhc", "patch", "memory", "_arm"))
    parser.add_argument("spec", nargs="?", help=argparse.SUPPRESS)
    parser.add_argument("--arms", help="comma-separated methods (default: all of the layer)")
    parser.add_argument("--arm-env", default="{}",
                        help='JSON map method -> PYTHONPATH of its process ("default" for the rest), e.g. a '
                             'Triton 3.7.1 folder for the Triton methods and an empty path for the PyTorch loops')
    parser.add_argument("--opponents", default="opponents", help="mhc: folder with triton-sinkhorn/ and mhc-proj/")
    parser.add_argument("--problems", help="ota: .../problems; patch: the capture folder")
    parser.add_argument("--call-size", type=int, help="ota: images per call (2: a GPU's share of 16 on 8 GPUs)")
    parser.add_argument("--geo-repo", help="patch, memory: GeoTransformer checkout")
    parser.add_argument("--logits", help="mhc: captured input (logits, upstream); synthetic if omitted")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260925)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--calls", type=int, default=10)
    parser.add_argument("--pairs", nargs="*", default=[], help="memory: captured patch pairs")
    parser.add_argument("--out", default="results/layers")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.layer == "_arm":
        spec = json.loads(args.spec)
        print("RESULT " + json.dumps(ARM[spec["layer"]](spec)), flush=True)
        return
    defaults = {"ota": "ota_official,ota_padded,drain,pot,ott_jax", "mhc": MHC_ARMS,
                "patch": "geo_official,drain,pot,ott_jax", "memory": "drain,pytorch"}
    args.arms = args.arms or defaults[args.layer]
    if args.layer == "memory":
        memory(args)
    else:
        run_blocks(args)


if __name__ == "__main__":
    main()
