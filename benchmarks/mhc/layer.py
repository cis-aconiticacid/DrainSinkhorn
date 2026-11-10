"""mHC Birkhoff projections (Table 1(b)), fixed 20 iterations, forward and forward+backward.

Each method runs in its own process (``arm``); ``cell`` rotates the method order over
outer blocks on one GPU and collects the per-block timings. Inputs are either
synthetic logits ~ N(0, sigma^2) (Wang & Qiu protocol) or logits captured from a
real mHC training run (``--logits`` .npz with arrays ``logits`` [T,n,n] and
``upstream`` [T,n,n]). Every arm is checked against an FP64 evaluation of the same
20-step map: forward max-abs error and relative L2 error of the input gradient.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

ITERATIONS = 20
EPSILON = 0.1
# Arms that compute the same 20-step Sinkhorn map; others are listed separately.
SAME_MAP = ("drain", "drain_unchecked", "drain_graph", "pytorch", "pytorch_compiled", "pytorch_graphs",
            "triton_sinkhorn", "triton_sinkhorn_graph",
            "mhc_proj_sinkhorn", "tilelang", "tilelang_graph")
# mHC-proj has no graph arm: its extension launches on cudaStreamPerThread (src/solvers_torch.cpp),
# so torch.cuda.graph records none of its kernels and replay returns stale memory.
N4_ONLY = ("mhc_proj_sinkhorn", "mhc_proj_newton", "tilelang", "tilelang_graph")


def _inputs(args, torch):
    if args.logits:
        data = __import__("numpy").load(args.logits)
        values = torch.from_numpy(data["logits"]).float()
        upstream = torch.from_numpy(data["upstream"]).float()
    else:
        generator = torch.Generator(device="cpu").manual_seed(args.seed)
        values = torch.randn(args.batch, args.n, args.n, generator=generator) * args.sigma
        upstream = torch.randn(args.batch, args.n, args.n, generator=generator)
    digest = hashlib.sha256(values.numpy().tobytes() + upstream.numpy().tobytes()).hexdigest()
    return values.cuda(), upstream.cuda(), digest


def _reference(logits):
    plan = logits.exp()
    for _ in range(ITERATIONS):
        plan = plan / plan.sum(dim=-1, keepdim=True)
        plan = plan / plan.sum(dim=-2, keepdim=True)
    return plan


def _graphed(forward, torch):
    """Replay CUDA graphs: forward alone, and forward+backward via make_graphed_callables."""
    graphs = {}

    def run(values, upstream):
        key = upstream is not None
        if key not in graphs:
            if key:
                graphs[key] = torch.cuda.make_graphed_callables(forward, (values.detach().clone().requires_grad_(),))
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
                graphs[key] = (graph, static, output)
        if key:
            logits = values.detach().requires_grad_()
            output = graphs[key](logits)
            return output, torch.autograd.grad((output * upstream).sum(), logits)[0]
        graph, static, output = graphs[key]
        static.copy_(values)
        graph.replay()
        return output, None
    return run


def _graphed_explicit(forward, backward, torch):
    """Replay CUDA graphs of an explicit forward and an explicit backward(upstream, output)."""
    graphs = {}

    def capture(fn, statics):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            fn(*statics)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = fn(*statics)
        return graph, outputs

    def run(values, upstream):
        key = upstream is not None
        if key not in graphs:
            statics = (values.detach().clone(),) + ((upstream.detach().clone(),) if key else ())
            if key:
                fn = lambda x, g: (lambda y: (y, backward(g, y)))(forward(x))
            else:
                fn = lambda x: (forward(x), None)
            graphs[key] = (statics,) + capture(fn, statics)
        statics, graph, outputs = graphs[key]
        statics[0].copy_(values)
        if key:
            statics[1].copy_(upstream)
        graph.replay()
        return outputs
    return run


def _build(arm, args, torch):
    """Return run(logits, upstream_or_None) -> (output, gradient_or_None); output is doubly stochastic."""
    n = args.n
    if arm in N4_ONLY and n != 4:
        raise ValueError(f"{arm} supports n=4 only")

    def autograd(forward):
        def run(values, upstream):
            logits = values.detach().requires_grad_(upstream is not None)
            output = forward(logits)
            if upstream is None:
                return output, None
            return output, torch.autograd.grad((output * upstream).sum(), logits)[0]
        return run

    if arm in ("drain", "drain_unchecked"):
        sys.path.insert(0, str(Path(args.solver) / "src"))
        import drainsinkhorn
        extra = {"validate": False} if arm == "drain_unchecked" else {}

        def forward(logits):
            a = torch.full((logits.shape[0], n), 1.0 / n, device=logits.device)
            plan = drainsinkhorn.solve(-EPSILON * logits, a, a, reg=EPSILON, iterations=ITERATIONS,
                                       output="plan", grad="unroll" if logits.requires_grad else "detach",
                                       **extra).plan
            return plan * n
        return autograd(forward)
    if arm == "drain_graph":
        # Training-loop practice: validate once, then replay CUDA graphs of forward and backward.
        sys.path.insert(0, str(Path(args.solver) / "src"))
        import drainsinkhorn

        def forward(logits):
            a = torch.full((logits.shape[0], n), 1.0 / n, device=logits.device)
            return drainsinkhorn.solve(-EPSILON * logits, a, a, reg=EPSILON, iterations=ITERATIONS,
                                       output="plan", grad="unroll" if logits.requires_grad else "detach",
                                       validate=False).plan * n
        return _graphed(forward, torch)
    if arm == "pytorch":
        return autograd(_reference)
    if arm == "pytorch_compiled":
        return autograd(torch.compile(_reference))
    if arm == "pytorch_graphs":
        return autograd(torch.compile(_reference, mode="reduce-overhead"))
    if arm == "triton_sinkhorn_graph":
        sys.path.insert(0, str(Path(args.opponents) / "triton-sinkhorn"))
        from mhc.layer import FusedMHC
        return _graphed(FusedMHC(mhc_iters=ITERATIONS), torch)
    if arm == "tilelang_graph":
        sys.path.insert(0, str(Path(args.opponents) / "mhc-proj" / "benchmark"))
        from mhc.tilelang.tileexamples import (
            sinkhorn_knopp_tileexamples_n4_backward, sinkhorn_knopp_tileexamples_n4_forward)
        return _graphed_explicit(lambda x: sinkhorn_knopp_tileexamples_n4_forward(x, max_iter=ITERATIONS)["T"],
                                 lambda g, y: sinkhorn_knopp_tileexamples_n4_backward(g, y)["D"], torch)
    if arm == "triton_sinkhorn":
        sys.path.insert(0, str(Path(args.opponents) / "triton-sinkhorn"))
        from mhc.layer import FusedMHC
        return autograd(FusedMHC(mhc_iters=ITERATIONS))
    if arm == "mhc_proj_sinkhorn":
        sys.path.insert(0, str(Path(args.opponents) / "mhc-proj"))
        from mhc_proj import MHCSinkhornN4
        return autograd(MHCSinkhornN4(max_iter=ITERATIONS))
    if arm == "mhc_proj_newton":
        sys.path.insert(0, str(Path(args.opponents) / "mhc-proj"))
        from mhc_proj import MHCProjectionN4
        return autograd(MHCProjectionN4(tol=1e-6))
    if arm == "tilelang":
        sys.path.insert(0, str(Path(args.opponents) / "mhc-proj" / "benchmark"))
        from mhc.tilelang.tileexamples import (
            sinkhorn_knopp_tileexamples_n4_backward, sinkhorn_knopp_tileexamples_n4_forward)

        def run(values, upstream):
            output = sinkhorn_knopp_tileexamples_n4_forward(values, max_iter=ITERATIONS)["T"]
            if upstream is None:
                return output, None
            return output, sinkhorn_knopp_tileexamples_n4_backward(upstream, output)["D"]
        return run
    raise ValueError(arm)


def _versions(torch):
    info = {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(), "host": socket.gethostname(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        import triton
        info["triton"] = triton.__version__
        info["triton_path"] = triton.__file__
    except ImportError:
        info["triton"] = None
    return info


def arm_main(args):
    import torch
    values, upstream, digest = _inputs(args, torch)
    run = _build(args.arm, args, torch)
    record = {"arm": args.arm, "input_sha256": digest, "versions": _versions(torch), "samples_seconds": {},
              "first_call_seconds": {}}
    for mode, grad in (("f_k", None), ("fb_k", upstream)):
        for index in range(args.warmup + args.inner_repeat):
            torch.cuda.synchronize()
            start = time.perf_counter()
            output, gradient = run(values, grad)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if index == 0:
                record["first_call_seconds"][mode] = elapsed
            elif index >= args.warmup:
                record["samples_seconds"].setdefault(mode, []).append(elapsed)
            del output, gradient
    if args.quality:
        reference_input = values.double().requires_grad_()
        reference = _reference(reference_input)
        reference_grad = torch.autograd.grad((reference * upstream.double()).sum(), reference_input)[0]
        output, gradient = run(values, upstream)
        output, gradient = output.detach().double(), gradient.double()
        record["quality"] = {
            "forward_max_abs": float((output - reference.detach()).abs().max()),
            "gradient_rel_l2": float((gradient - reference_grad).norm() / reference_grad.norm()),
            "row_l1_max": float((output.sum(-1) - 1).abs().sum(-1).max()),
            "column_l1_max": float((output.sum(-2) - 1).abs().sum(-1).max()),
            "finite": bool(torch.isfinite(output).all() and torch.isfinite(gradient).all()),
        }
    Path(args.output).write_text(json.dumps(record, indent=1), encoding="utf-8")


def _depths(args):
    """Untimed: iterations each problem needs to reach two-sided L1 <= 1e-4 (cap 500)."""
    import torch
    values, _, _ = _inputs(args, torch)
    plan = values.double().exp()
    total = values.shape[0]
    depth = torch.full((total,), 500, dtype=torch.int32, device=values.device)
    for step in range(1, 501):
        plan = plan / plan.sum(-1, keepdim=True)
        plan = plan / plan.sum(-2, keepdim=True)
        residual = torch.maximum((plan.sum(-1) - 1).abs().sum(-1), (plan.sum(-2) - 1).abs().sum(-1))
        depth[(depth == 500) & (residual <= 1e-4)] = step
        if step == ITERATIONS:
            at_k = residual.clone()
    depth = depth.cpu().float()
    return {"quantiles": {str(q): float(torch.quantile(depth, q / 100)) for q in (0, 50, 90, 99, 100)},
            "not_converged_at_20": float((at_k > 1e-4).float().mean()),
            "residual_at_20_max": float(at_k.max()), "r_work": float(total * depth.max() / depth.sum())}


def cell_main(args):
    arms = [arm for arm in args.arms.split(",") if args.n == 4 or arm not in N4_ONLY]
    work = Path(args.output).with_suffix("")
    work.mkdir(parents=True, exist_ok=True)
    common = ["--n", str(args.n), "--batch", str(args.batch), "--sigma", str(args.sigma), "--seed", str(args.seed),
              "--solver", args.solver, "--opponents", args.opponents, "--warmup", str(args.warmup),
              "--inner-repeat", str(args.inner_repeat)] + (["--logits", args.logits] if args.logits else [])
    env_for = json.loads(args.arm_env)
    blocks = []
    for block in range(args.blocks):
        order = arms[block % len(arms):] + arms[:block % len(arms)]
        row = {"index": block, "order": order, "arms": {}}
        for arm in order:
            out = work / f"block{block:02d}_{arm}.json"
            env = os.environ.copy()
            env["PYTHONPATH"] = env_for.get(arm, env_for.get("default", ""))
            command = [sys.executable, "-m", "benchmarks.mhc.layer", "arm", "--arm", arm,
                       "--output", str(out)] + common + (["--quality"] if block == 0 else [])
            completed = subprocess.run(command, env=env, capture_output=True, text=True)
            if completed.returncode != 0:
                row["arms"][arm] = {"error": completed.stderr[-4000:]}
                continue
            row["arms"][arm] = json.loads(out.read_text(encoding="utf-8"))
        blocks.append(row)
    import torch  # noqa: F401  (depth statistics need CUDA in this process)
    result = {"schema": "inloop_mhc_v1", "evidence_scope": "mHC layer (Table 1(b))",
              "n": args.n, "batch": args.batch, "sigma": args.sigma, "logits": args.logits,
              "iterations": ITERATIONS, "epsilon": EPSILON, "arms": arms, "same_map_arms": list(SAME_MAP),
              "solver": args.solver, "solver_source_ref": args.solver_source_ref,
              "depth": _depths(args), "blocks": blocks, "command": sys.argv}
    Path(args.output).write_text(json.dumps(result, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cell", "arm"))
    parser.add_argument("--arm")
    parser.add_argument("--arms", default="drain,drain_unchecked,drain_graph,pytorch,pytorch_compiled,pytorch_graphs,"
                                          "triton_sinkhorn,mhc_proj_sinkhorn,tilelang,mhc_proj_newton")
    parser.add_argument("--arm-env", default="{}", help="JSON map arm -> PYTHONPATH ('default' for the rest)")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260925)
    parser.add_argument("--logits")
    parser.add_argument("--solver", required=True)
    parser.add_argument("--solver-source-ref", default="")
    parser.add_argument("--opponents", required=True)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--inner-repeat", type=int, default=10)
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    (cell_main if args.action == "cell" else arm_main)(args)


if __name__ == "__main__":
    main()
