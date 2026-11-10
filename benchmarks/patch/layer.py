"""Table 1(c): GeoTransformer fine-level patch matching on real 3DMatch pairs, fixed 100 Sinkhorn iterations.

Inputs are the problems captured by ``benchmarks/patch/capture_geotransformer.py`` (``--problems``
dir with ``pairNNNN.npz``: ``scores`` (256, 64, 64), ``row_masks``, ``col_masks``, learned ``alpha``).
One call of an arm solves the 256 patch problems of one scan pair (the official loader runs one pair
per step) and returns the official module's output: log matching scores (256, 65, 65), dustbin last,
masked entries at -1e12. Timing starts from scores and masks on the device and includes each arm's
own preparation (padding, compaction, layout conversion).

The official map is 100 iterations of GeoTransformer's ``LearnableLogOptimalTransport`` (row
potential first, zero start). Arms that reproduce it:
  geo_official  the unmodified official module
  drain         DrainSinkhorn behind the official interface (benchmarks/patch/drain_ot.py): each
                problem compacted to its valid rows and columns plus the dustbin, then scattered back
  pot           POT ot.batch.solve_batch(log_sinkhorn) on the official padded (256, 65, 65) problem,
                zero mass on masked points (POT updates rows first)
  ott_jax       OTT-JAX jit(vmap(Sinkhorn)) on the same padded problem, transposed because OTT updates
                its second potential first
Quality (untimed, once): max |exp(out) - exp(out_FP64)| over unmasked entries against the official
module run in float64. exp(out) is (m + n) times the transport plan, so this is stricter than a gate
on the plan itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from benchmarks.ota.layer import _time, _versions

ITERATIONS = 100
SAME_MAP = ("geo_official", "drain", "pot", "ott_jax")
FORWARD_GATE = 1e-4
MASKED = -1e12
CAPTURE = Path(__file__).resolve().parent


def _load(args, torch):
    """[(name, scores, row_masks, col_masks, alpha)] on the GPU, plus an input digest."""
    import numpy as np
    digest = hashlib.sha256()
    pairs = []
    for path in sorted(Path(args.problems).glob("pair*.npz")):
        z = np.load(path)
        for key in ("scores", "row_masks", "col_masks", "alpha"):
            digest.update(z[key].tobytes())
        pairs.append((path.stem, torch.from_numpy(z["scores"]).cuda(), torch.from_numpy(z["row_masks"]).cuda(),
                      torch.from_numpy(z["col_masks"]).cuda(), float(z["alpha"])))
    return pairs, digest.hexdigest()


def _official(alpha, repo, torch):
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from geotransformer.modules.sinkhorn.learnable_sinkhorn import LearnableLogOptimalTransport
    module = LearnableLogOptimalTransport(ITERATIONS).cuda()
    with torch.no_grad():
        module.alpha.fill_(alpha)
    return module


def _padded(scores, row_masks, col_masks, alpha, torch):
    """The official padded problem as cost = -scores (dustbin last) and marginals, zero mass on masked points."""
    batch, rows, cols = scores.shape
    cost = scores.new_full((batch, rows + 1, cols + 1), -alpha)
    cost[:, :rows, :cols] = -scores
    m, n = row_masks.sum(1).to(scores.dtype), col_masks.sum(1).to(scores.dtype)
    total = m + n
    a = torch.cat([row_masks.to(scores.dtype) / total[:, None], (n / total)[:, None]], 1)
    b = torch.cat([col_masks.to(scores.dtype) / total[:, None], (m / total)[:, None]], 1)
    return cost, a, b, total


def _official_layout(plan, row_masks, col_masks, total, torch):
    """log(plan) + log(m + n) on unmasked entries, -1e12 elsewhere: the official module's output."""
    ones = torch.ones_like(row_masks[:, :1])
    valid = torch.cat([row_masks, ones], 1)[:, :, None] & torch.cat([col_masks, ones], 1)[:, None, :]
    return torch.where(valid, torch.log(plan) + torch.log(total)[:, None, None], MASKED)


# ----------------------------------------------------------------------------
# arms: run(scores, row_masks, col_masks) -> official output (B, M+1, N+1)
# ----------------------------------------------------------------------------
def _build(arm, alpha, args, torch):
    info = {}
    if arm == "geo_official":
        module = _official(alpha, args.geo_repo, torch)
        return (lambda s, r, c: module(s, r, c)), info

    if arm == "drain":
        sys.path[:0] = [str(Path(args.solver) / "src"), str(CAPTURE)]
        import drainsinkhorn
        from drain_ot import DrainLogOptimalTransport
        info["drainsinkhorn_path"] = drainsinkhorn.__file__

        class Recorded:
            """Passes calls through to the solver and keeps the route it reports."""

            def solve(self, *a, **k):
                result = drainsinkhorn.solve(*a, **k)
                info["backend"] = getattr(result, "backend", None)
                return result
        module = DrainLogOptimalTransport(Recorded(), ITERATIONS, alpha=torch.tensor(alpha, device="cuda"))
        return (lambda s, r, c: module(s, r, c)), info

    if arm == "pot":
        import ot
        info["pot"] = ot.__version__

        def run(scores, row_masks, col_masks):
            cost, a, b, total = _padded(scores, row_masks, col_masks, alpha, torch)
            solved = ot.batch.solve_batch(M=cost, reg=1.0, a=a, b=b, max_iter=ITERATIONS, tol=0.0,
                                          solver="log_sinkhorn", reg_type="entropy", grad="detach")
            return _official_layout(solved.plan, row_masks, col_masks, total, torch)
        return run, info

    if arm == "ott_jax":
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        import jax
        jax.config.update("jax_default_matmul_precision", "highest")
        from ott.geometry import geometry
        from ott.problems.linear import linear_problem
        from ott.solvers.linear import sinkhorn
        if not [d for d in jax.devices() if d.platform == "gpu"]:
            raise RuntimeError("OTT-JAX has no GPU backend")
        info.update(ott=__import__("ott").__version__, jax=jax.__version__)
        solver = sinkhorn.Sinkhorn(lse_mode=True, threshold=0.0, min_iterations=ITERATIONS,
                                   max_iterations=ITERATIONS, inner_iterations=ITERATIONS)

        def one(cost, a, b):
            geom = geometry.Geometry(cost_matrix=cost, epsilon=1.0, scale_cost=1.0)
            return solver(linear_problem.LinearProblem(geom, a=a, b=b))
        # The timed call returns only the plan (see benchmarks/ota/layer.py: returning n_iters as well keeps
        # OTT's convergence checks alive, about 2.3 ms more per pair); the count is read untimed.
        solve = jax.jit(jax.vmap(lambda c, a, b: one(c, a, b).matrix))
        count = jax.jit(jax.vmap(lambda c, a, b: one(c, a, b).n_iters))

        def run(scores, row_masks, col_masks):
            cost, a, b, total = _padded(scores, row_masks, col_masks, alpha, torch)
            plan_t = solve(*(jax.dlpack.from_dlpack(t) for t in (cost.transpose(1, 2).contiguous(), b, a)))
            return _official_layout(torch.from_dlpack(plan_t).transpose(1, 2), row_masks, col_masks, total, torch)

        def iterations_of(scores, row_masks, col_masks):
            cost, a, b, _ = _padded(scores, row_masks, col_masks, alpha, torch)
            return jax.numpy.asarray(count(*(jax.dlpack.from_dlpack(t) for t in
                                             (cost.transpose(1, 2).contiguous(), b, a)))).tolist()
        info["iterations_of"] = iterations_of
        return run, info
    raise ValueError(arm)


def _reference(scores, row_masks, col_masks, alpha, repo, torch):
    """The official module in float64 (it allocates its marginals with the default dtype)."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        module = _official(alpha, repo, torch).double()
        with torch.no_grad():
            return module(scores.double(), row_masks, col_masks)
    finally:
        torch.set_default_dtype(previous)


def arm_main(args):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pairs, digest = _load(args, torch)
    alphas = {p[4] for p in pairs}
    if len(alphas) != 1:
        raise ValueError(f"captured pairs disagree on alpha: {alphas}")
    run, info = _build(args.arm, alphas.pop(), args, torch)
    iterations_of = info.pop("iterations_of", None)
    iterations = set()
    record = {"arm": args.arm, "input_sha256": digest, "versions": _versions(torch), "arm_info": info, "pairs": {}}
    with torch.no_grad():
        for name, scores, row_masks, col_masks, alpha in pairs:
            first, samples = _time(lambda: run(scores, row_masks, col_masks), torch, args.warmup, args.inner_repeat)
            row = {"problems": scores.shape[0], "first_call_seconds": first, "samples_seconds": samples,
                   "median_seconds": statistics.median(samples)}
            if iterations_of is not None:
                iterations.update(iterations_of(scores, row_masks, col_masks))
            if args.quality:
                out = run(scores, row_masks, col_masks).double()
                ref = _reference(scores, row_masks, col_masks, alpha, args.geo_repo, torch)
                valid = ref > MASKED / 10
                error = (out.exp() - ref.exp()).abs()[valid]
                row["quality"] = {"forward_max_abs": float(error.max()),
                                  "finite": bool(torch.isfinite(out[valid]).all()),
                                  "masked_agree": bool(((out > MASKED / 10) == valid).all())}
            record["pairs"][name] = row
    if iterations_of is not None:
        info["n_iters"] = sorted(iterations)
    record["arm_info"] = info
    Path(args.output).write_text(json.dumps(record, indent=1), encoding="utf-8")


def _summary(blocks, arms):
    """Per arm: median over pairs of the per-pair median, per block; quality from block 0."""
    out = {}
    for arm in arms:
        per_block, quality = [], None
        for block in blocks:
            rec = block["arms"].get(arm, {})
            if "pairs" not in rec:
                continue
            per_block.append(statistics.median(r["median_seconds"] for r in rec["pairs"].values()))
            if quality is None and all("quality" in r for r in rec["pairs"].values()):
                q = [r["quality"] for r in rec["pairs"].values()]
                quality = {"forward_max_abs_median": statistics.median(x["forward_max_abs"] for x in q),
                           "forward_max_abs_max": max(x["forward_max_abs"] for x in q),
                           "passes_forward_gate": all(x["forward_max_abs"] <= FORWARD_GATE and x["finite"]
                                                      and x["masked_agree"] for x in q)}
        out[arm] = {"median_pair_seconds_per_block": per_block, "quality": quality}
    return out


def cell_main(args):
    arms = args.arms.split(",")
    work = Path(args.output).with_suffix("")
    work.mkdir(parents=True, exist_ok=True)
    common = ["--problems", args.problems, "--geo-repo", args.geo_repo, "--solver", args.solver, "--warmup", str(args.warmup),
              "--inner-repeat", str(args.inner_repeat)]
    env_for = json.loads(args.arm_env)
    blocks = []
    for block in range(args.blocks):
        order = arms[block % len(arms):] + arms[:block % len(arms)]
        row = {"index": block, "order": order, "arms": {}}
        for arm in order:
            out = work / f"block{block:02d}_{arm}.json"
            env = os.environ.copy()
            env["PYTHONPATH"] = env_for.get(arm, env_for.get("default", ""))
            command = [sys.executable, "-m", "benchmarks.patch.layer", "arm", "--arm", arm,
                       "--output", str(out)] + common + (["--quality"] if block == 0 else [])
            completed = subprocess.run(command, env=env, capture_output=True, text=True)
            if completed.returncode != 0:
                row["arms"][arm] = {"error": completed.stderr[-4000:]}
                continue
            row["arms"][arm] = json.loads(out.read_text(encoding="utf-8"))
        blocks.append(row)
    result = {"schema": "inloop_geo_v1", "evidence_scope": "In-loop OT benchmark R-3 (formal, real 3DMatch inputs)",
              "problems": args.problems, "geo_repo": args.geo_repo, "iterations": ITERATIONS, "epsilon": 1.0, "arms": arms,
              "same_map_arms": list(SAME_MAP), "forward_gate": FORWARD_GATE, "solver": args.solver,
              "solver_source_ref": args.solver_source_ref, "summary": _summary(blocks, arms), "blocks": blocks,
              "command": sys.argv}
    Path(args.output).write_text(json.dumps(result, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("cell", "arm"))
    parser.add_argument("--arm")
    parser.add_argument("--arms", default="geo_official,drain,pot,ott_jax")
    parser.add_argument("--arm-env", default="{}", help="JSON map arm -> PYTHONPATH ('default' for the rest)")
    parser.add_argument("--problems", required=True, help="capture dir with pair*.npz")
    parser.add_argument("--geo-repo", required=True, help="GeoTransformer checkout (qinzheng93/GeoTransformer e7a135a)")
    parser.add_argument("--solver", required=True, help="DrainSinkhorn source root (contains src/)")
    parser.add_argument("--solver-source-ref", default="")
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--inner-repeat", type=int, default=10)
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    {"cell": cell_main, "arm": arm_main}[args.action](args)


if __name__ == "__main__":
    main()
