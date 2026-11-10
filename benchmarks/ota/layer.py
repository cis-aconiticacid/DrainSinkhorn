"""Table 1(a): OTA label assignment, fixed 50 column-first Sinkhorn iterations per training batch.

Inputs are the problems captured by ``benchmarks/ota/capture_ota.py`` (``--problems`` dir
with ``bBB_iII_<image_id>.npz``: ``C`` [(G+1), A], ``mu``, ``nu``). One call of an arm
computes the transport plans of all 16 problems of one training batch, starting from
the problems on the device, including any per-call preparation (padding, transposes,
layout conversion, validation).

The official map is 50 iterations of OTA's ``SinkhornDistance``: v (anchor/column
potential) first, then u, with log(marginal + 1e-8), u = v = 1 at start.
Arms that reproduce it:
  ota_official  the official per-image loop with the unmodified SinkhornDistance class
  ota_padded    the same updates batched over one zero-padded [16, R, A] tensor
  drain         drainsinkhorn.solve_batch on transposed views (C.t(), nu, mu); its
                row-then-column order on C.t() is OTA's column-then-row order on C
  pot           POT ot.batch.solve_batch(log_sinkhorn), padded and transposed for the
                same reason (POT updates rows first)
  ott_jax       OTT-JAX jit(vmap(Sinkhorn)) on the padded batch (OTT updates g first)
The initial potentials differ between arms only by a constant (a gauge), which does
not change the plan. Quality (untimed, once): max |pi - pi_FP64| against the official
map evaluated in float64, and the fraction of anchors whose OTA assignment (argmax over
rows of pi after OTA's per-row max rescale) differs from the FP64 map's.

``step-share`` times one torchvision FCOS training step (forward + loss + backward) on
one captured batch next to the full official get_ground_truth for that batch, with the
official Sinkhorn and with DrainSinkhorn in its place.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

ITERATIONS = 50
EPSILON = 0.1
SAME_MAP = ("ota_official", "ota_padded", "drain", "pot", "ott_jax", "ott_jax_bucketed")
FORWARD_GATE = 1e-4  # protocol: max |pi - pi_FP64 of the same map|
CAPTURE = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------------
def _batch_ids(spec):
    ids = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        ids += list(range(int(lo), int(hi or lo) + 1))
    return ids


def _load(args, torch):
    """{batch index: [dict(C, mu, nu, image_id)]} on the GPU, plus an input digest."""
    import numpy as np
    files = {}
    for path in sorted(Path(args.problems).glob("b*_i*_*.npz")):
        batch, pos = map(int, re.match(r"b(\d+)_i(\d+)_", path.name).groups())
        files.setdefault(batch, []).append((pos, path))
    digest = hashlib.sha256()
    batches = {}
    for b in _batch_ids(args.batches):
        problems = []
        for _, path in sorted(files[b]):
            z = np.load(path)
            for key in ("C", "mu", "nu"):
                digest.update(z[key].tobytes())
            problems.append({key: torch.from_numpy(z[key]).cuda() for key in ("C", "mu", "nu")}
                            | {"image_id": int(z["image_id"])})
        # One call per GPU: OTA trains 16 images on 8 GPUs, so each GPU assigns its own group.
        size = args.call_size or len(problems)
        for start in range(0, len(problems), size):
            batches[b if size == len(problems) else f"{b}-{start // size}"] = problems[start:start + size]
    return batches, digest.hexdigest()


def _official_class():
    sys.path.insert(0, str(CAPTURE))
    from ota_official import SinkhornDistance
    return SinkhornDistance


def _pad(batch, torch, transpose=False, fill=0.0, shape=None):
    """Padded [B, R, A] cost (or [B, A, R] if transpose), marginals, and masks of the real entries.

    ``shape=(R, A)`` pads to a fixed shape instead of the batch's own maximum.
    """
    rows = max(p["C"].shape[0] for p in batch) if shape is None else shape[0]
    cols = max(p["C"].shape[1] for p in batch) if shape is None else shape[1]
    cost = batch[0]["C"].new_full((len(batch), rows, cols), fill)
    row_ok = torch.zeros((len(batch), rows), dtype=torch.bool, device=cost.device)
    col_ok = torch.zeros((len(batch), cols), dtype=torch.bool, device=cost.device)
    mu = cost.new_zeros((len(batch), rows))
    nu = cost.new_zeros((len(batch), cols))
    for i, p in enumerate(batch):
        r, a = p["C"].shape
        cost[i, :r, :a] = p["C"]
        mu[i, :r] = p["mu"]
        nu[i, :a] = p["nu"]
        row_ok[i, :r] = True
        col_ok[i, :a] = True
    if transpose:
        cost = cost.transpose(1, 2).contiguous()
    return cost, mu, nu, row_ok, col_ok


def _unpad(plan, batch, transpose=False):
    out = []
    for i, p in enumerate(batch):
        r, a = p["C"].shape
        out.append(plan[i, :a, :r].t() if transpose else plan[i, :r, :a])
    return out


# ----------------------------------------------------------------------------
# arms: run(batch) -> list of plans [(G+1), A]
# ----------------------------------------------------------------------------
def _build(arm, args, torch):
    info = {}
    if arm == "ota_official":
        sinkhorn = _official_class()(eps=EPSILON, max_iter=ITERATIONS)

        def run(batch):
            return [sinkhorn(p["mu"], p["nu"], p["C"])[1] for p in batch]
        return run, info

    if arm == "ota_padded":
        # A practitioner's batched version of the official loop: same update formulas,
        # padded rows/columns pinned to a -inf potential (zero mass, no contribution).
        def run(batch):
            cost, mu, nu, row_ok, col_ok = _pad(batch, torch)
            log_mu, log_nu = torch.log(mu + 1e-8), torch.log(nu + 1e-8)
            neg_inf = torch.tensor(-float("inf"), device=cost.device)
            u = torch.where(row_ok, 1.0, neg_inf)
            v = torch.where(col_ok, 1.0, neg_inf)
            for _ in range(ITERATIONS):
                m = (-cost + u.unsqueeze(-1) + v.unsqueeze(-2)) / EPSILON
                v = torch.where(col_ok, EPSILON * (log_nu - torch.logsumexp(m.transpose(-2, -1), -1)) + v,
                                neg_inf)
                m = (-cost + u.unsqueeze(-1) + v.unsqueeze(-2)) / EPSILON
                u = torch.where(row_ok, EPSILON * (log_mu - torch.logsumexp(m, -1)) + u, neg_inf)
            plan = torch.exp((-cost + u.unsqueeze(-1) + v.unsqueeze(-2)) / EPSILON)
            return _unpad(plan, batch)
        return run, info

    if arm == "drain":
        sys.path.insert(0, str(Path(args.solver) / "src"))
        import drainsinkhorn
        info["drainsinkhorn_path"] = drainsinkhorn.__file__

        def run(batch):
            result = drainsinkhorn.solve_batch(
                [p["C"].t() for p in batch], [p["nu"] for p in batch], [p["mu"] for p in batch],
                EPSILON, iterations=ITERATIONS, output="plan")
            info["backend"] = sorted(set(result.backend))
            return [plan.t() for plan in result.plan]
        return run, info

    if arm == "pot":
        import ot
        info["pot"] = ot.__version__

        def run(batch):
            # Transposed problem: POT updates its first marginal (here the anchors) first.
            # POT starts from zero potentials, so padded entries would enter its first
            # update; cost 1e6 (OTA's own mask value) makes them exactly zero there
            # (with cost 0 the map changes by ~2e-2).
            cost, mu, nu, row_ok, col_ok = _pad(batch, torch, transpose=True, fill=1e6)
            a = torch.where(col_ok, nu + 1e-8, 0.0)  # OTA's log(nu + 1e-8)
            b = torch.where(row_ok, mu + 1e-8, 0.0)
            solved = ot.batch.solve_batch(M=cost, reg=EPSILON, a=a, b=b, max_iter=ITERATIONS, tol=0.0,
                                          solver="log_sinkhorn", reg_type="entropy", grad="detach")
            return _unpad(solved.plan, batch, transpose=True)
        return run, info

    if arm in ("ott_jax", "ott_jax_bucketed"):
        # ott_jax_bucketed pads every call to one fixed shape (the largest in the run), so JAX
        # compiles once instead of once per new padded shape.
        shape = args.bucket_shape if arm == "ott_jax_bucketed" else None
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        import jax
        import numpy as np
        jax.config.update("jax_default_matmul_precision", "highest")
        from ott.geometry import geometry
        from ott.problems.linear import linear_problem
        from ott.solvers.linear import sinkhorn
        gpu = bool([d for d in jax.devices() if d.platform == "gpu"])
        info.update(ott=__import__("ott").__version__, jax=jax.__version__,
                    jax_backend="gpu" if gpu else "cpu (validation only, not a timing result)")
        solver = sinkhorn.Sinkhorn(lse_mode=True, threshold=0.0, min_iterations=ITERATIONS,
                                   max_iterations=ITERATIONS, inner_iterations=ITERATIONS)

        def one(cost, a, b):
            geom = geometry.Geometry(cost_matrix=cost, epsilon=EPSILON, scale_cost=1.0)
            return solver(linear_problem.LinearProblem(geom, a=a, b=b))
        # The timed call returns only the plan. With a fixed iteration count OTT's convergence
        # checks feed only n_iters, and XLA drops them when n_iters is not returned; asking for
        # n_iters in the same call made it about 0.7 ms slower per 2-image call. The count is
        # read in a separate untimed call.
        solve = jax.jit(jax.vmap(lambda c, a, b: one(c, a, b).matrix))
        count = jax.jit(jax.vmap(lambda c, a, b: one(c, a, b).n_iters))

        def inputs(batch):
            cost, mu, nu, row_ok, col_ok = _pad(batch, torch, fill=1e6, shape=shape)  # same reason as pot
            a = torch.where(row_ok, mu + 1e-8, 0.0)  # OTA's log(mu + 1e-8)
            b = torch.where(col_ok, nu + 1e-8, 0.0)
            if gpu:
                return [jax.dlpack.from_dlpack(t) for t in (cost, a, b)]
            return [t.cpu().numpy() for t in (cost, a, b)]

        def run(batch):
            plan = solve(*inputs(batch))
            plan = torch.from_dlpack(plan) if gpu else torch.from_numpy(np.array(plan)).cuda()
            return _unpad(plan, batch)
        info["iterations_of"] = lambda batch: np.asarray(count(*inputs(batch))).tolist()
        return run, info
    raise ValueError(arm)


def _reference(batch, torch):
    """The official map in float64."""
    sinkhorn = _official_class()(eps=EPSILON, max_iter=ITERATIONS)
    return [sinkhorn(p["mu"].double(), p["nu"].double(), p["C"].double())[1] for p in batch]


def _assignment(pi):
    """OTA's matched_gt_inds: rescale rows to max 1, then argmax over rows."""
    return (pi / pi.max(dim=1).values.unsqueeze(1)).argmax(dim=0)


def _versions(torch):
    info = {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(), "host": socket.gethostname(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "tf32": {"cudnn": torch.backends.cudnn.allow_tf32, "matmul": torch.backends.cuda.matmul.allow_tf32}}
    try:
        import triton
        info["triton"] = triton.__version__
    except ImportError:
        info["triton"] = None
    return info


def _time(fn, torch, warmup, repeat):
    """(first call seconds, timed samples) with CUDA synchronization around each call."""
    first, samples = None, []
    for index in range(warmup + repeat):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if index == 0:
            first = elapsed
        elif index >= warmup:
            samples.append(elapsed)
    return first, samples


def arm_main(args):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    batches, digest = _load(args, torch)
    args.bucket_shape = (max(p["C"].shape[0] for bt in batches.values() for p in bt),
                         max(p["C"].shape[1] for bt in batches.values() for p in bt))
    run, info = _build(args.arm, args, torch)
    iterations_of = info.pop("iterations_of", None)
    iterations = set()
    record = {"arm": args.arm, "input_sha256": digest, "versions": _versions(torch), "arm_info": info,
              "batches": {}}
    for b, batch in batches.items():
        first, samples = _time(lambda: run(batch), torch, args.warmup, args.inner_repeat)
        if iterations_of is not None:
            iterations.update(iterations_of(batch))
        row = {"rows": [p["C"].shape[0] for p in batch], "anchors": [p["C"].shape[1] for p in batch],
               "first_call_seconds": first, "samples_seconds": samples,
               "median_seconds": statistics.median(samples)}
        if args.quality:
            plans = run(batch)
            reference = _reference(batch, torch)
            max_abs, changed, total, finite = 0.0, 0, 0, True
            for plan, ref in zip(plans, reference):
                plan = plan.double()
                finite &= bool(torch.isfinite(plan).all())
                max_abs = max(max_abs, float((plan - ref).abs().max()))
                changed += int((_assignment(plan) != _assignment(ref)).sum())
                total += plan.shape[1]
            row["quality"] = {"forward_max_abs": max_abs, "assignment_changed_fraction": changed / total,
                              "assignment_changed_anchors": changed, "finite": finite}
        record["batches"][str(b)] = row
    if iterations_of is not None:
        info["n_iters"] = sorted(iterations)
    record["arm_info"] = info
    Path(args.output).write_text(json.dumps(record, indent=1), encoding="utf-8")


def _summary(blocks, arms):
    """Per arm: median over batches of the per-batch median, per block; quality from block 0."""
    out = {}
    for arm in arms:
        per_block = []
        quality = None
        for block in blocks:
            rec = block["arms"].get(arm, {})
            if "batches" not in rec:
                continue
            per_block.append(statistics.median(r["median_seconds"] for r in rec["batches"].values()))
            if quality is None and all("quality" in r for r in rec["batches"].values()):
                q = [r["quality"] for r in rec["batches"].values()]
                quality = {"forward_max_abs_median": statistics.median(x["forward_max_abs"] for x in q),
                           "forward_max_abs_max": max(x["forward_max_abs"] for x in q),
                           "assignment_changed_fraction_median":
                               statistics.median(x["assignment_changed_fraction"] for x in q),
                           "assignment_changed_fraction_max": max(x["assignment_changed_fraction"] for x in q),
                           "passes_forward_gate": all(x["forward_max_abs"] <= FORWARD_GATE and x["finite"]
                                                      for x in q)}
        out[arm] = {"median_batch_seconds_per_block": per_block, "quality": quality}
    return out


def cell_main(args):
    arms = args.arms.split(",")
    work = Path(args.output).with_suffix("")
    work.mkdir(parents=True, exist_ok=True)
    common = ["--problems", args.problems, "--batches", args.batches, "--solver", args.solver,
              "--warmup", str(args.warmup), "--inner-repeat", str(args.inner_repeat)]
    if args.call_size:
        common += ["--call-size", str(args.call_size)]
    env_for = json.loads(args.arm_env)
    blocks = []
    for block in range(args.blocks):
        order = arms[block % len(arms):] + arms[:block % len(arms)]
        row = {"index": block, "order": order, "arms": {}}
        for arm in order:
            out = work / f"block{block:02d}_{arm}.json"
            env = os.environ.copy()
            env["PYTHONPATH"] = env_for.get(arm, env_for.get("default", ""))
            command = [sys.executable, "-m", "benchmarks.ota.layer", "arm", "--arm", arm,
                       "--output", str(out)] + common + (["--quality"] if block == 0 else [])
            completed = subprocess.run(command, env=env, capture_output=True, text=True)
            if completed.returncode != 0:
                row["arms"][arm] = {"error": completed.stderr[-4000:]}
                continue
            row["arms"][arm] = json.loads(out.read_text(encoding="utf-8"))
        blocks.append(row)
    result = {"schema": "inloop_ota_v1", "evidence_scope": "In-loop OT benchmark R-2 (formal)",
              "problems": args.problems, "batches": _batch_ids(args.batches), "iterations": ITERATIONS,
              "epsilon": EPSILON, "arms": arms, "same_map_arms": list(SAME_MAP), "forward_gate": FORWARD_GATE,
              "solver": args.solver, "solver_source_ref": args.solver_source_ref,
              "summary": _summary(blocks, arms), "blocks": blocks, "command": sys.argv}
    Path(args.output).write_text(json.dumps(result, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------
# step-share
# ----------------------------------------------------------------------------
def step_share_main(args):
    import numpy as np
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sys.path.insert(0, str(CAPTURE))
    import capture_ota as cap
    from ota_official import OTAAssigner
    from torchvision.models.detection.image_list import ImageList
    sys.path.insert(0, str(Path(args.solver) / "src"))
    import drainsinkhorn

    def one(batch, offset):
        # The captured batch: image ids, ground truth and sizes come from its npz files.
        paths = sorted(Path(args.problems).glob(f"b{batch:02d}_i*_*.npz"))[offset:offset + args.step_images]
        meta = [np.load(p) for p in paths]
        ids = [int(z["image_id"]) for z in meta]
        recs, _ = cap.load_records(args)
        by_id = {r["image_id"]: r for r in recs}
        jpegs = {r["image_id"]: data for r, data in cap.iter_images(args, [by_id[i] for i in ids])}
        hp, wp = (int(v) for v in meta[0]["padded_hw"])
        x = torch.zeros((len(ids), 3, hp, wp))
        sizes = []
        for k, (i, z) in enumerate(zip(ids, meta)):
            nh, nw = (int(v) for v in z["resized_hw"])
            x[k, :, :nh, :nw] = cap.load_image(jpegs[i], nh, nw, (by_id[i]["orig_h"], by_id[i]["orig_w"]))
            sizes.append((nh, nw))
        x = x.cuda()
        labels = torch.tensor(cap.COCO80_IDS)
        targets = [{"boxes": torch.from_numpy(z["gt_boxes"]).cuda(),
                    "labels": labels[torch.from_numpy(z["gt_classes"])].cuda()} for z in meta]
        model = cap.build_model(args.weights, torch.device("cuda")).train()

        def net_step():
            # torchvision FCOS forward + its own loss + backward (AMP off, TF32 off)
            feats = list(model.backbone(x).values())
            head = model.head(feats)
            anchors = model.anchor_generator(ImageList(x, sizes), feats)
            losses = model.compute_loss(targets, head, anchors, [f.shape[-2] * f.shape[-1] for f in feats])
            sum(losses.values()).backward()
            model.zero_grad(set_to_none=True)

        with torch.no_grad():
            feats = list(model.backbone(x).values())
            inputs = cap.ota_head_inputs(model, x, sizes, feats, model.head(feats))
            del feats
        gts = [(t["boxes"], torch.from_numpy(z["gt_classes"]).cuda()) for t, z in zip(targets, meta)]
        assigner = OTAAssigner(
            num_classes=cap.OTA["NUM_CLASSES"], fpn_strides=cap.OTA["FPN_STRIDES"],
            focal_loss_alpha=cap.OTA["FOCAL_LOSS_ALPHA"], focal_loss_gamma=cap.OTA["FOCAL_LOSS_GAMMA"],
            reg_weight=cap.OTA["REG_WEIGHT"], top_candidates=cap.OTA["TOP_CANDIDATES"],
            sinkhorn_eps=cap.OTA["SINKHORN_EPS"], sinkhorn_iter=cap.OTA["SINKHORN_ITER"],
            bbox_reg_weights=cap.OTA["BBOX_REG_WEIGHTS"])

        def build():
            return [assigner.build_problem(s, b, c, cls, ltrb) for (s, cls, ltrb), (b, c) in zip(inputs, gts)]

        def drain_plans(problems):
            result = drainsinkhorn.solve_batch(
                [p["C"].t() for p in problems], [p["nu"] for p in problems], [p["mu"] for p in problems],
                EPSILON, iterations=ITERATIONS, output="plan")
            return [plan.t() for plan in result.plan]

        def gt_official():
            return [assigner.assign_one_image(s, b, c, cls, ltrb) for (s, cls, ltrb), (b, c) in zip(inputs, gts)]

        def gt_drain():
            problems = build()
            return [assigner.assign_from_plan(p, pi) for p, pi in zip(problems, drain_plans(problems))]

        prebuilt = build()
        parts = {
            "net_forward_loss_backward": net_step,
            "get_ground_truth_official": gt_official,
            "sinkhorn_official": lambda: [assigner.sinkhorn(p["mu"], p["nu"], p["C"]) for p in prebuilt],
            "get_ground_truth_drain": gt_drain,
            "sinkhorn_drain": lambda: drain_plans(prebuilt),
        }
        ms = {}
        for name, fn in parts.items():
            _, samples = _time(fn, torch, args.warmup, args.inner_repeat)
            ms[name] = 1e3 * statistics.median(samples)
        # The assignment must not change: compare OTA targets from both versions once.
        official, drain = gt_official(), gt_drain()
        changed = sum(int((o["gt_classes"] != d["gt_classes"]).sum()) for o, d in zip(official, drain))
        net, off, dr = ms["net_forward_loss_backward"], ms["get_ground_truth_official"], ms["get_ground_truth_drain"]
        record = {
            "schema": "inloop_ota_step_share_v1", "images": ids, "padded_hw": [hp, wp],
            "rows": [p["C"].shape[0] for p in prebuilt], "anchors": prebuilt[0]["C"].shape[1],
            "median_ms": ms, "anchors_with_changed_class_target": changed,
            "share": {"assignment_of_step_official": off / (net + off),
                      "sinkhorn_of_step_official": ms["sinkhorn_official"] / (net + off),
                      "assignment_of_step_drain": dr / (net + dr),
                      "sinkhorn_of_step_drain": ms["sinkhorn_drain"] / (net + dr),
                      "step_speedup": (net + off) / (net + dr)},
            "note": "step = torchvision FCOS forward + its own FCOS loss + backward, plus OTA get_ground_truth "
                    "timed separately and added; OTA's own losses() are not reproduced",
            "versions": _versions(torch) | {"torch_cuda_max_memory_gb": torch.cuda.max_memory_allocated() / 2**30},
            "command": sys.argv,
        }
        record["step"], record["offset"] = batch, offset
        return record

    # One call per (step, image offset): e.g. every GPU's pair of every captured step.
    runs = [(b, o) for b in _batch_ids(args.step_batch) for o in _batch_ids(args.step_offset)]
    records = [one(b, o) for b, o in runs]
    if len(records) == 1:
        record = records[0]
    else:
        keys = records[0]["share"]
        record = {
            "schema": "inloop_ota_step_share_multi_v1", "records": records,
            "anchors_with_changed_class_target": sum(r["anchors_with_changed_class_target"] for r in records),
            "share_median": {k: statistics.median(r["share"][k] for r in records) for k in keys},
            "share_range": {k: [min(r["share"][k] for r in records), max(r["share"][k] for r in records)] for k in keys},
            "median_ms_median": {k: statistics.median(r["median_ms"][k] for r in records) for k in records[0]["median_ms"]},
            "command": sys.argv,
        }
    Path(args.output).write_text(json.dumps(record, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("cell", "arm", "step-share"))
    parser.add_argument("--arm")
    parser.add_argument("--arms", default="ota_official,ota_padded,drain,pot,ott_jax")
    parser.add_argument("--arm-env", default="{}", help="JSON map arm -> PYTHONPATH ('default' for the rest)")
    parser.add_argument("--problems", required=True, help="capture dir 'problems' with b*_i*_*.npz")
    parser.add_argument("--batches", default="0-19", help="e.g. 0-19 or 0,3,5")
    parser.add_argument("--call-size", type=int, default=None,
                        help="images per solver call (a GPU's share of the step); default: the whole batch")
    parser.add_argument("--solver", required=True, help="DrainSinkhorn source root (contains src/)")
    parser.add_argument("--solver-source-ref", default="")
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--inner-repeat", type=int, default=10)
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--output", required=True)
    # step-share only: image source and weights, as in capture_ota.py
    parser.add_argument("--parquet", nargs="+")
    parser.add_argument("--ann-json")
    parser.add_argument("--image-dir")
    parser.add_argument("--crowd-ids", default=str(CAPTURE / "coco_val2017_crowd_ann_ids.txt"))
    parser.add_argument("--weights")
    parser.add_argument("--step-batch", default="0", help="captured steps, e.g. 0 or 0-19")
    parser.add_argument("--step-images", type=int, default=16, help="images per call")
    parser.add_argument("--step-offset", default="0", help="first image of each call, e.g. 0 or 0,2,4,6,8,10,12,14")
    args = parser.parse_args()
    {"cell": cell_main, "arm": arm_main, "step-share": step_share_main}[args.action](args)


if __name__ == "__main__":
    main()
