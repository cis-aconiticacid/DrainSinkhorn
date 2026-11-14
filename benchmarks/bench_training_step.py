"""
Whole training steps with the OT layer inside the model.

USE CASE: training
    What the faster layer buys in a real training step: the same model, data and optimizer, with only
    the Sinkhorn solver replaced.

Steps (paper place in brackets):
    mhc       [Table "Whole training steps"] One optimizer step of the mHC GPT
              (train_mhc_gpt.py: 16 mHC sublayers, 4 micro-batches of 8 x 512 tokens, bf16 autocast for
              attention and MLP, fused AdamW). Methods: pytorch, pytorch_compiled, drain, triton_sinkhorn,
              tilelang. --mode eager: each step as Python launches it, timed from the first micro-batch to
              the end of the optimizer step. --mode graph: --warmup steps run eagerly on a side stream
              (compilation, autotuning, optimizer state), then the whole optimizer step (forward and
              backward of 4 micro-batches, gradient clipping, capturable AdamW) is captured once in a CUDA
              graph and replayed; a replayed step is timed from copying its token batches into the graph's
              inputs to the end of the replay. Every method starts from the same seed and sees the same
              batches, so its losses must match the official loop's.
    dmcount   [Table "Whole training steps"; appendix DM-Count] DM-Count crowd counting (cvlab-stonybrook
              DM-Count cc5f2132, QNRF weights): per image 100 Sinkhorn iterations (reg 10) between the
              normalized 64 x 64 predicted density of a 512 crop and the annotated head points. official:
              its OT_Loss, a per-image loop over a scaling-domain FP32 solver that checks an L2 error every
              10 iterations; drain: one call per batch of 10 images (points padded to one size), grid side
              updated first as in the official code, loss and density gradient formed exactly as OT_Loss
              does. Timed: the OT loss with its backward on fixed model outputs, and the whole training
              step (OT, count and TV losses, backward, Adam). Block 0 also compares the two solvers with
              an FP64 log-domain run of the same 100-step map.
    dmcount-iterations  [Appendix DM-Count] How many iterations the official solver actually runs.
    ota       [Table 1(a), last column] The share of an OTA training step taken by label assignment:
              torchvision FCOS forward, its loss and backward on a captured batch, next to the official
              get_ground_truth for that batch with the official Sinkhorn and with DrainSinkhorn in its
              place; also checks that no anchor's class target changes.
    patch     [Table 1(c), in model] GeoTransformer on 32 3DMatch pairs with the released weights: the test
              forward (no gradients, through registration) and a training step (forward, the official
              OverallLoss, backward), with the official OT module and with DrainSinkhorn behind the same
              interface. The OT module's forward and backward are timed with CUDA events inside the model.

Timing: wall clock with torch.cuda.synchronize() around each step. mhc and dmcount run each method in its own
process (--arm-env sets its PYTHONPATH) with the order rotated over outer blocks and write OUT/<step>_*.csv for
analyze.py; ota and patch time both versions in one process (patch alternates their order per block) and
print their summary.

Usage (from the DrainSinkhorn root):
    python benchmarks/bench_training_step.py mhc --mode eager --data data/mhc_data --opponents opponents \\
        --blocks 15 --arm-env '{"default": "envs/triton-3.7.1", "pytorch": "", "pytorch_compiled": ""}'
    python benchmarks/bench_training_step.py dmcount --dmcount DM-Count --crops data/dmcount/crops.npz
    python benchmarks/bench_training_step.py ota --problems data/ota/capture_pg2/problems --parquet val-*.parquet \\
        --weights fcos_resnet50_fpn_coco-99b0c9b7.pth --steps 0-19 --offsets 0,2,4,6,8,10,12,14 --images 2
    python benchmarks/bench_training_step.py patch --geo-repo GEOTRANSFORMER --dataset-root data/patch/prepared \\
        --weights geotransformer-3dmatch.pth.tar
    python benchmarks/analyze.py results/steps/mhc_eager.csv --reference pytorch
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _drainsinkhorn():
    sys.path.insert(0, str(ROOT / "src"))
    import drainsinkhorn
    return drainsinkhorn


def synchronized(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return time.perf_counter() - start, out


# ----------------------------------------------------------------------------
# mHC GPT optimizer step
# ----------------------------------------------------------------------------
def mhc_arm(args):
    import train_mhc_gpt as gpt
    gpt.install(args.arm, args.opponents)
    torch.manual_seed(args.seed)
    cfg = gpt.Config()
    model = gpt.GPT(cfg).cuda()
    optimizer = gpt.make_optimizer(model, args.lr, capturable=args.mode == "graph")
    T, micro, accum = cfg.seq_len, args.micro_batch, args.grad_accum
    steps = args.warmup + args.steps
    need = steps * accum * micro * T + 1
    if args.data:
        chunk = torch.from_numpy(np.memmap(Path(args.data) / "train.bin", dtype=np.uint16, mode="r")[:need].astype(np.int64))
    else:
        chunk = torch.randint(0, cfg.vocab_size, (need,), generator=torch.Generator().manual_seed(args.seed))
    batches = [(chunk[i * micro * T:(i + 1) * micro * T].view(micro, T).cuda(),
                chunk[i * micro * T + 1:(i + 1) * micro * T + 1].view(micro, T).cuda()) for i in range(steps * accum)]
    losses, seconds = [], []
    if args.mode == "eager":
        for step in range(steps):
            def optimizer_step():
                total = 0.0
                for x, y in batches[step * accum:(step + 1) * accum]:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        loss = model(x, y) / accum
                    loss.backward()
                    total += loss.detach()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                return total
            elapsed, total = synchronized(optimizer_step)
            losses.append(float(total))
            if step >= args.warmup:
                seconds.append(elapsed)
    else:
        static_x = torch.empty((accum, micro, T), dtype=torch.long, device="cuda")
        static_y = torch.empty_like(static_x)
        total = torch.zeros((), device="cuda")

        def load(step):
            for i, (x, y) in enumerate(batches[step * accum:(step + 1) * accum]):
                static_x[i].copy_(x)
                static_y[i].copy_(y)

        def optimizer_step():
            total.zero_()
            for i in range(accum):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
                    loss = model(static_x[i], static_y[i]) / accum
                loss.backward()
                total.add_(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for step in range(args.warmup):
                load(step)
                optimizer_step()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                losses.append(float(total))
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            optimizer_step()
        for step in range(args.warmup, steps):
            elapsed, _ = synchronized(lambda: (load(step), graph.replay()))
            seconds.append(elapsed)
            losses.append(float(total))
    return [dict(phase=args.mode, median_ms=1e3 * statistics.median(seconds), losses=losses)]


# ----------------------------------------------------------------------------
# DM-Count
# ----------------------------------------------------------------------------
def dmcount_load(args):
    sys.path.insert(0, args.dmcount)
    from losses.ot_loss import OT_Loss
    from models import VGG, cfg, make_layers
    data = np.load(args.crops)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    images = (torch.from_numpy(data["images"]).permute(0, 3, 1, 2).float() / 255 - mean) / std
    points = [torch.from_numpy(data[f"points_{k:03d}"]) for k in range(len(images))]
    discrete = torch.from_numpy(data["discrete"])
    batches = [(images[s:s + 10].cuda(), [p.cuda() for p in points[s:s + 10]], discrete[s:s + 10].cuda())
               for s in range(0, len(images) - 9, 10)]
    model = VGG(make_layers(cfg["E"])).cuda()
    model.load_state_dict(torch.load(Path(args.dmcount) / "pretrained_models" / "model_qnrf.pth", map_location="cuda"))
    return model, OT_Loss(512, 8, 0, "cuda", 100, 10.0), batches


def drain_ot_loss(ot, normed_density, unnormed_density, points, ds):
    """The outputs of DM-Count's OT_Loss.forward, with one DrainSinkhorn call per batch."""
    size = ot.output_size
    coordinates = ot.cood[0]
    grid = torch.stack((coordinates.repeat(size), coordinates.repeat_interleave(size)), dim=1)  # cell i*S+j at (x_j, y_i)
    # OT_Loss skips images without points; an all-zero predicted density gives zero loss and gradient there.
    mass = normed_density.detach().sum((1, 2, 3)).tolist()
    index = [k for k, p in enumerate(points) if len(p) > 0 and mass[k] > 0]
    if not index:
        zero = (unnormed_density * 0).sum().reshape(1)
        return zero, 0.0, zero.detach(), None
    # The model normalizes by sum + 1e-6; rescaling to one shifts beta by a constant, to which the gradient is invariant.
    source = normed_density[index, 0].reshape(len(index), -1).detach()
    source = source / source.sum(1, keepdim=True)
    geometries = [ds.SquaredEuclideanGeometry(grid, points[k] / ot.c_size * 2 - 1 if ot.norm_cood else points[k]) for k in index]
    targets = [torch.full((len(points[k]),), 1.0 / len(points[k]), device=grid.device) for k in index]
    result = ds.solve(geometries, list(source), targets, reg=ot.reg, iterations=ot.num_of_iter_in_ot,
                      specialization="padded", grad="detach")
    raw = torch.stack(list(result.f))
    # OT_Loss starts the point-side scaling at 1/m, which adds reg*log(m) to beta; adding it keeps the logged
    # objective identical (the gradient is invariant to it).
    counts = torch.tensor([float(len(points[k])) for k in index], device=grid.device)
    beta = raw + ot.reg * counts.log()[:, None]
    # Cells with zero predicted density have beta = -inf; OT_Loss gives them reg*log(1e-16), which leaves the
    # loss and, through the ReLU at zero, the gradient unchanged.
    beta = torch.where(source > 0, beta, torch.full_like(beta, ot.reg * torch.log(torch.tensor(1e-16)).item()))
    density = unnormed_density[index, 0].reshape(len(index), -1)
    count = density.detach().sum(1, keepdim=True)
    image_grad = count / (count * count + 1e-8) * beta - (density.detach() * beta).sum(1, keepdim=True) / (count * count + 1e-8)
    loss = (density * image_grad.detach()).sum().reshape(1)
    objective = (normed_density[index, 0].reshape(len(index), -1) * beta).sum().reshape(1)
    wasserstein = float(torch.stack(list(result.compute_transport_cost())).sum())
    return loss, wasserstein, objective, raw


def official_distances(ot, points):
    x, y = points[:, 0:1], points[:, 1:2]
    xd = -2 * x @ ot.cood + x * x + ot.cood * ot.cood
    yd = -2 * y @ ot.cood + y * y + ot.cood * ot.cood
    return (yd.unsqueeze(2) + xd.unsqueeze(1)).view(len(points), -1)


def dmcount_compare(ot, model, batches, ds):
    """Official and DrainSinkhorn grid potentials against an FP64 log-domain run of the same 100-step map."""
    from losses.bregman_pytorch import sinkhorn
    rows = []
    with torch.no_grad():
        for images, points, _ in batches:
            mu, normed = model(images)
            mass = normed.sum((1, 2, 3)).tolist()
            index = [k for k, p in enumerate(points) if len(p) > 0 and mass[k] > 0]
            mu, normed, points = mu[index], normed[index], [points[k] for k in index]
            beta = drain_ot_loss(ot, normed, mu, points, ds)[3]
            for k, p in enumerate(points):
                distances = official_distances(ot, p)
                _, log = sinkhorn(torch.ones(len(p), device="cuda") / len(p), normed[k, 0].view(-1), distances, ot.reg,
                                  maxIter=ot.num_of_iter_in_ot, log=True)
                source = normed[k, 0].view(-1).double()
                underflow = (torch.exp(-distances / ot.reg) == 0).all(0)  # FP32 kernel column underflows to zero
                c = distances.double()
                log_a, log_b = source.log(), torch.full((len(p),), -np.log(len(p)), device="cuda", dtype=torch.float64)
                f, g = torch.zeros_like(log_a), torch.zeros_like(log_b)
                for _ in range(ot.num_of_iter_in_ot):  # grid side first, from zero potentials
                    f = ot.reg * (log_a - torch.logsumexp((g[:, None] - c) / ot.reg, 0))
                    g = ot.reg * (log_b - torch.logsumexp((f[None, :] - c) / ot.reg, 1))
                positive = source > 0
                official = log["beta"].double() - ot.reg * np.log(len(p))  # to the same gauge
                near = positive & ~underflow
                rows.append(dict(points=len(p), drain_vs_fp64=float((beta[k][positive].double() - f[positive]).abs().max()),
                                 official_vs_fp64_near_cells=float((official[near] - f[near]).abs().max()),
                                 mass_in_underflow_cells=float(source[underflow].sum())))
    return rows


def dmcount_arm(args):
    model, ot, batches = dmcount_load(args)
    if args.arm == "drain":
        ds = _drainsinkhorn()
        loss_fn = lambda normed, density, points: drain_ot_loss(ot, normed, density, points, ds)[:3]
    else:
        loss_fn = ot.forward
    with torch.no_grad():
        outputs = [model(b[0]) for b in batches]
    ot_seconds = []
    for repeat in range(args.warmup + args.calls):  # the OT loss alone, forward and backward into the density
        for (mu, _), (_, points, _) in zip(outputs, batches):
            density = mu.detach().requires_grad_()
            normed = density / (density.sum((1, 2, 3), keepdim=True) + 1e-6)
            elapsed, _ = synchronized(lambda: loss_fn(normed, density, points)[0].backward())
            if repeat >= args.warmup:
                ot_seconds.append(elapsed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-4)
    mae, tv = torch.nn.L1Loss().cuda(), torch.nn.L1Loss(reduction="none").cuda()
    step_seconds, shares = [], []
    for repeat in range(args.warmup + args.calls):  # the whole step, as DM-Count's train_helper.py
        for images, points, discrete in batches:
            counts = torch.tensor([float(len(p)) for p in points], device="cuda")
            torch.cuda.synchronize()
            begin = time.perf_counter()
            mu, normed = model(images)
            ot_elapsed, (ot_loss, _, _) = synchronized(lambda: loss_fn(normed, mu, points))
            count_loss = mae(mu.sum((1, 2, 3)), counts)
            tv_loss = (tv(normed, discrete / (counts.view(-1, 1, 1, 1) + 1e-6)).sum((1, 2, 3)) * counts).mean(0) * 0.01
            loss = ot_loss * 0.1 + count_loss + tv_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            float(loss)  # train_helper logs loss.item() every step
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            if repeat >= args.warmup:
                step_seconds.append(elapsed)
                shares.append(ot_elapsed / elapsed)
    rows = [dict(phase="ot_loss", median_ms=1e3 * statistics.median(ot_seconds)),
            dict(phase="step", median_ms=1e3 * statistics.median(step_seconds), ot_share=statistics.median(shares))]
    if args.quality and args.arm == "drain":
        compare = dmcount_compare(ot, model, batches, ds)
        print(json.dumps(dict(drain_vs_fp64_max=max(r["drain_vs_fp64"] for r in compare),
                              official_vs_fp64_near_cells_max=max(r["official_vs_fp64_near_cells"] for r in compare))),
              file=sys.stderr)
    return rows


def dmcount_iterations(args):
    """The official solver stops when its L2 marginal error, checked every 10 iterations, is <= 1e-9, and
    breaks on NaN or inf; count its error checks per image."""
    model, ot, batches = dmcount_load(args)
    from losses.bregman_pytorch import sinkhorn
    checks, breaks = [], 0
    with torch.no_grad():
        for images, points, _ in batches:
            _, normed = model(images)
            for k, p in enumerate(points):
                if len(p) == 0:
                    continue
                printed = io.StringIO()
                with contextlib.redirect_stdout(printed):
                    _, log = sinkhorn(torch.ones(len(p), device="cuda") / len(p), normed[k, 0].view(-1),
                                      official_distances(ot, p), ot.reg, maxIter=100, log=True)
                checks.append(len(log["err"]))
                breaks += "numerical errors" in printed.getvalue()
    print(json.dumps(dict(images=len(checks), stopped_before_100=sum(c < 10 for c in checks), numerical_error_breaks=breaks)))


# ----------------------------------------------------------------------------
# OTA: share of the training step taken by label assignment
# ----------------------------------------------------------------------------
def id_list(spec):
    out = []
    for part in spec.split(","):
        low, _, high = part.partition("-")
        out += list(range(int(low), int(high or low) + 1))
    return out


def ota_step(args):
    import prepare_inputs as prep
    from torchvision.models.detection.image_list import ImageList
    ds = _drainsinkhorn()
    assigner = prep.make_assigner()
    records = {r["image_id"]: r for r in prep.load_records(args)}
    model = prep.build_fcos(args.weights, torch.device("cuda")).train()

    def drain_plans(problems):
        result = ds.solve_batch([p["C"].t() for p in problems], [p["nu"] for p in problems], [p["mu"] for p in problems],
                                prep.OTA["SINKHORN_EPS"], iterations=prep.OTA["SINKHORN_ITER"], output="plan")
        return [plan.t() for plan in result.plan]

    rows = []
    for step in id_list(args.steps):
        for offset in id_list(args.offsets):
            paths = sorted(Path(args.problems).glob(f"b{step:02d}_i*_*.npz"))[offset:offset + args.images]
            meta = [np.load(p) for p in paths]
            ids = [int(z["image_id"]) for z in meta]
            jpegs = {r["image_id"]: data for r, data in prep.iter_images(args, [records[i] for i in ids])}
            hp, wp = (int(v) for v in meta[0]["padded_hw"])
            x = torch.zeros((len(ids), 3, hp, wp))
            sizes = []
            for k, (i, z) in enumerate(zip(ids, meta)):
                nh, nw = (int(v) for v in z["resized_hw"])
                x[k, :, :nh, :nw] = prep.load_image(jpegs[i], nh, nw)
                sizes.append((nh, nw))
            x = x.cuda()
            labels = torch.tensor(prep.COCO80_IDS)
            targets = [{"boxes": torch.from_numpy(z["gt_boxes"]).cuda(),
                        "labels": labels[torch.from_numpy(z["gt_classes"])].cuda()} for z in meta]

            def network_step():  # torchvision FCOS forward, its own loss, backward (AMP off, TF32 off)
                feats = list(model.backbone(x).values())
                head = model.head(feats)
                anchors = model.anchor_generator(ImageList(x, sizes), feats)
                losses = model.compute_loss(targets, head, anchors, [f.shape[-2] * f.shape[-1] for f in feats])
                sum(losses.values()).backward()
                model.zero_grad(set_to_none=True)

            with torch.no_grad():
                feats = list(model.backbone(x).values())
                inputs = prep.ota_head_inputs(model, x, sizes, feats, model.head(feats))
            truths = [(t["boxes"], torch.from_numpy(z["gt_classes"]).cuda()) for t, z in zip(targets, meta)]
            build = lambda: [assigner.build_problem(s, b, c, cls, ltrb) for (s, cls, ltrb), (b, c) in zip(inputs, truths)]
            official = lambda: [assigner.assign_one_image(s, b, c, cls, ltrb) for (s, cls, ltrb), (b, c) in zip(inputs, truths)]

            def with_drain():
                problems = build()
                return [assigner.assign_from_plan(p, pi) for p, pi in zip(problems, drain_plans(problems))]

            prebuilt = build()
            parts = {"network": network_step, "assignment_official": official, "assignment_drain": with_drain,
                     "sinkhorn_official": lambda: [assigner.sinkhorn(p["mu"], p["nu"], p["C"]) for p in prebuilt],
                     "sinkhorn_drain": lambda: drain_plans(prebuilt)}
            ms = {}
            for name, fn in parts.items():
                samples = [synchronized(fn)[0] for _ in range(args.warmup + args.calls)][args.warmup:]
                ms[name] = 1e3 * statistics.median(samples)
            changed = sum(int((o["gt_classes"] != d["gt_classes"]).sum()) for o, d in zip(official(), with_drain()))
            net, off, drain = ms["network"], ms["assignment_official"], ms["assignment_drain"]
            rows.append(dict(step=step, offset=offset, **{f"{k}_ms": v for k, v in ms.items()},
                             assignment_share_official=off / (net + off), assignment_share_drain=drain / (net + drain),
                             step_speedup=(net + off) / (net + drain), changed_class_targets=changed))
            print(json.dumps(rows[-1]), flush=True)
    write_csv(Path(args.out) / f"ota_step_{args.images}.csv", rows)
    for key in ("assignment_share_official", "assignment_share_drain", "step_speedup"):
        values = [r[key] for r in rows]
        print(f"{key}: median {statistics.median(values):.4g}, range {min(values):.4g}..{max(values):.4g}")
    print("anchors with a changed class target:", sum(r["changed_class_targets"] for r in rows))


# ----------------------------------------------------------------------------
# GeoTransformer in the model
# ----------------------------------------------------------------------------
class TimedOT(torch.nn.Module):
    """Wraps an OT module; CUDA events around its forward, and around its backward from the gradient
    reaching its output to the gradient reaching its input scores."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.events = inner, []

    def forward(self, scores, row_masks, col_masks):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        out = self.inner(scores, row_masks, col_masks)
        end.record()
        record = {"forward": (start, end)}
        if out.requires_grad and scores.requires_grad:
            b_start, b_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            out.register_hook(lambda grad: (b_start.record(), grad)[1])
            scores.register_hook(lambda grad: (b_end.record(), grad)[1])
            record["backward"] = (b_start, b_end)
        self.events.append(record)
        return out

    def take_ms(self):
        torch.cuda.synchronize()
        total = {"forward": 0.0, "backward": 0.0}
        for record in self.events:
            for key, (start, end) in record.items():
                total[key] += start.elapsed_time(end)
        self.events = []
        return total


def patch_step(args):
    import bench_training_layers as layers
    import prepare_inputs as prep
    cfg, dataset, chosen, loader = prep.geo_loader(args.geo_repo, args.dataset_root)
    from loss import OverallLoss
    from model import create_model
    from geotransformer.utils.torch import to_cuda
    batches = [to_cuda(d) for d in loader]
    model = create_model(cfg).cuda()
    model.load_state_dict(torch.load(args.weights, map_location="cuda", weights_only=False)["model"])
    official = model.optimal_transport
    modules = {"official": TimedOT(official),
               "drain": TimedOT(layers.DrainLogOptimalTransport(_drainsinkhorn(), official.num_iterations, alpha=official.alpha))}
    loss_fn = OverallLoss(cfg).cuda()

    def run(mode, name, data):
        model.optimal_transport = modules[name]
        if mode == "infer":
            model.eval()
            with torch.no_grad():
                elapsed, value = synchronized(lambda: model(data)["estimated_transform"])
        else:
            model.train()

            def train_step():
                loss = loss_fn(model(data), data)["loss"]
                loss.backward()
                model.zero_grad(set_to_none=True)
                return loss.detach()
            elapsed, value = synchronized(train_step)
        return 1e3 * elapsed, modules[name].take_ms(), value

    rows = []
    for index, data in enumerate(batches):
        for mode in ("infer", "train"):
            samples = {name: {"step_ms": [], "ot_forward_ms": [], "ot_backward_ms": []} for name in modules}
            outputs = {}
            for block in range(args.blocks):
                for name in (list(modules) if block % 2 == 0 else list(modules)[::-1]):
                    for _ in range(args.warmup):
                        run(mode, name, data)
                    for _ in range(args.calls):
                        # The training forward samples coarse targets at random: reseed so both see the same.
                        torch.manual_seed(1000 * index + block)
                        np.random.seed(1000 * index + block)
                        wall, ot_ms, value = run(mode, name, data)
                        samples[name]["step_ms"].append(wall)
                        samples[name]["ot_forward_ms"].append(ot_ms["forward"])
                        samples[name]["ot_backward_ms"].append(ot_ms["backward"])
                        outputs[name] = value.detach().cpu().numpy()
            row = dict(pair=chosen[index], mode=mode)
            for name, values in samples.items():
                row.update({f"{name}_{k}": statistics.median(v) for k, v in values.items()})
            ot_total = lambda name: row[f"{name}_ot_forward_ms"] + row[f"{name}_ot_backward_ms"]
            row["ot_speedup"] = ot_total("official") / ot_total("drain")
            if mode == "infer":
                truth = data["transform"].cpu().numpy()
                row["rre_deg"], row["rte_m"] = prep.rotation_translation_error(outputs["drain"], truth)
                row["transform_max_abs_diff"] = float(np.abs(outputs["official"] - outputs["drain"]).max())
            else:
                row["loss_relative_diff"] = float(abs(outputs["official"] - outputs["drain"]) / abs(outputs["official"]))
            rows.append(row)
            print(json.dumps(row), flush=True)
    write_csv(Path(args.out) / "patch_in_model.csv", rows)
    for mode in ("infer", "train"):
        values = [r["ot_speedup"] for r in rows if r["mode"] == mode]
        print(f"{mode}: OT time official / drain, median over pairs {statistics.median(values):.3g} "
              f"(range {min(values):.3g}..{max(values):.3g})")


# ----------------------------------------------------------------------------
# Blocks (mhc, dmcount): each method in its own process, order rotated per block
# ----------------------------------------------------------------------------
def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def run_blocks(args, arms, cell):
    arm_env = json.loads(args.arm_env)
    rows, losses = [], {}
    for block in range(args.blocks):
        order = arms[block % len(arms):] + arms[:block % len(arms)]
        for position, arm in enumerate(order):
            env = dict(os.environ, PYTHONPATH=arm_env.get(arm, arm_env.get("default", "")))
            command = [sys.executable, str(Path(__file__).resolve()), args.step, "--arm", arm,
                       *[item for k, v in vars(args).items() if v not in (None, False) and k not in ("step", "arm", "arms")
                         for item in ([f"--{k.replace('_', '-')}"] if v is True else [f"--{k.replace('_', '-')}", str(v)])],
                       *(["--quality"] if block == 0 else [])]
            done = subprocess.run(command, env=env, capture_output=True, text=True)
            result = next((json.loads(line[7:]) for line in reversed(done.stdout.splitlines()) if line.startswith("RESULT ")), None)
            if result is None:
                lines = (done.stderr or done.stdout).strip().splitlines()
                result = [dict(error=lines[-1] if lines else f"exit code {done.returncode}")]
            for row in result:
                if "losses" in row:
                    losses.setdefault(arm, row.pop("losses"))
                rows.append(dict(experiment=args.step, cell=cell, block=block, position=position, method=arm,
                                 passed=True if "error" not in row else "", **row))
                print(json.dumps(rows[-1]), flush=True)
    if losses.get("pytorch"):  # every method must follow the official loop's losses step by step
        for arm, values in losses.items():
            print(f"{arm}: max |loss - pytorch loss| = {max(abs(a - b) for a, b in zip(values, losses['pytorch'])):.3g}")
    write_csv(Path(args.out) / f"{cell}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("mhc", "dmcount", "dmcount-iterations", "ota", "patch"))
    parser.add_argument("--arm", help=argparse.SUPPRESS)
    parser.add_argument("--arms", help="mhc: pytorch,pytorch_compiled,drain,triton_sinkhorn,tilelang; dmcount: official,drain")
    parser.add_argument("--arm-env", default="{}", help='JSON map method -> PYTHONPATH of its process ("default" for the rest)')
    parser.add_argument("--quality", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("eager", "graph"), default="eager", help="mhc")
    parser.add_argument("--data", help="mhc: folder with train.bin (random tokens if omitted)")
    parser.add_argument("--opponents", default="opponents", help="mhc: folder with triton-sinkhorn/ and mhc-proj/")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--steps", default=None, help="mhc: timed optimizer steps (20); ota: captured steps, e.g. 0-19")
    parser.add_argument("--dmcount", help="dmcount: DM-Count checkout with pretrained_models/model_qnrf.pth")
    parser.add_argument("--crops", help="dmcount: crops.npz of prepare_inputs.py dmcount")
    parser.add_argument("--problems", help="ota: captured problems")
    parser.add_argument("--parquet", nargs="+", help="ota: COCO val parquet shards (or --ann-json and --image-dir)")
    parser.add_argument("--ann-json")
    parser.add_argument("--image-dir")
    parser.add_argument("--weights", help="ota: FCOS weights; patch: GeoTransformer weights")
    parser.add_argument("--offsets", default="0", help="ota: first image of each call, e.g. 0,2,4,...,14")
    parser.add_argument("--images", type=int, default=16, help="ota: images per call")
    parser.add_argument("--geo-repo", help="patch: GeoTransformer checkout")
    parser.add_argument("--dataset-root", help="patch: prepare_inputs.py patch-pairs output")
    parser.add_argument("--blocks", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--calls", type=int, default=None, help="dmcount: repeats over the batches; ota, patch: timed calls")
    parser.add_argument("--out", default="results/steps")
    args = parser.parse_args()
    # Defaults of the paper runs, per step.
    defaults = {"mhc": dict(blocks=5, warmup=3, steps="20"), "dmcount": dict(blocks=5, warmup=2, calls=5),
                "ota": dict(warmup=3, calls=10, steps="0"), "patch": dict(blocks=3, warmup=2, calls=5),
                "dmcount-iterations": {}}[args.step]
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sys.path.insert(0, str(HERE))
    if args.arm:  # one method in its own process
        if args.step == "mhc":
            args.steps = int(args.steps)
        print("RESULT " + json.dumps((mhc_arm if args.step == "mhc" else dmcount_arm)(args)), flush=True)
    elif args.step == "mhc":
        arms = (args.arms or "pytorch,pytorch_compiled,drain,triton_sinkhorn,tilelang").split(",")
        run_blocks(args, arms, f"mhc_{args.mode}")
    elif args.step == "dmcount":
        run_blocks(args, (args.arms or "official,drain").split(","), "dmcount")
    elif args.step == "dmcount-iterations":
        dmcount_iterations(args)
    elif args.step == "ota":
        ota_step(args)
    else:
        patch_step(args)


if __name__ == "__main__":
    main()
