"""DM-Count crowd counting: its OT loss with the official solver and with DrainSinkhorn.

DM-Count (Wang et al., NeurIPS 2020; github.com/cvlab-stonybrook/DM-Count, commit cc5f2132) trains a density
map with an OT loss: per image, 100 Sinkhorn iterations (reg 10) between the normalized 64x64 predicted density
of a 512x512 crop and the annotated head points, with squared pixel distances; the density gradient is formed
from the grid potential beta. The official OT_Loss loops over the images of a batch and runs a scaling-domain
FP32 solver (losses/bregman_pytorch.py) that checks an L2 error every 10 iterations. DrainSinkhorn replaces
only the solver: one call per batch on the point sets padded to one size (padding takes no part), the grid side updated first as in the official
code, 100 iterations; the loss, the density gradient, and the logged values are formed exactly as in OT_Loss.

  prepare  download the 20 annotated preview images of UniDataPro/crowd-counting (CC BY-NC-ND 4.0) from a
           Hugging Face mirror, resize them by DM-Count's preprocessing rule, and cut 4 seeded random 512 crops
           per image with DM-Count's training transform (80 crops, the paper's input); writes crops.npz (not
           redistributed).
  arm      one process per solver: times the OT loss on model outputs (``ot``) and whole training steps
           (``step``), with the official model and the QNRF weights shipped in the DM-Count repository.
  cell     rotates the solver order over blocks; block 0 also records the comparison of the two solvers.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

MIRROR = "https://huggingface.co/datasets/UniDataPro/crowd-counting"
ARMS = ("official", "drain")


def prepare_main(args):
    import io
    import random
    import numpy as np
    import requests
    from PIL import Image
    sys.path.insert(0, args.dmcount)
    from preprocess.preprocess_dataset_qnrf import cal_new_size

    tree = requests.get(MIRROR.replace("/datasets/", "/api/datasets/") + "/tree/main?recursive=true", timeout=60).json()
    images = sorted(x["path"] for x in tree if x["path"].startswith("images/") and x["path"].endswith(".jpg"))
    rng = random.Random(args.seed)
    crops, points, discrete, sources = [], [], [], []
    for path in images:
        label = path.replace("images/", "labels/").replace(".jpg", ".json")
        raw = requests.get(f"{MIRROR}/resolve/main/{path}", timeout=120).content
        ann = requests.get(f"{MIRROR}/resolve/main/{label}", timeout=120).json()
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        pts = np.array([[a["keypoint"]["x"], a["keypoint"]["y"]] for a in ann["annotations"] if "keypoint" in a],
                       dtype=np.float32).reshape(-1, 2)
        w, h = im.size
        pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] <= w) & (pts[:, 1] >= 0) & (pts[:, 1] <= h)]
        nh, nw, ratio = cal_new_size(h, w, 512, 2048)  # DM-Count preprocess (min 512, max 2048)
        if ratio != 1.0:
            im = im.resize((nw, nh), Image.BICUBIC)
            pts = pts * ratio
        for _ in range(args.crops_per_image):
            # datasets/crowd.py Base.train_transform: random 512 crop, keep points inside, hflip with p=0.5
            i, j = rng.randint(0, nh - 512), rng.randint(0, nw - 512)
            crop = np.asarray(im.crop((j, i, j + 512, i + 512)))
            kp = pts - [j, i]
            kp = kp[(kp[:, 0] >= 0) & (kp[:, 0] <= 512) & (kp[:, 1] >= 0) & (kp[:, 1] <= 512)]
            grid = np.zeros((512, 512), np.float32)
            for x, y in np.minimum(kp.round().astype(int), 511):
                grid[y, x] += 1
            grid = grid.reshape(64, 8, 64, 8).sum(axis=(1, 3))
            if rng.random() > 0.5:
                crop, grid = crop[:, ::-1], grid[:, ::-1]
                kp = kp.copy()
                kp[:, 0] = 512 - kp[:, 0]
            crops.append(np.ascontiguousarray(crop))
            points.append(kp.astype(np.float32))
            discrete.append(np.ascontiguousarray(grid)[None])
            sources.append(path)
    out = {"images": np.stack(crops), "discrete": np.stack(discrete), "sources": np.array(sources)}
    for k, p in enumerate(points):
        out[f"points_{k:03d}"] = p
    np.savez_compressed(args.output, **out)
    counts = [len(p) for p in points]
    print(len(crops), "crops from", len(images), "images; points per crop min/median/max",
          min(counts), statistics.median(counts), max(counts))


def _load(args, torch):
    import numpy as np
    sys.path.insert(0, args.dmcount)
    from models import VGG, make_layers, cfg
    from losses.ot_loss import OT_Loss

    data = np.load(args.crops)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    images = (torch.from_numpy(data["images"]).permute(0, 3, 1, 2).float() / 255 - mean) / std
    points = [torch.from_numpy(data[f"points_{k:03d}"]) for k in range(len(images))]
    discrete = torch.from_numpy(data["discrete"])
    batches = []
    for start in range(0, len(images) - args.batch_size + 1, args.batch_size):
        sl = slice(start, start + args.batch_size)
        batches.append((images[sl].cuda(), [p.cuda() for p in points[sl]], discrete[sl].cuda()))
    model = VGG(make_layers(cfg["E"])).cuda()
    model.load_state_dict(torch.load(Path(args.dmcount) / "pretrained_models" / "model_qnrf.pth", map_location="cuda"))
    ot = OT_Loss(512, 8, 0, "cuda", args.iterations, args.reg)
    return model, ot, batches


def drain_ot_loss(ot, normed_density, unnormed_density, points, drainsinkhorn):
    """Same outputs as DM-Count's OT_Loss.forward, with one DrainSinkhorn call per batch."""
    import torch
    size, eps = ot.output_size, 1e-16
    cood = ot.cood[0]
    grid = torch.stack((cood.repeat(size), cood.repeat_interleave(size)), dim=1)  # cell i*S+j at (x_j, y_i)
    # OT_Loss skips images without points; an image whose predicted density is all zero contributes zero loss,
    # zero gradient, and zero logged values there (its plan is zero), so it is skipped here as well.
    mass = normed_density.detach().sum((1, 2, 3)).tolist()
    index = [k for k, p in enumerate(points) if len(p) > 0 and mass[k] > 0]
    if not index:
        zero = (unnormed_density * 0).sum().reshape(1)
        return zero, 0.0, zero.detach(), None
    source = normed_density[index, 0].reshape(len(index), -1).detach()
    # The model normalizes by sum+1e-6, so the density sums to slightly less than one; rescaling it to one, as a
    # balanced solve requires, shifts beta by a constant, to which the density gradient is invariant.
    source = source / source.sum(1, keepdim=True)
    geoms = [drainsinkhorn.SquaredEuclideanGeometry(grid, points[k] / ot.c_size * 2 - 1 if ot.norm_cood else points[k])
             for k in index]
    targets = [torch.full((len(points[k]),), 1.0 / len(points[k]), device=grid.device) for k in index]
    result = drainsinkhorn.solve(geoms, list(source), targets, reg=ot.reg, iterations=ot.num_of_iter_in_ot,
                                 specialization="padded", grad="detach")
    raw = torch.stack(list(result.f))
    # OT_Loss starts the point-side scaling at 1/m instead of 1, which adds reg*log(m) to beta; the density
    # gradient is invariant to this constant, and adding it keeps the logged objective identical too.
    counts = torch.tensor([float(len(points[k])) for k in index], device=grid.device)
    beta = raw + ot.reg * counts.log()[:, None]
    # Cells with zero predicted density have beta=-inf; OT_Loss gives them reg*log(1e-16). Either value leaves
    # the loss and, through the ReLU at zero, the gradient unchanged; the official value keeps the terms finite.
    beta = torch.where(source > 0, beta, torch.full_like(beta, ot.reg * torch.log(torch.tensor(eps)).item()))
    dens = unnormed_density[index, 0].reshape(len(index), -1)
    count = dens.detach().sum(1, keepdim=True)
    im_grad = count / (count * count + 1e-8) * beta - (dens.detach() * beta).sum(1, keepdim=True) / (count * count + 1e-8)
    loss = (dens * im_grad.detach()).sum().reshape(1)
    ot_obj = (normed_density[index, 0].reshape(len(index), -1) * beta).sum().reshape(1)
    wd = float(torch.stack(list(result.compute_transport_cost())).sum())
    return loss, wd, ot_obj, raw


def _official_betas(ot, normed, points, torch):
    """Grid potential of the official solver, per image (untimed)."""
    from losses.bregman_pytorch import sinkhorn
    out = []
    for k, p in enumerate(points):
        x, y = p[:, 0:1], p[:, 1:2]
        xd = -2 * x @ ot.cood + x * x + ot.cood * ot.cood
        yd = -2 * y @ ot.cood + y * y + ot.cood * ot.cood
        dis = (yd.unsqueeze(2) + xd.unsqueeze(1)).view(len(p), -1)
        _, log = sinkhorn(torch.ones(len(p), device="cuda") / len(p), normed[k, 0].view(-1).detach(), dis, ot.reg,
                          maxIter=ot.num_of_iter_in_ot, log=True)
        out.append((log["beta"], dis))
    return out


def arm_main(args):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, ot, batches = _load(args, torch)
    if args.arm == "drain":
        sys.path.insert(0, str(Path(args.solver) / "src"))
        import drainsinkhorn
        loss_fn = lambda n, u, p: drain_ot_loss(ot, n, u, p, drainsinkhorn)[:3]
    else:
        loss_fn = ot.forward
    record = {"arm": args.arm, "versions": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
                                           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")},
              "batches": len(batches), "points_per_batch": [sum(len(p) for p in b[1]) for b in batches]}

    # OT loss alone on fixed model outputs: forward and backward of the loss into the density.
    with torch.no_grad():
        outs = [model(b[0]) for b in batches]
    ot_times, first = [], None
    for rep in range(args.warmup + args.repeat):
        for (mu, normed), (_, pts, _) in zip(outs, batches):
            dens = mu.detach().requires_grad_()
            normed_in = dens / (dens.sum((1, 2, 3), keepdim=True) + 1e-6)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            loss, wd, obj = loss_fn(normed_in, dens, pts)
            loss.backward()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            first = elapsed if first is None else first
            if rep >= args.warmup:
                ot_times.append(elapsed)
    record["ot_call_seconds"] = ot_times
    record["ot_first_call_seconds"] = first

    # Whole training step, as train_helper.py: OT, count and TV losses, backward, Adam.
    opt = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-4)
    mae, tv = torch.nn.L1Loss().cuda(), torch.nn.L1Loss(reduction="none").cuda()
    step_times, ot_share, losses = [], [], []
    for rep in range(args.warmup + args.repeat):
        for images, pts, disc in batches:
            gd = torch.tensor([float(len(p)) for p in pts], device="cuda")
            torch.cuda.synchronize()
            begin = time.perf_counter()
            mu, normed = model(images)
            torch.cuda.synchronize()
            ot_begin = time.perf_counter()
            ot_loss, wd, obj = loss_fn(normed, mu, pts)
            torch.cuda.synchronize()
            ot_elapsed = time.perf_counter() - ot_begin
            count_loss = mae(mu.sum((1, 2, 3)), gd)
            tv_loss = (tv(normed, disc / (gd.view(-1, 1, 1, 1) + 1e-6)).sum((1, 2, 3)) * gd).mean(0) * 0.01
            loss = ot_loss * 0.1 + count_loss + tv_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            float(loss)  # train_helper logs loss.item() every step
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            if rep >= args.warmup:
                step_times.append(elapsed)
                ot_share.append(ot_elapsed / elapsed)
                losses.append(float(ot_loss))
    record["step_seconds"] = step_times
    record["ot_share_of_step"] = ot_share
    record["median_ot_call_ms"] = statistics.median(ot_times) * 1e3
    record["median_step_ms"] = statistics.median(step_times) * 1e3
    record["median_ot_share"] = statistics.median(ot_share)

    if args.quality and args.arm == "drain":
        record["comparison"] = compare(args, model, ot, batches, torch, drainsinkhorn)
    Path(args.output).write_text(json.dumps(record, indent=1), encoding="utf-8")


def compare(args, model, ot, batches, torch, drainsinkhorn):
    """Official vs DrainSinkhorn on the same outputs, and DrainSinkhorn vs an FP64 log-domain run of its map."""
    rows = []
    with torch.no_grad():
        for images, pts, _ in batches:
            mu, normed = model(images)
            # the images both solvers actually solve (points and nonzero density), in the same order
            mass = normed.sum((1, 2, 3)).tolist()
            index = [k for k, p in enumerate(pts) if len(p) > 0 and mass[k] > 0]
            mu, normed, pts = mu[index], normed[index], [pts[k] for k in index]
            official = _official_betas(ot, normed, pts, torch)
            _, _, _, beta = drain_ot_loss(ot, normed, mu, pts, drainsinkhorn)
            for k, (b_off, dis) in enumerate(official):
                src = normed[k, 0].view(-1).double()
                kcol_zero = (torch.exp(-dis / ot.reg) == 0).all(0)  # FP32 kernel column underflows to zero
                # FP64 log-domain reference of the same 100-step map, grid side first, from zero potentials
                c = dis.double()
                la, lb = src.log(), torch.full((len(pts[k]),), -torch.log(torch.tensor(float(len(pts[k])))),
                                               device="cuda", dtype=torch.float64)
                f = torch.zeros_like(la)
                g = torch.zeros_like(lb)
                for _ in range(ot.num_of_iter_in_ot):
                    f = ot.reg * (la - torch.logsumexp((g[:, None] - c) / ot.reg, 0))
                    g = ot.reg * (lb - torch.logsumexp((f[None, :] - c) / ot.reg, 1))
                pos = src > 0
                ref = f[pos]
                mine = beta[k][pos].double()
                near = pos & ~kcol_zero
                b_off = b_off.double() - ot.reg * torch.log(torch.tensor(float(len(pts[k])))).item()  # to the same gauge
                rows.append({
                    "points": len(pts[k]),
                    "mass_in_underflow_cells": float(src[kcol_zero].sum()),
                    "cells_underflow_share": float(kcol_zero.float().mean()),
                    "drain_vs_fp64_beta_max_abs": float((mine - ref).abs().max()),
                    "drain_vs_fp64_beta_rel": float(((mine - ref).abs() / ref.abs().clamp_min(1)).max()),
                    "official_vs_fp64_beta_max_abs_near_cells": float((b_off[near] - f[near]).abs().max()),
                    "official_vs_fp64_beta_max_abs_underflow_cells":
                        float((b_off[pos & kcol_zero] - f[pos & kcol_zero]).abs().max())
                        if (pos & kcol_zero).any() else 0.0,
                })
    return rows


def cell_main(args):
    arms = args.arms.split(",")
    work = Path(args.output).with_suffix("")
    work.mkdir(parents=True, exist_ok=True)
    common = ["--solver", args.solver, "--dmcount", args.dmcount, "--crops", args.crops,
              "--batch-size", str(args.batch_size), "--warmup", str(args.warmup), "--repeat", str(args.repeat),
              "--iterations", str(args.iterations), "--reg", str(args.reg)]
    env_for = json.loads(args.arm_env)
    blocks = []
    for block in range(args.blocks):
        order = arms[block % len(arms):] + arms[:block % len(arms)]
        row = {"index": block, "order": order, "arms": {}}
        for arm in order:
            out = work / f"block{block:02d}_{arm}.json"
            env = os.environ.copy()
            env["PYTHONPATH"] = env_for.get(arm, env_for.get("default", ""))
            command = [sys.executable, "-m", "benchmarks.dmcount.step", "arm", "--arm", arm,
                       "--output", str(out)] + common + (["--quality"] if block == 0 else [])
            completed = subprocess.run(command, env=env, capture_output=True, text=True)
            if completed.returncode != 0:
                row["arms"][arm] = {"error": completed.stderr[-4000:]}
                continue
            row["arms"][arm] = json.loads(out.read_text(encoding="utf-8"))
        blocks.append(row)
    summary = {}
    for arm in arms:
        ok = [b for b in blocks if "median_ot_call_ms" in b["arms"].get(arm, {})
              and "median_ot_call_ms" in b["arms"].get("drain", {})]
        summary[arm] = {
            "median_ot_call_ms_per_block": [b["arms"][arm]["median_ot_call_ms"] for b in ok],
            "median_step_ms_per_block": [b["arms"][arm]["median_step_ms"] for b in ok],
            "median_ot_share_per_block": [b["arms"][arm]["median_ot_share"] for b in ok],
            "ot_call_over_drain_per_block": [b["arms"][arm]["median_ot_call_ms"] / b["arms"]["drain"]["median_ot_call_ms"]
                                             for b in ok],
            "step_over_drain_per_block": [b["arms"][arm]["median_step_ms"] / b["arms"]["drain"]["median_step_ms"]
                                          for b in ok],
        }
    result = {"schema": "inloop_dmcount_v1", "arms": arms, "solver": args.solver,
              "solver_source_ref": args.solver_source_ref, "dmcount": args.dmcount, "crops": args.crops,
              "iterations": args.iterations, "reg": args.reg, "summary": summary, "blocks": blocks,
              "command": sys.argv}
    Path(args.output).write_text(json.dumps(result, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prepare", "cell", "arm"))
    parser.add_argument("--arm")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--arm-env", default="{}", help="JSON map arm -> PYTHONPATH ('default' for the rest)")
    parser.add_argument("--solver", default="")
    parser.add_argument("--solver-source-ref", default="")
    parser.add_argument("--dmcount", required=True, help="checkout of github.com/cvlab-stonybrook/DM-Count")
    parser.add_argument("--crops", help="crops.npz written by prepare")
    parser.add_argument("--seed", type=int, default=20260925)
    parser.add_argument("--crops-per-image", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--reg", type=float, default=10.0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    {"prepare": prepare_main, "cell": cell_main, "arm": arm_main}[args.action](args)


if __name__ == "__main__":
    main()
