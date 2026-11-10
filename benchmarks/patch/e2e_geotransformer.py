"""End-to-end GeoTransformer on real 3DMatch pairs, official fine-matching Sinkhorn vs DrainSinkhorn.

Model: the released 3DMatch GeoTransformer (qinzheng93/GeoTransformer e7a135a, weights release 1.0.0).
For each selected test pair we run two modes with each OT implementation:
  infer: the official test forward (model.eval(), no gradients), through registration;
  train: a training step, model.train() forward + the official OverallLoss + backward.
The OT module is wrapped so its time is measured with CUDA events: its forward, and in train mode its
backward (from the gradient reaching its output to the gradient reaching its input scores).
Both implementations see the same inputs; DrainSinkhorn receives each problem compacted to its valid
rows and columns plus the dustbin (drain_ot.py). Outer blocks rotate the order of the implementations.
Neighbor limits are calibrated on the selected test fragments (the official script uses the train split).

Usage: python e2e_geotransformer.py --repo GEO --dataset-root ROOT --weights W --pairs pairs.json
       --solver SOLVER_ROOT --out result.json [--blocks 3 --warmup 2 --repeat 5]
"""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

EXPERIMENT = "experiments/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn"


class TimedOT(torch.nn.Module):
    """Wraps an OT module; records CUDA events around its forward and backward."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.events = []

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


def rre_rte(est, gt):
    rre = float(np.degrees(np.arccos(np.clip((np.trace(est[:3, :3].T @ gt[:3, :3]) - 1) / 2, -1, 1))))
    return rre, float(np.linalg.norm(est[:3, 3] - gt[:3, 3]))


def main():
    parser = argparse.ArgumentParser()
    for name in ("--repo", "--dataset-root", "--weights", "--pairs", "--solver", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:0] = [os.path.join(args.solver, "src"), here, args.repo, os.path.join(args.repo, EXPERIMENT)]
    import drainsinkhorn
    from config import make_cfg
    from model import create_model
    from loss import OverallLoss
    from drain_ot import DrainLogOptimalTransport
    from geotransformer.datasets.registration.threedmatch.dataset import ThreeDMatchPairDataset
    from geotransformer.utils.data import (build_dataloader_stack_mode, calibrate_neighbors_stack_mode,
                                           registration_collate_fn_stack_mode)
    from geotransformer.utils.torch import to_cuda

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = make_cfg()
    chosen = json.load(open(args.pairs))["pair_indices"]
    dataset = ThreeDMatchPairDataset(args.dataset_root, "3DMatch", point_limit=cfg.test.point_limit,
                                     use_augmentation=False)
    full = dataset.metadata_list
    dataset.metadata_list = [full[i] for i in chosen]
    stages, voxel, radius = cfg.backbone.num_stages, cfg.backbone.init_voxel_size, cfg.backbone.init_radius
    limits = calibrate_neighbors_stack_mode(dataset, registration_collate_fn_stack_mode, stages, voxel, radius)
    loader = build_dataloader_stack_mode(dataset, registration_collate_fn_stack_mode, stages, voxel, radius,
                                         limits, batch_size=1, num_workers=1, shuffle=False)
    batches = [to_cuda(d) for d in loader]

    model = create_model(cfg).cuda()
    model.load_state_dict(torch.load(args.weights, map_location="cuda", weights_only=False)["model"])
    official = model.optimal_transport
    impls = {"official": TimedOT(official),
             "drain": TimedOT(DrainLogOptimalTransport(drainsinkhorn, official.num_iterations, alpha=official.alpha))}
    loss_fn = OverallLoss(cfg).cuda()

    def run(mode, name, data):
        model.optimal_transport = impls[name]
        torch.cuda.synchronize()
        t = time.perf_counter()
        if mode == "infer":
            model.eval()
            with torch.no_grad():
                out = model(data)
            value = out["estimated_transform"]
        else:
            model.train()
            out = model(data)
            loss = loss_fn(out, data)["loss"]
            loss.backward()
            model.zero_grad(set_to_none=True)
            value = loss.detach()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t) * 1e3
        ot = impls[name].take_ms()
        return wall, ot, value

    torch.manual_seed(0)
    results = []
    for index, data in enumerate(batches):
        meta = dataset.metadata_list[index]
        row = {"pair_index": chosen[index], "scene": meta["scene_name"]}
        for mode in ("infer", "train"):
            samples = {name: {"wall": [], "ot_forward": [], "ot_backward": []} for name in impls}
            outputs = {}
            for block in range(args.blocks):
                order = list(impls) if block % 2 == 0 else list(impls)[::-1]
                for name in order:
                    for _ in range(args.warmup):
                        run(mode, name, data)
                    for _ in range(args.repeat):
                        # Training-mode forward samples coarse targets at random: reseed so both see the same.
                        torch.manual_seed(1000 * index + block)
                        np.random.seed(1000 * index + block)
                        wall, ot, value = run(mode, name, data)
                        samples[name]["wall"].append(wall)
                        samples[name]["ot_forward"].append(ot["forward"])
                        samples[name]["ot_backward"].append(ot["backward"])
                        outputs[name] = value.detach().cpu().numpy()
            cell = {name: {k: statistics.median(v) for k, v in s.items()} for name, s in samples.items()}
            if mode == "infer":
                gt = data["transform"].cpu().numpy()
                for name in impls:
                    cell[name]["rre_deg"], cell[name]["rte_m"] = rre_rte(outputs[name], gt)
                cell["transform_max_abs_diff"] = float(np.abs(outputs["official"] - outputs["drain"]).max())
            else:
                cell["loss_official"], cell["loss_drain"] = float(outputs["official"]), float(outputs["drain"])
            row[mode] = cell
        results.append(row)
        print(json.dumps(row), flush=True)

    summary = {"schema": "geotransformer_e2e_v1", "pairs": results, "neighbor_limits": [int(x) for x in limits],
               "solver": open(os.path.join(args.solver, "SOURCE_COMMIT")).read().strip()
               if os.path.exists(os.path.join(args.solver, "SOURCE_COMMIT")) else args.solver,
               "blocks": args.blocks, "warmup": args.warmup, "repeat": args.repeat,
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "command": sys.argv}
    json.dump(summary, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
