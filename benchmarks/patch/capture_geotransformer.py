"""Capture the inputs of GeoTransformer's fine-level Sinkhorn on real 3DMatch test pairs.

GeoTransformer (Qin et al., CVPR 2022; qinzheng93/GeoTransformer at e7a135a) matches, for each of the 256
coarse (superpoint) correspondences of a scan pair, the 64 points of the two patches. The scores
(256, 64, 64) and the patch masks enter LearnableLogOptimalTransport (100 iterations, learned dustbin
alpha). We run the released 3DMatch model (weights geotransformer-3dmatch.pth.tar, release 1.0.0) on the
selected test pairs and record exactly those inputs, plus the registration error of the model's
estimate against the ground truth, as a check that the pipeline works on our data.

Deviation from the official test script: its KPConv neighbor limits are calibrated on the 3DMatch train
split, which we did not download; we calibrate them the same way on the selected test fragments.

Usage: python capture_geotransformer.py --repo GEO --dataset-root ROOT --weights W --pairs pairs.json --out DIR
ROOT holds data/test/<scene>/cloud_bin_<i>.pth and metadata/ (GeoTransformer's data/3DMatch/metadata).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

EXPERIMENT = "experiments/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn"


def main():
    parser = argparse.ArgumentParser()
    for name in ("--repo", "--dataset-root", "--weights", "--pairs", "--out"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    sys.path[:0] = [args.repo, os.path.join(args.repo, EXPERIMENT)]
    from config import make_cfg
    from model import create_model
    from geotransformer.datasets.registration.threedmatch.dataset import ThreeDMatchPairDataset
    from geotransformer.utils.data import (build_dataloader_stack_mode, calibrate_neighbors_stack_mode,
                                           registration_collate_fn_stack_mode)
    from geotransformer.utils.torch import to_cuda

    cfg = make_cfg()
    chosen = json.load(open(args.pairs))["pair_indices"]
    dataset = ThreeDMatchPairDataset(args.dataset_root, "3DMatch", point_limit=cfg.test.point_limit,
                                     use_augmentation=False)
    full = dataset.metadata_list
    dataset.metadata_list = [full[i] for i in chosen]
    stages, voxel, radius = cfg.backbone.num_stages, cfg.backbone.init_voxel_size, cfg.backbone.init_radius
    neighbor_limits = calibrate_neighbors_stack_mode(dataset, registration_collate_fn_stack_mode, stages, voxel, radius)
    loader = build_dataloader_stack_mode(dataset, registration_collate_fn_stack_mode, stages, voxel, radius,
                                         neighbor_limits, batch_size=1, num_workers=1, shuffle=False)

    model = create_model(cfg).cuda().eval()
    state = torch.load(args.weights, map_location="cuda", weights_only=False)
    model.load_state_dict(state["model"])
    captured = {}

    def hook(module, inputs, output):
        scores, row_masks, col_masks = inputs
        captured.update(scores=scores.detach().float().cpu().numpy(),
                        row_masks=row_masks.detach().cpu().numpy(), col_masks=col_masks.detach().cpu().numpy(),
                        alpha=float(module.alpha.detach()), iterations=module.num_iterations)

    model.optimal_transport.register_forward_hook(hook)
    os.makedirs(args.out, exist_ok=True)
    records = []
    for position, data_dict in enumerate(loader):
        meta = dataset.metadata_list[position]
        data_dict = to_cuda(data_dict)
        with torch.no_grad():
            output = model(data_dict)
        torch.cuda.synchronize()
        est = output["estimated_transform"].detach().cpu().numpy()
        gt = data_dict["transform"].detach().cpu().numpy()
        rre = float(np.degrees(np.arccos(np.clip((np.trace(est[:3, :3].T @ gt[:3, :3]) - 1) / 2, -1, 1))))
        rte = float(np.linalg.norm(est[:3, 3] - gt[:3, 3]))
        name = f"pair{chosen[position]:04d}"
        np.savez_compressed(os.path.join(args.out, name + ".npz"), scores=captured["scores"],
                            row_masks=captured["row_masks"], col_masks=captured["col_masks"],
                            alpha=np.float32(captured["alpha"]))
        rows, cols = captured["row_masks"].sum(1), captured["col_masks"].sum(1)
        records.append({"file": name + ".npz", "pair_index": chosen[position], "scene": meta["scene_name"],
                        "frag_id0": int(meta["frag_id0"]), "frag_id1": int(meta["frag_id1"]),
                        "overlap": float(meta["overlap"]), "problems": int(captured["scores"].shape[0]),
                        "valid_rows_min_median_max": [int(rows.min()), float(np.median(rows)), int(rows.max())],
                        "valid_cols_min_median_max": [int(cols.min()), float(np.median(cols)), int(cols.max())],
                        "alpha": captured["alpha"], "iterations": captured["iterations"],
                        "rre_deg": rre, "rte_m": rte, "registered": bool(rre < 15 and rte < 0.3)})
        print(records[-1], flush=True)
    summary = {"neighbor_limits": [int(x) for x in neighbor_limits], "pairs": records,
               "registered": sum(r["registered"] for r in records), "weights": args.weights,
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "note": "3DMatch registration recall criterion: RRE < 15 deg and RTE < 0.3 m"}
    json.dump(summary, open(os.path.join(args.out, "capture.json"), "w"), indent=1)
    print("registered", summary["registered"], "of", len(records))


if __name__ == "__main__":
    main()
