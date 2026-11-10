"""A3: build matched homogeneous, heterogeneous, and random batches.

All arms use the same original instances, weights, geometry, epsilon, and
backend list. An observed per-instance depth CSV fixes grouping before timing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .precision_reference import read_observations


def grouped_indices(indices: list[int], depths: dict[int, float], size: int, seed: int) -> dict[str, list[list[int]]]:
    if size < 2 or len(indices) % size:
        raise ValueError("pool size must be divisible by group size >= 2")
    ordered = sorted(indices, key=lambda i: (depths[i], i))
    groups = len(ordered) // size
    homogeneous = [ordered[start : start + size] for start in range(0, len(ordered), size)]
    heterogeneous = [[] for _ in range(groups)]
    for position, index in enumerate(ordered):
        band = position // groups
        slot = position % groups
        heterogeneous[slot if band % 2 == 0 else groups - 1 - slot].append(index)
    random_order = np.random.default_rng(seed).permutation(indices).tolist()
    random_groups = [random_order[start : start + size] for start in range(0, len(random_order), size)]
    return {"homogeneous": homogeneous, "heterogeneous": heterogeneous, "random": random_groups}


def run(*, artifact: Path, observed_csv: Path, base_manifest: Path | dict, task_id: str, output_dir: Path, manifest_out: Path, group_size: int, pool_size: int, seed: int) -> dict:
    with np.load(artifact, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files if key != "provenance_json"}
        provenance = json.loads(str(loaded["provenance_json"].item()))
    observations = read_observations(observed_csv)
    total = len(arrays["a"]) if "a" in arrays else len(arrays["source_points"])
    eligible = sorted(set(range(total)) & observations.keys())
    if len(eligible) < group_size:
        raise ValueError("observations do not cover one full group")
    pool_size = min(pool_size, len(eligible))
    pool_size -= pool_size % group_size
    if pool_size < group_size:
        raise ValueError("pool_size must contain at least one full group")
    depths = {i: float(observations[i]["iterations"]) for i in eligible}
    # Quantile-spaced selection retains both easy and difficult cases.
    ordered = sorted(eligible, key=lambda i: (depths[i], i))
    positions = np.linspace(0, len(ordered) - 1, pool_size, dtype=int)
    pool = [ordered[int(i)] for i in positions]
    groups = grouped_indices(pool, depths, group_size, seed)
    original = (json.loads(base_manifest.read_text(encoding="utf-8-sig"))
                if isinstance(base_manifest, Path) else base_manifest)
    task = next(item for item in original["tasks"] if item["id"] == task_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    new_tasks = []
    assignment = []
    for strategy, batches in groups.items():
        for batch_id, indices in enumerate(batches):
            output = output_dir / f"{task_id}__{strategy}__{batch_id:02d}.npz"
            payload = {
                key: value[indices] if key in ("a", "b", "source_points", "target_points", "origin") else value
                for key, value in arrays.items()
            }
            payload["original_index"] = np.asarray(indices, dtype=np.int64)
            payload["provenance_json"] = np.asarray(json.dumps({
                **provenance, "a3_parent_artifact": str(artifact.resolve()),
                "a3_observations": str(observed_csv.resolve()), "a3_strategy": strategy,
                "a3_seed": seed, "a3_original_indices": indices,
            }, sort_keys=True))
            np.savez_compressed(output, **payload)
            new_tasks.append({
                "id": f"{task_id}__{strategy}__{batch_id:02d}", "module": task["module"],
                "config": {**task["config"], "artifact": str(output.resolve())},
            })
            assignment.append({"strategy": strategy, "batch": batch_id, "indices": indices,
                               "depths": [depths[i] for i in indices]})
    manifest = {**original, "gpu_counts": [1], "tasks": new_tasks}
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    assignment_out = manifest_out.with_suffix(".assignment.json")
    assignment_out.write_text(json.dumps({"source": str(artifact.resolve()), "observations": str(observed_csv.resolve()),
                                         "epsilon": task["config"]["epsilon"], "pool": pool,
                                         "group_size": group_size, "assignments": assignment}, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--observations", "--observed-csv", dest="observed_csv", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, default=Path("benchmarks/data/templates/manifest.real.template.json"))
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--pool-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260922)
    args = parser.parse_args()
    run(artifact=args.artifact, observed_csv=args.observed_csv, base_manifest=args.base_manifest,
        task_id=args.task_id, output_dir=args.output_dir, manifest_out=args.manifest_out,
        group_size=args.group_size, pool_size=args.pool_size, seed=args.seed)


if __name__ == "__main__":
    main()
