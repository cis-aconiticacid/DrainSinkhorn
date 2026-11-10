"""Generate A9 cap manifests and A11 bounded synthetic-scope artifacts/manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


BASE = Path("benchmarks/data/templates/manifest.real.template.json")
CAP_TASKS = ("domdec_tile04", "mot17_bucket016", "mot17_bucket032")
CAPS = (500, 1000, 2000, 4000)
SCOPE_GRID = tuple((batch, n, n, 4) for batch in (1, 16, 128) for n in (16, 64, 128))
SCOPE_CROSSOVER = tuple((batch, n, n, 4) for batch in (1, 16, 128) for n in (96, 192, 256))
SCOPE_EDGES = ((64, 32, 32, 16), (64, 32, 64, 4), (64, 64, 32, 4))


def cap_manifest(base: dict) -> dict:
    tasks = []
    for task_id in CAP_TASKS:
        source = next(task for task in base["tasks"] if task["id"] == task_id)
        for cap in CAPS:
            tasks.append({**source, "id": f"{task_id}__cap{cap:04d}",
                          "config": {**source["config"], "max_iterations": cap,
                                     "strict_quality_tolerance": source["config"]["quality_tolerance"],
                                     "quality_tolerance": 2.0}})
    backends = [backend for backend in base["backends"] if backend["id"] in {"drainsinkhorn_after", "pot_native"}]
    backends = [{**backend, "config": {**backend["config"], "diagnostics": False}} if backend["id"] == "drainsinkhorn_after" else backend for backend in backends]
    return {**base, "gpu_counts": [1], "warmup": 3, "repeat": 10, "inner_repeat": 20,
            "tasks": tasks, "backends": backends}


def scope_artifact(path: Path, *, batch: int, n: int, m: int, dimension: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    coordinate_scale = np.sqrt(4.0 / dimension)
    x = (rng.uniform(0.0, 1.0, size=(batch, n, dimension)) * coordinate_scale).astype(np.float32)
    y = (rng.uniform(0.0, 1.0, size=(batch, m, dimension)) * coordinate_scale).astype(np.float32)
    a = rng.lognormal(0.0, 0.5, size=(batch, n))
    b = rng.lognormal(0.0, 0.5, size=(batch, m))
    a = (a / a.sum(axis=1, keepdims=True)).astype(np.float32)
    b = (b / b.sum(axis=1, keepdims=True)).astype(np.float32)
    provenance = {"schema": "drainsinkhorn_prepared_task_v1", "task": "synthetic_scope_probe",
                  "seed": seed, "batch": batch, "n": n, "m": m, "dimension": dimension,
                  "coordinate_scale": float(coordinate_scale), "marginals": "normalized lognormal(0,0.5)",
                  "cost": "squared Euclidean", "claim_scope": "synthetic controlled boundary, not real application data"}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, source_points=x, target_points=y, a=a, b=b,
                        provenance_json=np.asarray(json.dumps(provenance, sort_keys=True)))


def scope_manifest(base: dict, output_dir: Path, *, epsilon: float, seed: int,
                   extended: bool = False) -> dict:
    tasks = []
    cases = (*SCOPE_GRID, *SCOPE_EDGES, *(SCOPE_CROSSOVER if extended else ()))
    for index, (batch, n, m, dimension) in enumerate(cases):
        task_seed = seed + index
        artifact = output_dir / f"scope_b{batch}_n{n}_m{m}_d{dimension}.npz"
        scope_artifact(artifact, batch=batch, n=n, m=m, dimension=dimension, seed=task_seed)
        tasks.append({"id": artifact.stem, "module": "benchmarks.workloads.prepared_geometry",
                      "config": {"artifact": str(artifact.resolve()), "multi_gpu_mode": "fixed_work_shard",
                                 "epsilon": epsilon, "stopping": "adaptive", "tolerance": 1e-4,
                                 "quality_tolerance": 2e-3, "max_iterations": 2000, "check_every": 5}})
    allowed = {"drainsinkhorn_after", "pot_native"}
    if extended:
        allowed.add("ott_jax")
    backends = [backend for backend in base["backends"] if backend["id"] in allowed]
    if extended and not any(backend["id"] == "ott_jax" for backend in backends):
        raise ValueError("extended scope requires an OTT-JAX backend in the base manifest")
    return {**base, "gpu_counts": [1], "warmup": 3, "repeat": 10, "inner_repeat": 20,
            "tasks": tasks, "backends": backends}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cap", "scope"))
    parser.add_argument("--base-manifest", type=Path, default=BASE)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260922)
    parser.add_argument("--extended", action="store_true",
                        help="add N=96,192,256 at each B and include OTT-JAX")
    args = parser.parse_args()
    base = json.loads(args.base_manifest.read_text(encoding="utf-8-sig"))
    if args.mode == "scope":
        if args.output_dir is None:
            parser.error("scope requires --output-dir")
        manifest = scope_manifest(base, args.output_dir, epsilon=args.epsilon,
                                  seed=args.seed, extended=args.extended)
    else:
        manifest = cap_manifest(base)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
