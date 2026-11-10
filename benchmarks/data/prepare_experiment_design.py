"""Prepare A3/A9/A11 inputs, manifests, and host-local command lists.

This is a preparation entry point. It never starts a GPU job or contacts a host.
Run once on each data host with the same frozen observations and seed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

from .precision_reference import read_observations
from .regroup_instances import run as regroup
from .scope_sweep import cap_manifest, scope_manifest


HERE = Path(__file__).resolve().parents[2]
REAL_MANIFEST = HERE / "benchmarks/data/templates/manifest.real.template.json"
MECHANISM_MANIFEST = HERE / "benchmarks/data/templates/manifest.mechanism.json"
DEFAULT_A3_TASKS = ("domdec_tile04", "mot17_bucket016", "mot17_bucket032")
A3_BACKENDS = ("resident_active", "resident_static_checked", "pot_native")


def _artifact_path(root: Path, reference: str) -> Path:
    parts = Path(reference).parts
    if "data" not in parts:
        raise ValueError(f"expected data-relative task artifact path: {reference}")
    return root.joinpath(*parts[parts.index("data") + 1:]).resolve()


def _rebase_manifest(path: Path, artifact_root: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    for task in value["tasks"]:
        task["config"]["artifact"] = str(_artifact_path(artifact_root, task["config"]["artifact"]))
    return value


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _host_command(key: str, manifest: Path, bench_root: Path, prefix: str,
                  cuda_visible_devices: str) -> dict:
    campaign = f"{prefix}_{key}"
    return {"campaign": campaign, "manifest": str(manifest),
            "output_root": str(bench_root / "results" / campaign),
            "cwd": str(HERE),
            "env": {"CUDA_VISIBLE_DEVICES": cuda_visible_devices},
            "argv": ["python", "-m", "benchmarks.bench_solve", "--manifest", str(manifest),
                     "--output-root", str(bench_root / "results" / campaign), "--solver-root", str(HERE),
                     "--gpu-count", "1"]}


def _write_commands(output_dir: Path, commands: list[dict]) -> None:
    _write_json(output_dir / "commands.json", {"schema": "drainsinkhorn_host_local_commands_v1",
                                                "commands": commands})
    lines = ["# Host-local commands; inspect each campaign status before continuing.",
             "# Run after data preparation."]
    for item in commands:
        lines.append(f"cd {shlex.quote(item['cwd'])}")
        lines.append(" ".join(f"{key}={shlex.quote(value)}" for key, value in item["env"].items())
                     + " " + shlex.join(item["argv"]))
    (output_dir / "commands.sh.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_pilot(*, artifact_dir: Path, output_dir: Path, bench_root: Path,
                  campaign_prefix: str, task_ids: tuple[str, ...],
                  cuda_visible_devices: str = "0",
                  real_manifest: Path = REAL_MANIFEST) -> dict:
    artifact_dir, output_dir, bench_root = artifact_dir.resolve(), output_dir.resolve(), bench_root.resolve()
    real = _rebase_manifest(real_manifest, artifact_dir)
    tasks = [next(item for item in real["tasks"] if item["id"] == task_id) for task_id in task_ids]
    for task in tasks:
        if not Path(task["config"]["artifact"]).is_file():
            raise FileNotFoundError(task["config"]["artifact"])
    backend = next(item for item in real["backends"] if item["id"] == "drainsinkhorn_after")
    pilot = {**real, "gpu_counts": [1], "warmup": 1, "repeat": 1, "inner_repeat": 1,
             "tasks": tasks, "backends": [backend]}
    manifest = output_dir / "manifests" / "pilot.json"
    _write_json(manifest, pilot)
    commands = [_host_command("pilot", manifest, bench_root, campaign_prefix,
                              cuda_visible_devices)]
    _write_commands(output_dir, commands)
    record = {"schema": "drainsinkhorn_pilot_preparation_v1", "manifest": str(manifest),
              "tasks": list(task_ids), "commands": commands,
              "source_commit_at_preparation": subprocess.check_output(
                  ["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()}
    _write_json(output_dir / "pilot_preparation.json", record)
    return record


def export_pilot(*, results_root: Path, observations_dir: Path,
                 task_ids: tuple[str, ...]) -> dict:
    observations_dir = observations_dir.resolve()
    exported = {}
    for task_id in task_ids:
        source = results_root / f"{task_id}__g1__repeat-00" / "drainsinkhorn_after" / "result.json"
        record = json.loads(source.read_text(encoding="utf-8"))
        if len(record["ranks"]) != 1:
            raise ValueError(f"{source}: pilot requires one rank")
        rank = record["ranks"][0]
        quality = rank["samples"][0]["quality"]
        rows = read_observations(source)
        destination = observations_dir / f"{task_id}.csv"
        observations_dir.mkdir(parents=True, exist_ok=True)
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["index", "iterations", "row_l1", "column_l1"])
            writer.writeheader()
            writer.writerows({key: row[key] for key in writer.fieldnames}
                             for _, row in sorted(rows.items()))
        sidecar = {"source_result": str(source.resolve()), "task_config": rank["task_config"],
                   "controller_source": rank.get("controller_source"),
                   "backend_source": rank.get("backend_source"),
                   "quality": {key: value for key, value in quality.items() if key != "instances"},
                   "n_instances": len(rows),
                   "strict_quality_pass": quality.get("quality_pass")}
        _write_json(destination.with_suffix(".meta.json"), sidecar)
        exported[task_id] = {"csv": str(destination), "meta": str(destination.with_suffix(".meta.json")),
                             "instances": len(rows)}
    return {"schema": "drainsinkhorn_pilot_export_v1", "exported": exported}


def prepare(*, artifact_dir: Path, observations_dir: Path, output_dir: Path,
            bench_root: Path, campaign_prefix: str, task_ids: tuple[str, ...],
            group_size: int = 32, pool_size: int = 256, seed: int = 20260922,
            cuda_visible_devices: str = "0",
            dry_run: bool = False, real_manifest: Path = REAL_MANIFEST,
            mechanism_manifest: Path = MECHANISM_MANIFEST) -> dict:
    artifact_dir = artifact_dir.resolve()
    observations_dir = observations_dir.resolve()
    output_dir = output_dir.resolve()
    bench_root = bench_root.resolve()
    real = _rebase_manifest(real_manifest, artifact_dir)
    mechanism = _rebase_manifest(mechanism_manifest, artifact_dir)
    real_by_id = {item["id"]: item for item in real["tasks"]}
    mechanism_by_id = {item["id"]: item for item in mechanism["tasks"]}
    if not task_ids or len(set(task_ids)) != len(task_ids):
        raise ValueError("A3 task IDs must be nonempty and unique")
    if group_size < 2 or pool_size < group_size:
        raise ValueError("pool size must contain at least one group of size >= 2")
    if set(A3_BACKENDS) - {item["id"] for item in mechanism["backends"]}:
        raise ValueError("mechanism manifest lacks an A3 comparison backend")
    required = sorted(set(task_ids) | {"domdec_tile04", "mot17_bucket016", "mot17_bucket032"})
    missing = [task_id for task_id in required if task_id not in real_by_id]
    if missing or any(task_id not in mechanism_by_id for task_id in task_ids):
        raise ValueError(f"task missing from real or mechanism manifest: {missing or task_ids}")
    observation_paths: dict[str, Path] = {}
    artifact_paths: dict[str, Path] = {}
    coverage: dict[str, dict] = {}
    for task_id in required:
        artifact = Path(real_by_id[task_id]["config"]["artifact"])
        if not artifact.is_file():
            raise FileNotFoundError(f"prepared real artifact is missing: {artifact}")
        artifact_paths[task_id] = artifact
    for task_id in task_ids:
        observation = observations_dir / f"{task_id}.csv"
        if not observation.is_file():
            raise FileNotFoundError(f"per-instance observation CSV is missing: {observation}")
        observed = read_observations(observation)
        with np.load(artifact_paths[task_id], allow_pickle=False) as loaded:
            count = len(loaded["a"])
        if set(observed) != set(range(count)):
            raise ValueError(f"{observation}: expected all {count} zero-based artifact indices")
        cap = int(real_by_id[task_id]["config"]["max_iterations"])
        for row in observed.values():
            iteration = float(row["iterations"])
            row_l1 = float(row["row_l1"])
            column_l1 = float(row["column_l1"])
            if (not all(map(math.isfinite, (iteration, row_l1, column_l1)))
                    or iteration <= 0 or iteration > cap or row_l1 < 0 or column_l1 < 0):
                raise ValueError(f"{observation}: invalid pilot iteration or residual")
        observation_paths[task_id] = observation
        coverage[task_id] = {"instances": count, "observation_rows": len(observed),
                             "expected_epsilon": real_by_id[task_id]["config"]["epsilon"],
                             "expected_cap": cap,
                             "pilot_epsilon_provenance": "not encoded in required CSV columns"}
    if not campaign_prefix or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in campaign_prefix):
        raise ValueError("campaign prefix must contain only letters, digits, underscores, or hyphens")
    manifest_paths = {f"a3_{task_id}": output_dir / "manifests" / f"a3_{task_id}.json" for task_id in task_ids}
    manifest_paths.update(cap=output_dir / "manifests" / "cap.json",
                          scope=output_dir / "manifests" / "scope.json")
    commands = [_host_command(key, path, bench_root, campaign_prefix, cuda_visible_devices)
                for key, path in manifest_paths.items()]
    plan = {"schema": "drainsinkhorn_experiment_design_preparation_v1",
            "mode": "dry-run" if dry_run else "prepare-only", "artifact_dir": str(artifact_dir),
            "observations_dir": str(observations_dir), "output_dir": str(output_dir),
            "bench_root": str(bench_root), "campaign_prefix": campaign_prefix,
            "a3_task_ids": list(task_ids), "a3_backends": list(A3_BACKENDS),
            "group_size": group_size, "pool_size": pool_size, "seed": seed,
            "input_coverage": coverage,
            "manifests": {key: str(path) for key, path in manifest_paths.items()},
            "commands": commands}
    if dry_run:
        return plan
    mechanism["backends"] = [item for item in mechanism["backends"] if item["id"] in A3_BACKENDS]
    mechanism["inner_repeat"] = 20
    for task_id in task_ids:
        regroup(artifact=artifact_paths[task_id], observed_csv=observation_paths[task_id],
                base_manifest=mechanism, task_id=task_id,
                output_dir=output_dir / "data" / f"a3_{task_id}",
                manifest_out=manifest_paths[f"a3_{task_id}"],
                group_size=group_size, pool_size=pool_size, seed=seed)
    _write_json(manifest_paths["cap"], cap_manifest(real))
    _write_json(manifest_paths["scope"],
                scope_manifest(real, output_dir / "data" / "scope", epsilon=0.05, seed=seed))
    _write_commands(output_dir, commands)
    source_commit = subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    plan["source_commit_at_preparation"] = source_commit
    plan["command"] = sys.argv
    _write_json(output_dir / "preparation.json", plan)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--pilot-only", action="store_true")
    mode.add_argument("--export-pilot", action="store_true")
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--observations-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bench-root", type=Path)
    parser.add_argument("--campaign-prefix")
    parser.add_argument("--pilot-results-root", type=Path)
    parser.add_argument("--cuda-visible-devices", default="0")
    parser.add_argument("--a3-task", action="append", dest="task_ids")
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--pool-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260922)
    args = parser.parse_args()
    task_ids = tuple(args.task_ids or DEFAULT_A3_TASKS)
    if args.export_pilot:
        if args.pilot_results_root is None or args.observations_dir is None:
            parser.error("--export-pilot requires --pilot-results-root and --observations-dir")
        plan = export_pilot(results_root=args.pilot_results_root,
                            observations_dir=args.observations_dir, task_ids=task_ids)
    else:
        if args.artifact_dir is None or args.output_dir is None or args.bench_root is None or args.campaign_prefix is None:
            parser.error("preparation requires --artifact-dir, --output-dir, --bench-root, and --campaign-prefix")
        if args.pilot_only:
            plan = prepare_pilot(artifact_dir=args.artifact_dir, output_dir=args.output_dir,
                                 bench_root=args.bench_root, campaign_prefix=args.campaign_prefix,
                                 task_ids=task_ids,
                                 cuda_visible_devices=args.cuda_visible_devices)
        else:
            if args.observations_dir is None:
                parser.error("--dry-run/--prepare-only requires --observations-dir")
            plan = prepare(artifact_dir=args.artifact_dir, observations_dir=args.observations_dir,
                           output_dir=args.output_dir, bench_root=args.bench_root,
                           campaign_prefix=args.campaign_prefix, task_ids=task_ids,
                           group_size=args.group_size, pool_size=args.pool_size,
                           seed=args.seed, cuda_visible_devices=args.cuda_visible_devices,
                           dry_run=args.dry_run)
    print(json.dumps(plan, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
