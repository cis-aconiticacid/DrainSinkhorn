"""Solve inference workloads from a manifest: every backend on every workload, one process per arm.

A manifest (benchmarks/manifests/) lists the workloads (benchmarks/workloads/), the backends
(benchmarks/backends/: DrainSinkhorn and its execution variants, OTT-JAX, POT, GeomLoss, LogSinkhornGPU,
FlashSinkhorn), the warmup, the outer blocks (``repeat``) and the timed calls per block (``inner_repeat``).
Each arm runs in its own process (benchmarks/core/runner.py), and arms are rotated over outer blocks. A timed
call runs from the inputs on the device to the output checked by the workload's common consumer (two-sided
marginal L1 per instance). ``execution_mode: audit_only`` instead writes the FP64 audit of one returned
solution per arm, untimed. ``record_first_call`` in a workload's config also times the first call of each
fresh process.

Usage: python -m benchmarks.bench_solve --manifest M.json --output-root OUT --data-root DATA --solver-root SOLVER
Then:  python -m benchmarks.analyze_solve OUT --reference drainsinkhorn_after --json-out OUT/analysis.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any


def _read_manifest(path: Path, roots: dict[str, str] | None = None) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    for placeholder, root in (roots or {}).items():
        text = text.replace(placeholder, json.dumps(str(Path(root).resolve()))[1:-1])
    value = json.loads(text)
    if value.get("schema") != "drainsinkhorn_four_backend_manifest_v1":
        raise ValueError("unsupported manifest schema")
    if value.get("execution_mode", "timed") not in ("timed", "audit_only"):
        raise ValueError("execution_mode must be timed or audit_only")
    backend_ids = [backend["id"] for backend in value.get("backends", [])]
    if not backend_ids or len(set(backend_ids)) != len(backend_ids):
        raise ValueError("manifest must define at least one backend with unique IDs")
    if int(value.get("repeat", 5)) < 1 or int(value.get("inner_repeat", 20)) < 1 or int(value.get("warmup", 3)) < 0:
        raise ValueError("repeat and inner_repeat must be positive; warmup must be nonnegative")
    gpu_counts = value.get("gpu_counts", [])
    if not gpu_counts or len(set(gpu_counts)) != len(gpu_counts) or any(
        count not in (1, 4) for count in gpu_counts
    ):
        raise ValueError("gpu_counts must contain unique values from [1, 4]")
    if not value.get("tasks"):
        raise ValueError("manifest has no tasks; add tasks before launching")
    return value


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _trial_matrix(manifest: dict[str, Any], output_root: Path) -> list[dict[str, Any]]:
    trials = []
    for task in manifest["tasks"]:
        for gpu_count in manifest["gpu_counts"]:
            for repeat_index in range(int(manifest.get("repeat", 5))):
                trial_id = f"{task['id']}__g{gpu_count}__repeat-{repeat_index:02d}"
                backends = manifest["backends"]
                offset = repeat_index % len(backends)
                order = backends[offset:] + backends[:offset]
                trials.append(
                    {
                        "id": trial_id,
                        "task": task,
                        "backends": order,
                        "gpu_count": gpu_count,
                        "repeat_index": repeat_index,
                        "output_dir": str(output_root / trial_id),
                    }
                )
    return trials


def _bench_root() -> Path:
    return Path(os.environ.get("BENCH_ROOT", Path.cwd()))


def _controller_root(manifest: dict[str, Any]) -> Path:
    configured = manifest.get("controller_root")
    return Path(configured) if configured else Path(__file__).resolve().parents[1]


def _backend_source_root(backend: dict[str, Any]) -> str | None:
    configured = backend.get("source_root")
    if not configured:
        return None
    path = Path(configured)
    return str(path if path.is_absolute() else _bench_root() / path)


def _source_revision(path: Path) -> str | None:
    if not (path / ".git").exists():
        return None
    completed = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def _run_identity(manifest: dict[str, Any], visible_gpus: int) -> str:
    source_roots = {_controller_root(manifest)}
    source_roots.update(
        Path(path) for backend in manifest["backends"]
        if (path := _backend_source_root(backend)) is not None
    )
    identity = {
        "manifest": manifest,
        "visible_gpus": visible_gpus,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "source_revisions": {
            str(path): _source_revision(path) for path in sorted(source_roots)
        },
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _archive_failed_attempt(output_dir: Path) -> None:
    if not output_dir.exists():
        return
    attempt = 1
    while True:
        archive = output_dir.with_name(f"{output_dir.name}_attempt-{attempt:02d}")
        if not archive.exists():
            output_dir.rename(archive)
            return
        attempt += 1


def _audit_complete(output_dir: Path) -> bool:
    """Return whether an audit-only arm has a completed, passing checkpoint."""

    marker = output_dir / "audit" / "manifest.json"
    if not marker.is_file():
        return False
    try:
        value = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return value.get("schema") == "drainsinkhorn_audit_manifest_v1" and bool(
        value.get("quality_pass")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--data-root", default="data", help="replaces @DATA@ in the manifest (prepared inputs)")
    parser.add_argument("--solver-root", default=".", help="replaces @SOLVER@ (the DrainSinkhorn source root)")
    parser.add_argument(
        "--gpu-count", type=int, choices=(1, 4),
        help="run only this GPU count from the manifest",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="retry only failed arms of a terminal campaign with identical inputs and source revisions",
    )
    args = parser.parse_args()
    manifest = _read_manifest(args.manifest, {"@DATA@": args.data_root, "@SOLVER@": args.solver_root})
    timing_config = {
        "warmup": int(manifest.get("warmup", 3)),
        "inner_repeat": int(manifest.get("inner_repeat", 20)),
        "outer_repeat": int(manifest.get("repeat", 5)),
    }
    audit_only = manifest.get("execution_mode", "timed") == "audit_only"
    if args.gpu_count is not None:
        if args.gpu_count not in manifest["gpu_counts"]:
            parser.error(f"GPU count {args.gpu_count} is not in the manifest")
        manifest["gpu_counts"] = [args.gpu_count]
    visible_gpus = torch_gpu_count()
    if visible_gpus < max(manifest["gpu_counts"]):
        raise RuntimeError(
            f"expected at least {max(manifest['gpu_counts'])} visible GPUs for this campaign, "
            f"found {visible_gpus}"
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    status_path = args.output_root / "status.json"
    trials = _trial_matrix(manifest, args.output_root)
    run_identity = _run_identity(manifest, visible_gpus)
    previous_results: list[dict[str, Any]] = []
    if status_path.exists():
        if not args.resume:
            raise FileExistsError(f"campaign already has status; use a new output root: {status_path}")
        previous = json.loads(status_path.read_text(encoding="utf-8"))
        if previous.get("run_identity") != run_identity:
            raise ValueError("cannot resume campaign with different manifest, GPU, or source revisions")
        if previous.get("status") == "complete" and not previous.get("arms_failed"):
            print(f"campaign already complete: {status_path}")
            return
        if previous.get("status") not in ("complete_with_failures", "scheduler_failed"):
            raise ValueError(f"campaign is not terminal: {previous.get('status')}")
        previous_results = [
            result for result in previous.get("results", [])
            if not result.get("scheduler_exception")
            and len(result.get("arms", [])) == len(result.get("backend_order", []))
            and all(arm["returncode"] == 0 for arm in result["arms"])
        ]
        attempt = 1
        while True:
            archived_status = status_path.with_name(f"status_attempt-{attempt:02d}.json")
            if not archived_status.exists():
                status_path.rename(archived_status)
                break
            attempt += 1
    completed_ids = {result["id"] for result in previous_results}
    trials_to_run = [trial for trial in trials if trial["id"] not in completed_ids]
    _atomic_json(
        status_path,
        {
            "schema": "drainsinkhorn_four_backend_status_v1",
            "execution_mode": manifest.get("execution_mode", "timed"),
            "status": "starting",
            "hostname": socket.gethostname(),
            "gpu_counts": manifest["gpu_counts"],
            "visible_gpus": visible_gpus,
            "trials_total": len(trials),
            "trials_complete": len(previous_results),
            "arms_failed": 0,
            "run_identity": run_identity,
            "resumed_from": str(archived_status) if args.resume else None,
            "results": previous_results,
            **timing_config,
        },
    )

    import ray

    try:
        ray.init(
            num_gpus=visible_gpus,
            include_dashboard=False,
            log_to_driver=False,
            _metrics_export_port=0,
        )
    except Exception:
        _atomic_json(status_path, {
            "schema": "drainsinkhorn_four_backend_status_v1",
            "execution_mode": manifest.get("execution_mode", "timed"),
            "status": "scheduler_failed",
            "hostname": socket.gethostname(),
            "gpu_counts": manifest["gpu_counts"],
            "visible_gpus": visible_gpus,
            "trials_total": len(trials),
            "trials_complete": len(previous_results),
            "arms_failed": 0,
            "run_identity": run_identity,
            "resumed_from": str(archived_status) if args.resume else None,
            "results": previous_results,
            "traceback": traceback.format_exc(),
            **timing_config,
        })
        raise

    @ray.remote
    def run_trial(trial: dict[str, Any]) -> dict[str, Any]:
        task = trial["task"]
        gpu_count = int(trial["gpu_count"])
        trial_dir = Path(trial["output_dir"])
        trial_dir.mkdir(parents=True, exist_ok=True)
        arms = []
        for backend in trial["backends"]:
            output_dir = trial_dir / backend["id"]
            arm_status = output_dir / "arm_status.json"
            if args.resume and output_dir.exists() and not arm_status.exists():
                uncheckpointed_result = output_dir / "result.json"
                if uncheckpointed_result.exists():
                    result = json.loads(uncheckpointed_result.read_text(encoding="utf-8"))
                    if result.get("status") == "complete":
                        raise ValueError(f"completed arm lacks a matching checkpoint: {output_dir}")
            if args.resume and arm_status.exists():
                saved = json.loads(arm_status.read_text(encoding="utf-8"))
                if saved.get("run_identity") != run_identity:
                    raise ValueError(f"arm identity mismatch: {arm_status}")
                if saved.get("returncode") == 0:
                    if audit_only and _audit_complete(output_dir):
                        arms.append(saved["arm"])
                        continue
                    if not audit_only and (output_dir / "result.json").exists():
                        result = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
                        if result.get("status") == "complete":
                            arms.append(saved["arm"])
                            continue
            if args.resume:
                _archive_failed_attempt(output_dir)
            launcher = (
                [sys.executable, "-m", "benchmarks.core.runner"]
                if gpu_count == 1
                else [
                    sys.executable, "-m", "torch.distributed.run", "--standalone",
                    f"--nproc-per-node={gpu_count}", "-m",
                    "benchmarks.core.runner",
                ]
            )
            command = launcher + [
                "--task",
                task["module"],
                "--backend",
                backend["module"],
                "--task-config",
                json.dumps(task.get("config", {}), separators=(",", ":")),
                "--backend-config",
                json.dumps(backend.get("config", {}), separators=(",", ":")),
                "--warmup",
                str(timing_config["warmup"]),
                "--repeat",
                str(timing_config["inner_repeat"]),
                "--output-dir",
                str(output_dir),
            ]
            if audit_only:
                command.extend([
                    "--audit-only",
                    "--audit-output-dir",
                    str(output_dir / "audit"),
                ])
            environment = os.environ.copy()
            source_root = _backend_source_root(backend)
            if source_root:
                environment["OT_BENCH_SOURCE_ROOT"] = source_root
            output_dir.mkdir(parents=True, exist_ok=True)
            started_at_unix = time.time()
            try:
                completed = subprocess.run(
                    command,
                    cwd=_controller_root(manifest),
                    env=environment,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                returncode, output = completed.returncode, completed.stdout
            except Exception:
                # Preserve launch errors as a failed arm and keep the rest of
                # this paired block in the queue.
                returncode, output = 1, traceback.format_exc()
            finished_at_unix = time.time()
            (output_dir / "run.log").write_text(output, encoding="utf-8")
            arm = {
                "backend": backend["id"],
                "started_at_unix": started_at_unix,
                "finished_at_unix": finished_at_unix,
                "returncode": returncode,
                "result": str(output_dir / "result.json"),
                "log": str(output_dir / "run.log"),
            }
            if audit_only:
                arm["audit_manifest"] = str(output_dir / "audit" / "manifest.json")
                arm["complete_marker"] = arm["audit_manifest"]
            else:
                arm["complete_marker"] = arm["result"]
            arms.append(arm)
            _atomic_json(arm_status, {
                "run_identity": run_identity,
                "returncode": returncode,
                "arm": arm,
            })
        return {
            "id": trial["id"],
            "task": task["id"],
            "gpu_count": gpu_count,
            "repeat_index": trial["repeat_index"],
            "backend_order": [backend["id"] for backend in trial["backends"]],
            "arms": arms,
        }

    pending = {}
    for trial in trials_to_run:
        gpu_count = int(trial["gpu_count"])
        reference = run_trial.options(
            num_gpus=gpu_count, num_cpus=max(1, gpu_count)
        ).remote(trial)
        pending[reference] = trial

    completed_trials: list[dict[str, Any]] = list(previous_results)
    failures: list[dict[str, Any]] = []
    try:
        while pending:
            ready, _ = ray.wait(list(pending), num_returns=1)
            trial = pending.pop(ready[0])
            try:
                outcome = ray.get(ready[0])
            except Exception:
                # One failed Ray task must not cancel other independent trials.
                # Keep its traceback in the structured status for later diagnosis.
                outcome = {
                    "id": trial["id"],
                    "task": trial["task"]["id"],
                    "gpu_count": trial["gpu_count"],
                    "repeat_index": trial["repeat_index"],
                    "backend_order": [backend["id"] for backend in trial["backends"]],
                    "arms": [],
                    "scheduler_exception": traceback.format_exc(),
                }
                failures.append({
                    "trial": trial["id"],
                    "scheduler_exception": outcome["scheduler_exception"],
                })
            completed_trials.append(outcome)
            failures.extend(
                {"trial": outcome["id"], **arm}
                for arm in outcome["arms"]
                if arm["returncode"] != 0
            )
            _atomic_json(
                status_path,
                {
                    "schema": "drainsinkhorn_four_backend_status_v1",
                    "execution_mode": manifest.get("execution_mode", "timed"),
                    "status": "running",
                    "hostname": socket.gethostname(),
                    "gpu_counts": manifest["gpu_counts"],
                    "visible_gpus": visible_gpus,
                    "trials_total": len(trials),
                    "trials_complete": len(completed_trials),
                    "arms_failed": len(failures),
                    "failed_items": failures,
                    "run_identity": run_identity,
                    "resumed_from": str(archived_status) if args.resume else None,
                    **timing_config,
                    "last_completed_trial": outcome,
                    "results": completed_trials,
                },
            )
    except BaseException:
        _atomic_json(
            status_path,
            {
                "schema": "drainsinkhorn_four_backend_status_v1",
                "execution_mode": manifest.get("execution_mode", "timed"),
                "status": "scheduler_failed",
                "hostname": socket.gethostname(),
                "gpu_counts": manifest["gpu_counts"],
                "visible_gpus": visible_gpus,
                "trials_total": len(trials),
                "trials_complete": len(completed_trials),
                "arms_failed": len(failures),
                "failed_items": failures,
                "run_identity": run_identity,
                "resumed_from": str(archived_status) if args.resume else None,
                **timing_config,
                "traceback": traceback.format_exc(),
                "results": completed_trials,
            },
        )
        raise
    finally:
        ray.shutdown()

    final_status = "complete" if not failures else "complete_with_failures"
    _atomic_json(
        status_path,
        {
            "schema": "drainsinkhorn_four_backend_status_v1",
            "execution_mode": manifest.get("execution_mode", "timed"),
            "status": final_status,
            "hostname": socket.gethostname(),
            "gpu_counts": manifest["gpu_counts"],
            "visible_gpus": visible_gpus,
            "ray": ray.__version__,
            "trials_total": len(trials),
            "trials_complete": len(completed_trials),
            "arms_failed": len(failures),
            "failed_items": failures,
            "run_identity": run_identity,
            "resumed_from": str(archived_status) if args.resume else None,
            **timing_config,
            "completed_at_unix": time.time(),
            "results": completed_trials,
        },
    )
    if failures:
        raise SystemExit(f"{len(failures)} benchmark arms failed; inspect status.json")


def torch_gpu_count() -> int:
    import torch

    return torch.cuda.device_count()


if __name__ == "__main__":
    main()
