"""Execute one backend-neutral task shard under one selected backend plugin."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from .loader import load_json_object, load_module
from .memory_monitor import NVMLMemoryReader, SampledMemoryPeak
from ..workloads._artifact import audit_solution, write_audit_artifact


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.tolist() if value.ndim else value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _nccl_version() -> Any:
    try:
        return torch.cuda.nccl.version()
    except (AttributeError, RuntimeError):
        return None


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _source_identity(path: Path) -> dict[str, Any]:
    commit = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()
    provenance_path = path / "SOURCE_PROVENANCE.json"
    provenance = (
        json.loads(provenance_path.read_text(encoding="utf-8-sig"))
        if provenance_path.is_file()
        else None
    )
    return {"path": str(path), "git_commit": commit, "provenance": provenance}


def _artifact_identity(config: dict[str, Any]) -> dict[str, Any] | None:
    artifact = config.get("artifact")
    if not artifact:
        return None
    path = Path(artifact).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest(), "size_bytes": path.stat().st_size}


def _median_iqr(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    def percentile(q: float) -> float:
        position = (len(ordered) - 1) * q
        lower = int(position)
        return ordered[lower] + (
            ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]
        ) * (position - lower)
    return statistics.median(ordered), percentile(0.75) - percentile(0.25)


def _jax_allocator_stats(backend: Any) -> dict[str, Any] | None:
    """Return JAX's process high-water mark when the backend is OTT-JAX."""
    jax = getattr(backend, "jax", None)
    if jax is None:
        return None
    try:
        stats = jax.devices("gpu")[0].memory_stats()
        if stats is None:
            return {"status": "unavailable"}
        return {
            "status": "available",
            "scope": "JAX device allocator process high-water; not reset per repeat",
            "peak_bytes_in_use": stats.get("peak_bytes_in_use"),
            "peak_pool_bytes": stats.get("peak_pool_bytes"),
            "bytes_in_use": stats.get("bytes_in_use"),
        }
    except Exception as exc:
        return {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="Task module name or .py path")
    parser.add_argument("--backend", required=True, help="Backend module name or .py path")
    parser.add_argument("--task-config", default="{}")
    parser.add_argument("--backend-config", default="{}")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--audit-output-dir", type=Path,
        help="write one non-timed FP64 validation artifact after solving",
    )
    parser.add_argument(
        "--audit-only", action="store_true",
        help="skip timed samples and write only the non-timed audit artifact",
    )
    args = parser.parse_args()

    if args.warmup < 0 or args.repeat < 1:
        raise SystemExit("warmup must be >= 0 and repeat must be >= 1")
    if args.audit_only and args.audit_output_dir is None:
        raise SystemExit("--audit-only requires --audit-output-dir")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    # Every geometry backend and the common consumer must evaluate the same
    # float32 cost.  Leaving the process-wide default untouched allowed POT's
    # matmul-based cost to use TF32 while the fused kernels used full float32.
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", local_rank)

    task_module = load_module(args.task, role="task")
    backend_module = load_module(args.backend, role="backend")
    task_config = load_json_object(args.task_config, name="task config")
    backend_config = load_json_object(args.backend_config, name="backend config")
    backend_config.setdefault("source_root", os.environ.get("OT_BENCH_SOURCE_ROOT"))
    backend = backend_module.create_backend(backend_config, device=device)
    request = task_module.build_request(
        task_config, device=device, rank=rank, world_size=world_size
    )
    request.validate()

    def run_audit(solved: Any, *, source: str) -> Path:
        legacy_quality = task_module.consume_and_validate(request, solved, task_config)
        audit_record, payload = audit_solution(
            request,
            solved,
            task_config,
            row_chunk=int(task_config.get("audit_row_chunk", task_config.get("consumer_row_chunk", 64))),
        )
        audit_record.update({
            "audit_source": source,
            "rank": rank,
            "world_size": world_size,
            "hostname": socket.gethostname(),
            "local_rank": local_rank,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "device": torch.cuda.get_device_name(device),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "nccl": _nccl_version(),
            "command": [sys.executable, *sys.argv],
            "task": args.task,
            "backend": args.backend,
            "task_config": task_config,
            "backend_config": backend_config,
            "controller_source": _source_identity(Path.cwd()),
            "backend_source": (
                _source_identity(Path(backend_config["source_root"]))
                if backend_config.get("source_root") else None
            ),
            "artifact_identity": _artifact_identity(task_config),
            "request_metadata": request.metadata,
            "result_metadata": solved.metadata,
            "legacy_fp32_quality": legacy_quality,
        })
        rank_dir = args.audit_output_dir / f"rank-{rank:02d}"
        return write_audit_artifact(rank_dir, _jsonable(audit_record), payload)

    def write_audit_manifest() -> dict[str, Any] | None:
        if rank != 0 or args.audit_output_dir is None:
            return None
        rank_audits = []
        for index in range(world_size):
            descriptor_path = args.audit_output_dir / f"rank-{index:02d}" / "audit.json"
            descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
            rank_audits.append({
                "rank": index,
                "path": str(descriptor_path),
                "quality_pass": bool(descriptor.get("quality_pass", False)),
                "maximum_marginal_l1": descriptor.get("maximum_marginal_l1"),
            })
        manifest = {
            "schema": "drainsinkhorn_audit_manifest_v1",
            "task": args.task,
            "backend": args.backend,
            "world_size": world_size,
            "rank_dirs": [f"rank-{index:02d}" for index in range(world_size)],
            "validator": "common_fp64_centered_squared_euclidean_v1",
            "timed_samples_omitted": args.audit_only,
            "rank_audits": rank_audits,
            "quality_pass": all(item["quality_pass"] for item in rank_audits),
            "maximum_marginal_l1": max(
                float(item["maximum_marginal_l1"]) for item in rank_audits
            ),
        }
        _atomic_json(args.audit_output_dir / "manifest.json", manifest)
        return manifest

    first_call = None
    if task_config.get("record_first_call", False):
        _sync(device)
        cold_start = time.perf_counter()
        cold_result = backend.solve(request)
        cold_quality = task_module.consume_and_validate(request, cold_result, task_config)
        _sync(device)
        first_call = {
            "seconds": time.perf_counter() - cold_start,
            "quality_pass": cold_quality.get("quality_pass"),
            "maximum_marginal_l1": cold_quality.get("maximum_marginal_l1"),
            "result_metadata": cold_result.metadata,
        }
        del cold_result

    warmup_seconds: list[float] = []
    for _ in range(args.warmup):
        warm_start = time.perf_counter()
        result = backend.solve(request)
        task_module.consume_and_validate(request, result, task_config)
        _sync(device)
        warmup_seconds.append(time.perf_counter() - warm_start)
        del result
    if distributed:
        dist.barrier()

    if args.audit_only:
        audit_result = backend.solve(request)
        _sync(device)
        run_audit(audit_result, source="audit_only_non_timed")
        del audit_result
        if distributed:
            dist.barrier()
        audit_manifest = write_audit_manifest()
        if distributed:
            dist.barrier()
            dist.destroy_process_group()
        if rank == 0 and audit_manifest is not None and not audit_manifest["quality_pass"]:
            raise SystemExit("common FP64 audit quality gate failed; audit.json retained")
        return

    samples: list[dict[str, Any]] = []
    iteration_hashes: list[str] = []
    first_potentials = None
    for repeat_index in range(args.repeat):
        _sync(device)
        torch.cuda.reset_peak_memory_stats(device)
        event_start, event_solved, event_consumed = (
            torch.cuda.Event(enable_timing=True) for _ in range(3)
        )
        started_at_unix = time.time()
        started = time.perf_counter()
        event_start.record()
        result = backend.solve(request)
        event_solved.record()
        quality = task_module.consume_and_validate(request, result, task_config)
        event_consumed.record()
        _sync(device)
        elapsed = time.perf_counter() - started
        finished_at_unix = time.time()
        if repeat_index == 0 and task_config.get("record_potentials", False):
            first_potentials = {
                "f": _jsonable(result.f), "g": _jsonable(result.g),
            }
        first_passage = result.metadata.pop("first_passage", None)
        if repeat_index == 0 and first_passage is not None and "instances" in quality:
            quality["instances"]["first_passage"] = _jsonable(first_passage)
        iterations = quality.get("instances", {}).get("iterations")
        iteration_hash = hashlib.sha1(
            json.dumps(iterations, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        iteration_hashes.append(iteration_hash)
        if repeat_index:
            quality.pop("instances", None)
        samples.append(
            {
                "repeat": repeat_index,
                "started_at_unix": started_at_unix,
                "finished_at_unix": finished_at_unix,
                "seconds": elapsed,
                "solve_gpu_ms": event_start.elapsed_time(event_solved),
                "consumer_gpu_ms": event_solved.elapsed_time(event_consumed),
                "iterations_sha1": iteration_hash,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "quality": quality,
                "result_metadata": result.metadata,
            }
        )
        # Do not keep the prior solve's output alive during the next trial.
        del result

    # Run a separate memory probe on the same request and warm backend. NVML
    # polling would perturb the short wall-time samples above.
    try:
        memory_reader = NVMLMemoryReader(str(torch.cuda.get_device_properties(device).uuid))
        nvml_error = None
    except Exception as exc:
        memory_reader = None
        nvml_error = f"{type(exc).__name__}: {exc}"
    monitor = SampledMemoryPeak(memory_reader.read) if memory_reader is not None else None
    _sync(device)
    torch.cuda.reset_peak_memory_stats(device)
    memory_torch_start_allocated = torch.cuda.memory_allocated(device)
    memory_torch_start_reserved = torch.cuda.memory_reserved(device)
    if monitor is not None:
        monitor.start()
    jax_before = _jax_allocator_stats(backend)
    memory_result = backend.solve(request)
    jax_after_solve = _jax_allocator_stats(backend)
    task_module.consume_and_validate(request, memory_result, task_config)
    _sync(device)
    jax_after_consumer = _jax_allocator_stats(backend)
    nvml_memory = (
        monitor.stop() if monitor is not None
        else {"status": "unavailable", "error": nvml_error}
    )
    memory_probe = {
        "phase": "separate untimed solve plus common consumer after timed repeats",
        "torch_start_allocated_bytes": memory_torch_start_allocated,
        "torch_start_reserved_bytes": memory_torch_start_reserved,
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "jax_before": jax_before,
        "jax_after_solve": jax_after_solve,
        "jax_after_consumer": jax_after_consumer,
        "nvml": nvml_memory,
    }
    del memory_result

    if args.audit_output_dir is not None:
        audit_result = backend.solve(request)
        _sync(device)
        run_audit(audit_result, source="post_timing_non_timed")
        del audit_result
        if distributed:
            dist.barrier()
        write_audit_manifest()

    rank_record = {
        "schema": "drainsinkhorn_four_backend_rank_v1",
        "hostname": socket.gethostname(),
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device": torch.cuda.get_device_name(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "nccl": _nccl_version(),
        "task": args.task,
        "backend": args.backend,
        "task_config": task_config,
        "backend_config": backend_config,
        "command": [sys.executable, *sys.argv],
        "controller_source": _source_identity(Path.cwd()),
        "backend_source": (
            _source_identity(Path(backend_config["source_root"]))
            if backend_config.get("source_root")
            else None
        ),
        "warmup": args.warmup,
        "repeat": args.repeat,
        "samples": samples,
        "warmup_seconds": warmup_seconds,
        "first_call": first_call,
        "first_potentials": first_potentials,
        "memory_probe": memory_probe,
        "median_seconds": statistics.median(sample["seconds"] for sample in samples),
        "iqr_seconds": _median_iqr([sample["seconds"] for sample in samples])[1],
        "median_solve_gpu_ms": statistics.median(sample["solve_gpu_ms"] for sample in samples),
        "median_consumer_gpu_ms": statistics.median(
            sample["consumer_gpu_ms"] for sample in samples
        ),
        "iterations_identical_across_samples": len(set(iteration_hashes)) == 1,
        "quality_pass": all(sample["quality"].get("quality_pass", True) for sample in samples),
        "audit_output_dir": str(args.audit_output_dir) if args.audit_output_dir is not None else None,
    }
    rank_path = args.output_dir / f"rank-{rank:02d}.json"
    _atomic_json(rank_path, rank_record)
    if distributed:
        dist.barrier()
    if rank == 0:
        ranks = [
            json.loads((args.output_dir / f"rank-{index:02d}.json").read_text(encoding="utf-8"))
            for index in range(world_size)
        ]
        quality_pass = all(rank_data["quality_pass"] for rank_data in ranks)
        aggregate = {
            "schema": "drainsinkhorn_four_backend_job_v1",
            "status": "complete" if quality_pass else "quality_failed",
            "quality_pass": quality_pass,
            "world_size": world_size,
            "rank_files": [f"rank-{index:02d}.json" for index in range(world_size)],
            "per_repeat_makespan_seconds": [
                max(rank_data["samples"][repeat]["seconds"] for rank_data in ranks)
                for repeat in range(args.repeat)
            ],
            "sum_peak_allocated_bytes_by_rank": sum(
                max(sample["peak_allocated_bytes"] for sample in rank_data["samples"])
                for rank_data in ranks
            ),
            "ranks": ranks,
        }
        aggregate["median_makespan_seconds"] = statistics.median(
            aggregate["per_repeat_makespan_seconds"]
        )
        _atomic_json(args.output_dir / "result.json", aggregate)
    if distributed:
        dist.destroy_process_group()
    if rank == 0 and not quality_pass:
        raise SystemExit("quality gate failed; full diagnostics saved in result.json")


if __name__ == "__main__":
    main()
