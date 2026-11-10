"""Shared loading, sharding, and quality logic for prepared OT artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..core.protocol import SolveRequest, SolveResult


AUDIT_SCHEMA = "drainsinkhorn_audit_v1"
AUDIT_VALIDATOR = "common_fp64_centered_squared_euclidean_v1"


def load_npz(config: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    path = Path(config["artifact"]).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"prepared task artifact does not exist: {path}")
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {name: loaded[name] for name in loaded.files if name != "provenance_json"}
        provenance = json.loads(str(loaded["provenance_json"].item()))
    return arrays, provenance


def shard_indices(
    count: int,
    config: dict[str, Any],
    *,
    rank: int,
    world_size: int,
) -> np.ndarray:
    mode = config.get("multi_gpu_mode", "fixed_work_shard")
    if mode == "fixed_work_shard":
        indices = np.arange(rank, count, world_size, dtype=np.int64)
    elif mode == "throughput_replication":
        indices = np.arange(count, dtype=np.int64)
    else:
        raise ValueError(f"unsupported multi_gpu_mode: {mode}")
    if indices.size == 0:
        raise ValueError(
            f"rank {rank} received no instances from artifact with {count} instances"
        )
    return indices


def tensor(array: np.ndarray, *, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(array, device=device, dtype=torch.float32)


def convergence_arguments(config: dict[str, Any]) -> dict[str, Any]:
    mode = config.get("stopping", "adaptive")
    if mode == "adaptive":
        return {
            "iterations": None,
            "tolerance": float(config.get("tolerance", 1e-4)),
            "max_iterations": int(config.get("max_iterations", 500)),
            "check_every": int(config.get("check_every", 5)),
        }
    if mode == "fixed":
        return {
            "iterations": int(config.get("iterations", 50)),
            "tolerance": None,
            "max_iterations": int(config.get("iterations", 50)),
            "check_every": int(config.get("check_every", 5)),
        }
    raise ValueError(f"unsupported stopping mode: {mode}")


def plan_statistics(
    request: SolveRequest,
    result: SolveResult,
    *,
    row_chunk: int,
    barycentric_values: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute task outputs and two-sided residuals without backend branches."""

    batch, n_rows = request.a.shape
    column_mass = torch.zeros_like(request.b)
    row_mass = torch.empty_like(request.a)
    transport_cost = torch.zeros(batch, device=request.a.device, dtype=request.a.dtype)
    barycentric = None
    if barycentric_values is not None:
        channels = barycentric_values.shape[-1]
        barycentric = torch.empty(
            (batch, n_rows, channels), device=request.a.device, dtype=request.a.dtype
        )

    epsilon = torch.as_tensor(request.epsilon, device=request.a.device, dtype=request.a.dtype)
    if epsilon.ndim == 0:
        epsilon = epsilon.expand(batch)

    for start in range(0, n_rows, row_chunk):
        stop = min(start + row_chunk, n_rows)
        if request.cost is not None:
            cost = request.cost[:, start:stop]
        else:
            source = request.x[:, start:stop]
            target = request.y
            # Match the squared-Euclidean expression used by POT, DrainSinkhorn,
            # and the fused Flash kernels.  torch.cdist follows a different CUDA
            # path; at small epsilon its rounding delta changes the reconstructed
            # plan enough to invalidate otherwise converged solutions.
            cost = request.cost_scale * (
                source.square().sum(dim=2, keepdim=True)
                + target.square().sum(dim=2).unsqueeze(1)
                - 2.0 * torch.bmm(source, target.transpose(1, 2))
            )
        if result.f is not None and result.g is not None:
            log_plan = (
                result.f[:, start:stop, None] + result.g[:, None, :] - cost
            ) / epsilon[:, None, None]
            plan = torch.exp(log_plan)
        elif result.plan is not None:
            plan = result.plan[:, start:stop]
        else:
            raise ValueError("task requires dual potentials or a materialized plan")
        row_mass[:, start:stop] = plan.sum(dim=2)
        column_mass.add_(plan.sum(dim=1))
        transport_cost.add_((plan * cost).sum(dim=(1, 2)))
        if barycentric is not None:
            barycentric[:, start:stop] = torch.bmm(plan, barycentric_values)

    row_l1 = torch.sum(torch.abs(row_mass - request.a), dim=1)
    column_l1 = torch.sum(torch.abs(column_mass - request.b), dim=1)
    output = {
        "row_l1": row_l1,
        "column_l1": column_l1,
        "maximum_l1": torch.maximum(row_l1, column_l1),
        "transport_cost": transport_cost,
    }
    if barycentric is not None:
        output["barycentric"] = barycentric / request.a.clamp_min(1e-30).unsqueeze(2)
    return output


def quality_record(
    request: SolveRequest,
    result: SolveResult,
    config: dict[str, Any],
    statistics: dict[str, torch.Tensor],
    **task_values: Any,
) -> dict[str, Any]:
    maximum = statistics["maximum_l1"]
    threshold = float(config.get("quality_tolerance", 2e-3))
    observed = float(maximum.max().item())
    finite = bool(torch.isfinite(maximum).all().item())
    strict_threshold = float(config.get("strict_quality_tolerance", 2e-3))
    record: dict[str, Any] = {
        "maximum_marginal_l1": observed,
        "median_marginal_l1": float(maximum.median().item()),
        "mean_transport_cost": float(statistics["transport_cost"].mean().item()),
        "quality_tolerance": threshold,
        "quality_pass": finite and observed <= threshold,
        "strict_quality_tolerance": strict_threshold,
        "strict_quality_pass": finite and observed <= strict_threshold,
        **task_values,
    }
    internal_tolerance = request.tolerance
    row_l1 = statistics["row_l1"].detach().cpu().tolist()
    column_l1 = statistics["column_l1"].detach().cpu().tolist()
    maximum_cpu = maximum.detach().cpu()
    iterations_list = (
        result.iterations_per_problem.detach().cpu().tolist()
        if result.iterations_per_problem is not None else None
    )
    instances: dict[str, Any] = {
        "iterations": iterations_list,
        "row_l1": row_l1,
        "column_l1": column_l1,
    }
    if request.metadata.get("task") == "mot17_adjacent_frame_association":
        padding_floor = float(request.metadata.get("provenance", {}).get("padding_mass_per_point", 1e-8))
        instances["padding_count_inferred_source"] = (
            request.a == padding_floor
        ).sum(dim=1).detach().cpu().tolist()
        instances["padding_count_inferred_target"] = (
            request.b == padding_floor
        ).sum(dim=1).detach().cpu().tolist()
    n_instances = int(maximum.numel())
    n_converged = (
        int((maximum_cpu <= internal_tolerance).sum().item())
        if internal_tolerance is not None else None
    )
    record.update({
        "n_instances": n_instances,
        "internal_tolerance": internal_tolerance,
        "n_converged_internal": n_converged,
        "converged_internal_fraction": n_converged / n_instances if n_converged is not None else None,
        "n_at_cap": sum(int(step >= request.max_iterations) for step in iterations_list)
        if iterations_list is not None else None,
        "maximum_l1_quantiles": {
            key: float(torch.quantile(maximum_cpu, q).item())
            for key, q in (("p50", 0.5), ("p90", 0.9), ("p95", 0.95), ("p99", 0.99), ("max", 1.0))
        },
        "instances": instances,
    })
    if result.iterations_per_problem is not None:
        iterations = result.iterations_per_problem.float()
        record.update(
            {
                "minimum_iterations": int(iterations.min().item()),
                "median_iterations": float(iterations.median().item()),
                "maximum_iterations": int(iterations.max().item()),
            }
        )
    return record


def _common_center_fp64(request: SolveRequest) -> torch.Tensor:
    """Return one mass-weighted center used for both sides of a geometry input."""

    if request.x is None or request.y is None:
        raise ValueError("a common coordinate center requires x and y inputs")
    x = request.x.detach().to(dtype=torch.float64)
    y = request.y.detach().to(dtype=torch.float64)
    a = request.a.detach().to(dtype=torch.float64)
    b = request.b.detach().to(dtype=torch.float64)
    source_mass = a.sum(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float64).tiny)
    target_mass = b.sum(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float64).tiny)
    source_center = (x * a.unsqueeze(2)).sum(dim=1) / source_mass
    target_center = (y * b.unsqueeze(2)).sum(dim=1) / target_mass
    return 0.5 * (source_center + target_center)


def _audit_cost_chunk(
    request: SolveRequest,
    *,
    start: int,
    stop: int,
    x64: torch.Tensor | None,
    y64: torch.Tensor | None,
    center: torch.Tensor | None,
) -> torch.Tensor:
    if request.cost is not None:
        cost = request.cost
        if cost.ndim == 2:
            cost = cost.unsqueeze(0).expand(request.a.shape[0], -1, -1)
        return cost[:, start:stop].detach().to(dtype=torch.float64)
    if x64 is None or y64 is None or center is None:
        raise ValueError("geometry audit requires x/y and a common center")
    source = x64[:, start:stop] - center[:, None, :]
    target = y64 - center[:, None, :]
    return request.cost_scale * (
        source[:, :, None, :] - target[:, None, :, :]
    ).square().sum(dim=3)


def audit_solution(
    request: SolveRequest,
    result: SolveResult,
    config: dict[str, Any],
    *,
    row_chunk: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Reconstruct one returned solution with the common FP64 audit validator.

    This function is deliberately outside the timed consumer path.  Geometry
    inputs are converted to FP64 and translated by one mass-weighted center
    shared by source and target.  An explicit cost matrix is authoritative and
    is only converted to FP64; it is never rebuilt from coordinates.
    """

    if row_chunk < 1:
        raise ValueError("row_chunk must be positive")
    if result.f is None or result.g is None:
        if result.plan is None:
            raise ValueError("audit requires dual potentials or a materialized plan")
    batch, n_rows = request.a.shape
    n_cols = request.b.shape[1]
    center = None if request.cost is not None else _common_center_fp64(request)
    x64 = request.x.detach().to(dtype=torch.float64) if request.x is not None else None
    y64 = request.y.detach().to(dtype=torch.float64) if request.y is not None else None
    f64 = result.f.detach().to(dtype=torch.float64) if result.f is not None else None
    g64 = result.g.detach().to(dtype=torch.float64) if result.g is not None else None
    plan64 = result.plan.detach().to(dtype=torch.float64) if result.plan is not None else None
    epsilon = torch.as_tensor(request.epsilon, device=request.a.device, dtype=torch.float64)
    if epsilon.ndim == 0:
        epsilon = epsilon.expand(batch)

    row_mass = torch.empty((batch, n_rows), device=request.a.device, dtype=torch.float64)
    column_mass = torch.zeros((batch, n_cols), device=request.a.device, dtype=torch.float64)
    transport_cost = torch.zeros(batch, device=request.a.device, dtype=torch.float64)
    for start in range(0, n_rows, row_chunk):
        stop = min(start + row_chunk, n_rows)
        cost = _audit_cost_chunk(
            request, start=start, stop=stop, x64=x64, y64=y64, center=center
        )
        if f64 is not None and g64 is not None:
            plan = torch.exp(
                (f64[:, start:stop, None] + g64[:, None, :] - cost)
                / epsilon[:, None, None]
            )
        else:
            plan = plan64[:, start:stop]
        row_mass[:, start:stop] = plan.sum(dim=2)
        column_mass.add_(plan.sum(dim=1))
        transport_cost.add_((plan * cost).sum(dim=(1, 2)))

    a64 = request.a.detach().to(dtype=torch.float64)
    b64 = request.b.detach().to(dtype=torch.float64)
    row_l1 = (row_mass - a64).abs().sum(dim=1)
    column_l1 = (column_mass - b64).abs().sum(dim=1)
    maximum_l1 = torch.maximum(row_l1, column_l1)
    maximum_cpu = maximum_l1.detach().cpu()
    threshold = float(config.get("quality_tolerance", 2e-3))
    finite = bool(torch.isfinite(maximum_l1).all().item())
    iterations = (
        result.iterations_per_problem.detach().cpu().tolist()
        if result.iterations_per_problem is not None else None
    )
    record: dict[str, Any] = {
        "schema": AUDIT_SCHEMA,
        "validator": AUDIT_VALIDATOR,
        "cost_source": "explicit_request_cost" if request.cost is not None
        else "common_centered_geometry",
        "cost_dtype": "float64",
        "center_definition": (
            "none: explicit request.cost is authoritative"
            if center is None else
            "0.5*(a-weighted source barycenter + b-weighted target barycenter); "
            "same center translated both x and y"
        ),
        "center": center.detach().cpu().tolist() if center is not None else None,
        "artifact_indices": request.metadata.get("artifact_indices"),
        "batch": batch,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "epsilon": epsilon.detach().cpu().tolist(),
        "quality_tolerance": threshold,
        "maximum_marginal_l1": float(maximum_cpu.max().item()),
        "median_marginal_l1": float(maximum_cpu.median().item()),
        "maximum_l1_quantiles": {
            key: float(torch.quantile(maximum_cpu, q).item())
            for key, q in (("p50", 0.5), ("p95", 0.95), ("max", 1.0))
        },
        "quality_pass": finite and float(maximum_cpu.max().item()) <= threshold,
        "iterations": iterations,
        "per_instance": {
            "row_l1": row_l1.detach().cpu().tolist(),
            "column_l1": column_l1.detach().cpu().tolist(),
            "maximum_l1": maximum_l1.detach().cpu().tolist(),
            "transport_cost": transport_cost.detach().cpu().tolist(),
        },
        "solution_representation": "potentials" if f64 is not None and g64 is not None else "plan",
        "solution_payload": {
            "source": "direct_solver_return",
            "centered_cost_used_for_solver": False,
            "f_dtype": str(result.f.dtype) if result.f is not None else None,
            "g_dtype": str(result.g.dtype) if result.g is not None else None,
            "plan_dtype": str(result.plan.dtype) if result.plan is not None else None,
            "validator_reconstructs_from": "f/g" if f64 is not None and g64 is not None else "plan",
        },
    }
    payload: dict[str, np.ndarray] = {
        "row_l1": row_l1.detach().cpu().numpy(),
        "column_l1": column_l1.detach().cpu().numpy(),
        "maximum_l1": maximum_l1.detach().cpu().numpy(),
        "transport_cost": transport_cost.detach().cpu().numpy(),
    }
    if center is not None:
        payload["center"] = center.detach().cpu().numpy()
    if result.f is not None:
        payload["f"] = result.f.detach().cpu().numpy()
    if result.g is not None:
        payload["g"] = result.g.detach().cpu().numpy()
    if result.plan is not None:
        payload["plan"] = result.plan.detach().cpu().numpy()
    if result.iterations_per_problem is not None:
        payload["iterations"] = result.iterations_per_problem.detach().cpu().numpy()
    return record, payload


def write_audit_artifact(
    output_dir: Path,
    record: dict[str, Any],
    payload: dict[str, np.ndarray],
) -> Path:
    """Write a JSON descriptor and compressed NPZ payload for one rank."""

    output_dir.mkdir(parents=True, exist_ok=True)
    payload_path = output_dir / "audit_payload.npz"
    np.savez_compressed(payload_path, **payload)
    descriptor = {**record, "payload_file": payload_path.name,
                  "payload_keys": sorted(payload)}
    descriptor_path = output_dir / "audit.json"
    descriptor_path.write_text(json.dumps(descriptor, indent=2, sort_keys=True), encoding="utf-8")
    return descriptor_path
