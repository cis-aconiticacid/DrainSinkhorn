"""Large independent-coordinate OT between adjacent MOT17 detection windows."""

from __future__ import annotations

from typing import Any

import torch

from ..core.protocol import SolveRequest, SolveResult
from ._artifact import (
    convergence_arguments,
    load_npz,
    plan_statistics,
    quality_record,
    shard_indices,
    tensor,
)


def build_request(
    config: dict[str, Any],
    *,
    device: torch.device,
    rank: int,
    world_size: int,
) -> SolveRequest:
    arrays, provenance = load_npz(config)
    indices = shard_indices(
        arrays["source_points"].shape[0], config, rank=rank, world_size=world_size
    )
    source = tensor(arrays["source_points"][indices], device=device)
    target = tensor(arrays["target_points"][indices], device=device)
    batch, n_rows, _ = source.shape
    n_cols = target.shape[1]
    a = torch.full((batch, n_rows), 1.0 / n_rows, device=device)
    b = torch.full((batch, n_cols), 1.0 / n_cols, device=device)
    return SolveRequest(
        x=source,
        y=target,
        a=a,
        b=b,
        epsilon=float(config.get("epsilon", 0.05)),
        cost_scale=float(config.get("cost_scale", 1.0)),
        output="potentials",
        metadata={
            "task": "mot17_adjacent_detection_windows",
            "provenance": provenance,
            "global_instances": int(arrays["source_points"].shape[0]),
            "shard_instances": int(indices.size),
            "artifact_indices": indices.tolist(),
            "multi_gpu_mode": config.get("multi_gpu_mode", "fixed_work_shard"),
        },
        **convergence_arguments(config),
    )


def consume_and_validate(
    request: SolveRequest,
    result: SolveResult,
    config: dict[str, Any],
) -> dict[str, Any]:
    statistics = plan_statistics(
        request,
        result,
        row_chunk=int(config.get("consumer_row_chunk", 128)),
        barycentric_values=request.y,
    )
    displacement = torch.linalg.vector_norm(
        statistics["barycentric"] - request.x, dim=2
    ).mean()
    return quality_record(
        request,
        result,
        config,
        statistics,
        mean_barycentric_feature_displacement=float(displacement.item()),
    )
