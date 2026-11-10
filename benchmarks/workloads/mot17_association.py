"""Ragged-bucket MOT17 adjacent-frame association OT task."""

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
    a = tensor(arrays["a"][indices], device=device)
    b = tensor(arrays["b"][indices], device=device)
    return SolveRequest(
        x=source,
        y=target,
        a=a,
        b=b,
        epsilon=float(config.get("epsilon", 0.05)),
        output="potentials",
        metadata={
            "task": "mot17_adjacent_frame_association",
            "provenance": provenance,
            "global_instances": int(arrays["source_points"].shape[0]),
            "shard_instances": int(indices.size),
            "artifact_indices": indices.tolist(),
            "bucket_size": int(source.shape[1]),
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
        request, result, row_chunk=int(config.get("consumer_row_chunk", 64))
    )
    return quality_record(request, result, config, statistics)
