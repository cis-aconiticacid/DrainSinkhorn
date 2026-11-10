"""Shared-support pool derived from official domain-decomposition histograms."""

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
    indices = shard_indices(arrays["a"].shape[0], config, rank=rank, world_size=world_size)
    a = tensor(arrays["a"][indices], device=device)
    b = tensor(arrays["b"][indices], device=device)
    support = tensor(arrays["support_points"], device=device)
    x = support.unsqueeze(0).expand(indices.size, -1, -1)
    y = support.unsqueeze(0).expand(indices.size, -1, -1)
    return SolveRequest(
        x=x,
        y=y,
        a=a,
        b=b,
        epsilon=float(config.get("epsilon", 0.01)),
        shared_source=True,
        output="potentials",
        metadata={
            "task": "domain_decomposition_tile_pool",
            "provenance": provenance,
            "global_instances": int(arrays["a"].shape[0]),
            "shard_instances": int(indices.size),
            "artifact_indices": indices.tolist(),
            "shared_support_storage": True,
            "shared_source_hint": True,
            "shared_cost_semantics": "C_ij=||support_i-support_j||^2",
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
