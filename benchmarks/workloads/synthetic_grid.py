"""Deterministic coordinate OT cells for the benchmark-kernel grid.

Depth regimes are chosen from the input configuration before any solver runs.
The same seed and configuration give every backend the same device inputs.
"""

from __future__ import annotations

import hashlib
from typing import Any

import torch

from benchmarks.core.protocol import SolveRequest, SolveResult
from benchmarks.workloads._artifact import (
    convergence_arguments, plan_statistics, quality_record,
)


def build_request(
    config: dict[str, Any], *, device: torch.device, rank: int, world_size: int
) -> SolveRequest:
    batch = int(config["batch"])
    n = int(config["n"])
    m = int(config.get("m", n))
    dimension = int(config["dimension"])
    seed = int(config["seed"])
    regime = str(config["depth_regime"])
    support = str(config["support"])
    if min(batch, n, m, dimension) < 1:
        raise ValueError("batch, n, m and dimension must be positive")
    if regime not in {"homogeneous", "heterogeneous"}:
        raise ValueError("depth_regime must be homogeneous or heterogeneous")
    if support not in {"independent", "shared_source"}:
        raise ValueError("support must be independent or shared_source")
    if world_size != 1 or rank != 0:
        raise ValueError("synthetic grid cells are single GPU jobs")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    source_count = 1 if support == "shared_source" else batch
    x = torch.randn(source_count, n, dimension, generator=generator)
    y = torch.randn(batch, m, dimension, generator=generator)
    if support == "shared_source":
        x = x.expand(batch, -1, -1)
    if regime == "heterogeneous":
        # The difficulty mix is fixed by batch index, not by measured depth.
        scale = torch.logspace(-0.7, 0.7, batch)
        y = y * scale[:, None, None]
        mass_scale = torch.logspace(-0.8, 0.8, batch)
    else:
        mass_scale = torch.ones(batch)
    a = torch.rand(batch, n, generator=generator).clamp_min_(1e-3)
    b = torch.rand(batch, m, generator=generator).clamp_min_(1e-3)
    a = a.pow(mass_scale[:, None])
    b = b.pow(mass_scale[:, None])
    a = a / a.sum(dim=1, keepdim=True)
    b = b / b.sum(dim=1, keepdim=True)
    digest = hashlib.sha256()
    for tensor in (x, y, a, b):
        digest.update(tensor.contiguous().numpy().tobytes())
    x_device = (
        x[:1].to(device).expand(batch, -1, -1)
        if support == "shared_source" else x.to(device)
    )
    request = SolveRequest(
        a=a.to(device), b=b.to(device), x=x_device, y=y.to(device),
        epsilon=float(config.get("epsilon", 0.1)),
        cost_scale=float(config.get("cost_scale", 1.0 / dimension)),
        shared_source=support == "shared_source",
        metadata={
            "task": "benchmark_kernel_synthetic_grid",
            "seed": seed,
            "input_sha256": digest.hexdigest(),
            "depth_regime": regime,
            "support": support,
            "batch": batch,
            "n": n,
            "m": m,
            "dimension": dimension,
        },
        **convergence_arguments(config),
    )
    request.validate()
    return request


def consume_and_validate(
    request: SolveRequest, result: SolveResult, config: dict[str, Any]
) -> dict[str, Any]:
    stats = plan_statistics(
        request, result, row_chunk=int(config.get("consumer_row_chunk", 64))
    )
    return quality_record(
        request, result, config, stats,
        input_sha256=request.metadata["input_sha256"],
        depth_regime=request.metadata["depth_regime"],
        support=request.metadata["support"],
    )
