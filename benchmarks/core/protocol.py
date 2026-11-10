"""Backend-neutral contracts used by task scripts and solver adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import torch


@dataclass(frozen=True)
class SolveRequest:
    """One shard of a batched entropic-OT task.

    A task supplies either dense ``cost`` or coordinate ``x``/``y`` input.
    Backend-specific policy does not belong in this object.
    """

    a: torch.Tensor
    b: torch.Tensor
    epsilon: float | torch.Tensor
    cost: torch.Tensor | None = None
    x: torch.Tensor | None = None
    y: torch.Tensor | None = None
    cost_scale: float = 1.0
    shared_source: bool = False
    iterations: int | None = None
    tolerance: float | None = None
    max_iterations: int = 1000
    check_every: int = 10
    output: Literal["potentials", "plan", "transport_cost", "regularized_value"] = (
        "potentials"
    )
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        dense = self.cost is not None
        geometry = self.x is not None or self.y is not None
        if dense == geometry:
            raise ValueError("provide exactly one of dense cost or coordinate x/y input")
        if geometry and (self.x is None or self.y is None):
            raise ValueError("coordinate input requires both x and y")
        if self.shared_source and not geometry:
            raise ValueError("shared_source applies only to coordinate input")
        if self.iterations is None and self.tolerance is None:
            raise ValueError("provide fixed iterations or a convergence tolerance")


@dataclass
class SolveResult:
    """Canonical result shared by every backend.

    Potentials absorb the marginals, so a dense plan is reconstructed as
    ``exp((f[:, :, None] + g[:, None, :] - C) / epsilon)``.
    """

    f: torch.Tensor | None = None
    g: torch.Tensor | None = None
    plan: torch.Tensor | None = None
    transport_cost: torch.Tensor | None = None
    regularized_value: torch.Tensor | None = None
    iterations_per_problem: torch.Tensor | None = None
    residual: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class SolverBackend(Protocol):
    """The only solver surface visible to a task script."""

    def solve(self, request: SolveRequest) -> SolveResult: ...


class TaskPlugin(Protocol):
    """Required interface for each benchmark task module."""

    def build_request(
        self,
        config: dict[str, Any],
        *,
        device: torch.device,
        rank: int,
        world_size: int,
    ) -> SolveRequest: ...

    def consume_and_validate(
        self,
        request: SolveRequest,
        result: SolveResult,
        config: dict[str, Any],
    ) -> dict[str, Any]: ...
