"""Public result types for generic dense batched entropic OT."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass(frozen=True)
class SquaredEuclideanGeometry:
    """Squared-Euclidean CUDA geometry, with first-order unroll support."""

    x: torch.Tensor
    y: torch.Tensor
    # Optional Cartesian layout: ((source_axis0, source_axis1),
    # (target_axis0, target_axis1)), flattened with axis1 varying fastest.
    # Coordinates are validated during preparation; marginals need not factor.
    grid_shapes: tuple[tuple[int, int], tuple[int, int]] | None = None


@dataclass(frozen=True)
class BatchSolveResult:
    """Result of :func:`drainsinkhorn.batch.solve_batch`.

    ``f`` and ``g`` are always returned.  For a homogeneous tensor input they
    have the input batch shape (a single ``[N, M]`` problem is squeezed back
    to ``[N]``/``[M]``).  For heterogeneous sequence input they are tuples in
    the original problem order.  The requested materialized output is exposed
    as ``output``; status tensors are always dense and ordered by input.
    """

    f: Any
    g: Any
    output: Any
    plan: Any
    transport_cost: Any
    regularized_value: Any
    iterations_per_problem: torch.Tensor
    converged: torch.Tensor
    residual: torch.Tensor
    row_residual: torch.Tensor
    column_residual: torch.Tensor
    active_width_trace: Any  # Launch schedule; a fully local solve has one entry.
    logical_active_width_trace: Any  # Unfinished problems, including local exits.
    active_ids_trace: Any
    backend: Any
    completion: str
    output_kind: str
    heterogeneous: bool
    # Number of host-side convergence check/retirement decisions. This is
    # controller telemetry, not a count of every CUDA synchronization.
    host_synchronizations: int
    execution_details: Any = field(default=None, repr=False, compare=False)
    _autotune_consumer: bool = field(default=False, repr=False, compare=False)
    _cost: Any = field(default=None, repr=False, compare=False)
    _epsilon: Any = field(default=None, repr=False, compare=False)

    @property
    def potentials(self) -> tuple[Any, Any]:
        """Return the two standard dual potentials."""

        return self.f, self.g

    def materialize_plan(self):
        """Explicitly allocate the full plan; geometry never allocates a full C."""
        from ._result_ops import result_output

        return self.plan if self.plan is not None else result_output(self, "plan")

    def apply(self, values, *, normalization=None):
        """Compute P @ values; batched values have shape [B,M] or [B,M,K]."""
        from ._result_ops import apply_result

        return apply_result(self, values, normalization=normalization)

    def compute_transport_cost(self):
        """Compute sum(P*C), streaming geometry without retaining a plan."""
        from ._result_ops import result_output

        return (
            self.transport_cost
            if self.transport_cost is not None
            else result_output(self, "transport_cost")
        )

    def compute_regularized_value(self):
        """Compute sum(P*C) + epsilon*sum(P*(log(P)-1))."""
        from ._result_ops import result_output

        return (
            self.regularized_value
            if self.regularized_value is not None
            else result_output(self, "regularized_value")
        )
