"""Native POT 0.9.6.post1 batched log-Sinkhorn adapter."""

from __future__ import annotations

import math
from typing import Any

import torch

from ..core.protocol import SolveRequest, SolveResult


def _shared_epsilon(value: float | torch.Tensor) -> float:
    if not isinstance(value, torch.Tensor):
        return float(value)
    flat = value.detach().reshape(-1)
    if flat.numel() == 0 or not torch.all(flat == flat[0]):
        raise ValueError("POT batched Sinkhorn requires one shared epsilon")
    return float(flat[0])


class _POTNativeAdapter:
    def __init__(self, config: dict[str, Any]):
        import ot

        self.ot = ot
        self.method = str(config.get("method", "log_sinkhorn"))
        if self.method != "log_sinkhorn":
            raise ValueError("the benchmark POT arm is pinned to method='log_sinkhorn'")

    def solve(self, request: SolveRequest) -> SolveResult:
        epsilon = _shared_epsilon(request.epsilon)
        if request.cost is None:
            cost = self.ot.batch.dist_batch(
                request.x, request.y, metric="sqeuclidean"
            )
            if request.cost_scale != 1.0:
                cost = cost * request.cost_scale
        else:
            cost = request.cost
            if cost.ndim == 2:
                cost = cost.unsqueeze(0).expand(request.a.shape[0], -1, -1)

        if request.iterations is None:
            max_iterations = request.max_iterations
            # POT stops on the row-marginal L2 norm, while the benchmark
            # contract is a per-problem L1 residual.  Cauchy-Schwarz gives
            # ||r||_1 <= sqrt(n) ||r||_2, so map the requested L1 tolerance to
            # a native tolerance that cannot stop before the common gate.
            tolerance = float(request.tolerance) / math.sqrt(request.a.shape[1])
        else:
            max_iterations = request.iterations
            tolerance = 0.0

        solved = self.ot.batch.solve_batch(
            M=cost,
            reg=epsilon,
            a=request.a,
            b=request.b,
            max_iter=max_iterations,
            tol=tolerance,
            solver=self.method,
            reg_type="entropy",
            grad="detach",
        )
        log_u, log_v = solved.potentials
        iterations = int(solved.log["n_iter"]) + 1
        batch = int(request.a.shape[0])
        return SolveResult(
            f=epsilon * log_u,
            g=epsilon * log_v,
            plan=solved.plan,
            transport_cost=solved.value_linear,
            regularized_value=solved.value,
            iterations_per_problem=torch.full(
                (batch,), iterations, device=request.a.device, dtype=torch.int64
            ),
            metadata={
                "backend": "POT/ot.batch.solve_batch",
                "method": self.method,
                "native_l2_tolerance": tolerance,
                "native_plan_materialized": True,
                "global_batch_stop": request.iterations is None,
                "potential_convention": (
                    "absorbed marginals: P=exp((f+g-C)/epsilon)"
                ),
            },
        )


def create_backend(config: dict[str, Any], *, device: torch.device) -> _POTNativeAdapter:
    del device
    return _POTNativeAdapter(config)
