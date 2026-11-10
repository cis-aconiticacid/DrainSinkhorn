"""Unmodified upstream FlashSinkhorn SamplesLoss batched call reference arm."""

from __future__ import annotations

import math
from typing import Any

import torch

from ..core.protocol import SolveRequest, SolveResult


def _epsilon(value: float | torch.Tensor) -> float:
    if not isinstance(value, torch.Tensor):
        return float(value)
    flat = value.detach().reshape(-1)
    if flat.numel() == 0 or not torch.all(flat == flat[0]):
        raise ValueError("upstream FlashSinkhorn requires one shared epsilon")
    return float(flat[0])


class _FlashUpstreamAdapter:
    def __init__(self, config: dict[str, Any]):
        from flash_sinkhorn import SamplesLoss

        self.SamplesLoss = SamplesLoss
        self.autotune = bool(config.get("autotune", True))

    def solve(self, request: SolveRequest) -> SolveResult:
        if request.cost is not None:
            raise ValueError("upstream FlashSinkhorn SamplesLoss requires coordinate input")
        if request.x.device.type != "cuda":
            raise ValueError("upstream FlashSinkhorn SamplesLoss requires CUDA")
        epsilon = _epsilon(request.epsilon)
        n_iters = request.iterations or request.max_iterations
        # Tolerance requests use FlashSinkhorn's released early stop: it compares the potentials
        # every inner_iterations and stops once max |change| < threshold. A potential change of
        # tau * epsilon moves the row marginal by about tau in l1, so threshold = tau * epsilon
        # with the request's check interval mirrors the other methods; the common gate still
        # decides whether the output counts. Fixed-iteration requests keep the stop disabled.
        tolerance_mode = request.iterations is None and request.tolerance is not None
        threshold = float(request.tolerance) * epsilon if tolerance_mode else None
        inner_iterations = int(request.check_every) if tolerance_mode else 10
        loss = self.SamplesLoss(
            loss="sinkhorn", p=2, debias=False, potentials=True,
            backend="symmetric", normalize=False, half_cost=False,
            use_epsilon_scaling=False, eps=epsilon, n_iters=n_iters,
            allow_tf32=False, autotune=self.autotune,
            threshold=threshold, inner_iterations=inner_iterations,
        )
        scale = math.sqrt(request.cost_scale)
        f, g = loss(request.a, request.x * scale, request.b, request.y * scale)
        # Upstream f,g are relative to a⊗b, like GeomLoss SamplesLoss.
        f = f + epsilon * request.a.log()
        g = g + epsilon * request.b.log()
        return SolveResult(
            f=f, g=g,
            metadata={
                "backend": "FlashSinkhorn-upstream/SamplesLoss",
                "native_batch_implementation": "Python loop over problems",
                "native_stopping": (f"max |potential change| < tolerance*epsilon = {threshold:.3e}, "
                                    f"checked every {inner_iterations}; cap {n_iters}")
                                   if tolerance_mode else "fixed n_iters; threshold disabled",
                "native_n_iters": n_iters,
                "iterations_per_problem_available": False,
                "potential_convention": "absorbed marginals: P=exp((f+g-C)/epsilon)",
            },
        )


def create_backend(config: dict[str, Any], *, device: torch.device) -> _FlashUpstreamAdapter:
    del device
    return _FlashUpstreamAdapter(config)
