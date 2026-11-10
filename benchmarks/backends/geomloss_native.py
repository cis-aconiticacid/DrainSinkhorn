"""GeomLoss 0.3.1 native batched OT and SamplesLoss adapters."""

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
        raise ValueError("GeomLoss adapter requires one shared epsilon")
    return float(flat[0])


def _cost(request: SolveRequest) -> torch.Tensor:
    if request.cost is not None:
        return (
            request.cost.unsqueeze(0).expand(request.a.shape[0], -1, -1)
            if request.cost.ndim == 2
            else request.cost
        )
    x, y = request.x, request.y
    return request.cost_scale * (
        x.square().sum(dim=2, keepdim=True)
        + y.square().sum(dim=2).unsqueeze(1)
        - 2.0 * torch.bmm(x, y.transpose(1, 2))
    )


def _case_key(request: SolveRequest) -> str:
    """Identify a prepared workload without depending on its shard batch size."""
    task = request.metadata.get("task")
    if not isinstance(task, str) or not task:
        raise ValueError("GeomLoss per-case configuration requires request.metadata['task']")
    return f"{task}:{request.a.shape[1]}x{request.b.shape[1]}"


class _GeomLossAdapter:
    def __init__(self, config: dict[str, Any]):
        import geomloss
        from geomloss import ot

        self.geomloss = geomloss
        self.ot = ot
        self.mode = str(config.get("mode", "ot_batch"))
        self.samples_backend = str(config.get("samples_backend", "tensorized"))
        self.scaling = float(config.get("scaling", 0.999))
        self.max_iter_override = config.get("max_iter")
        self.max_iter_by_case = config.get("max_iter_by_case")
        if self.max_iter_by_case is not None:
            if self.mode != "ot_batch":
                raise ValueError("max_iter_by_case applies only to ot_batch")
            if not isinstance(self.max_iter_by_case, dict) or not self.max_iter_by_case:
                raise ValueError("max_iter_by_case must be a nonempty object")
            if any(not isinstance(key, str) or not isinstance(value, int)
                   or isinstance(value, bool) or value < 1
                   for key, value in self.max_iter_by_case.items()):
                raise ValueError("max_iter_by_case requires string keys and positive steps")
        if self.mode not in {"ot_batch", "samples_loss"}:
            raise ValueError("GeomLoss mode must be 'ot_batch' or 'samples_loss'")
        if self.samples_backend not in {"tensorized", "online"}:
            raise ValueError("SamplesLoss backend must be 'tensorized' or 'online'")

    def solve(self, request: SolveRequest) -> SolveResult:
        epsilon = _epsilon(request.epsilon)
        case_key = _case_key(request) if self.max_iter_by_case is not None else None
        if case_key is not None and case_key not in self.max_iter_by_case:
            raise ValueError(f"no GeomLoss native max_iter for case {case_key}")
        max_iter = int(
            self.max_iter_by_case[case_key] if case_key is not None
            else self.max_iter_override or request.iterations or request.max_iterations
        )
        if self.mode == "ot_batch":
            # GeomLoss 0.3.1 rejects tol!=None: its max_iter drives an
            # epsilon-annealing schedule rather than a marginal-residual stop.
            solved = self.ot.solve_batch(
                _cost(request), reg=epsilon, a=request.a, b=request.b,
                max_iter=max_iter,
            )
            f, g = solved.potential_a, solved.potential_b
            backend = "GeomLoss/ot.solve_batch"
        else:
            if request.cost is not None:
                raise ValueError("GeomLoss SamplesLoss requires coordinate input")
            # SamplesLoss p=2 uses ||x-y||^2/2 and blur^2=epsilon.
            coordinate_scale = math.sqrt(2.0 * request.cost_scale)
            criterion = self.geomloss.SamplesLoss(
                loss="sinkhorn", p=2, blur=math.sqrt(epsilon),
                debias=False, potentials=True, backend=self.samples_backend,
                scaling=self.scaling,
            )
            f, g = criterion(
                request.a, request.x * coordinate_scale,
                request.b, request.y * coordinate_scale,
            )
            backend = f"GeomLoss/SamplesLoss/{self.samples_backend}"

        # Both GeomLoss interfaces return potentials for density with respect
        # to a⊗b. The shared consumer expects a plan with no explicit a*b factor.
        f = f + epsilon * request.a.log()
        g = g + epsilon * request.b.log()
        return SolveResult(
            f=f, g=g,
            metadata={
                "backend": backend,
                "version": self.geomloss.__version__,
                "native_max_iter": max_iter if self.mode == "ot_batch" else None,
                "native_case_key": case_key,
                "native_stopping": (
                    "epsilon annealing; tol unsupported in 0.3.1"
                    if self.mode == "ot_batch"
                    else (
                        f"epsilon annealing; scaling={self.scaling}; "
                        "no exposed cap or residual stop"
                    )
                ),
                "iterations_per_problem_available": False,
                "potential_convention": "absorbed marginals: P=exp((f+g-C)/epsilon)",
            },
        )


def create_backend(config: dict[str, Any], *, device: torch.device) -> _GeomLossAdapter:
    del device
    return _GeomLossAdapter(config)
