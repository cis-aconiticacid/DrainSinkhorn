"""Pinned upstream CUDA separable Sinkhorn used by the DD GPU implementation.

This adapter measures the native LogSinkhornGPU image solver on the frozen
local tile-problem pool. It does not run the outer domain-decomposition loop.
"""

from __future__ import annotations

import importlib
import math
from typing import Any

import torch

from ..core.protocol import SolveRequest, SolveResult


DOMAIN_DECOMPOSITION_REPOSITORY = (
    "https://github.com/OTGroupGoe/DomainDecomposition"
)
DOMAIN_DECOMPOSITION_REF = "13f02ea946c6d66ae430be485a9526d6784448fa"
LOGSINKHORN_GPU_REPOSITORY = "https://github.com/OTGroupGoe/LogSinkhornGPU"
LOGSINKHORN_GPU_REF = "58ac43cce9cbbda66381f7c47ab05443edc8049c"


def _shared_epsilon(value: float | torch.Tensor) -> float:
    if not isinstance(value, torch.Tensor):
        return float(value)
    flat = value.detach().reshape(-1)
    if flat.numel() == 0 or not torch.all(flat == flat[0]):
        raise ValueError("LogSinkhornGPU image solver requires one shared epsilon")
    return float(flat[0].item())


def _image_axes(
    coordinates: torch.Tensor,
    *,
    batch: int,
    side: int,
    label: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if coordinates.shape != (batch, side * side, 2):
        raise ValueError(
            f"{label} coordinates must have shape {(batch, side * side, 2)}, "
            f"got {tuple(coordinates.shape)}"
        )
    grid = coordinates.reshape(batch, side, side, 2)
    x_axis = grid[:, :, 0, 0].contiguous()
    y_axis = grid[:, 0, :, 1].contiguous()
    if not torch.equal(
        grid[..., 0], x_axis[:, :, None].expand(batch, side, side)
    ):
        raise ValueError(f"{label} x coordinates are not a separable image grid")
    if not torch.equal(
        grid[..., 1], y_axis[:, None, :].expand(batch, side, side)
    ):
        raise ValueError(f"{label} y coordinates are not a separable image grid")
    return x_axis, y_axis


def _spacing_and_rounding(axis: torch.Tensor) -> tuple[float, float]:
    if axis.ndim != 2 or axis.shape[1] < 2:
        raise ValueError("image grid axes must have at least two points")
    differences = torch.diff(axis, dim=1)
    spacing = differences[0, 0]
    if not torch.allclose(differences, spacing, rtol=1e-4):
        raise ValueError("LogSinkhornGPU requires equispaced image axes")
    if not bool((spacing > 0).item()):
        raise ValueError("image grid axes must be strictly increasing")

    indices = torch.arange(axis.shape[1], dtype=axis.dtype, device=axis.device)
    affine_grid = axis[:, :1] + indices[None, :] * spacing
    max_coordinate_delta = float((axis - affine_grid).abs().max().item())
    return float(spacing.item()), max_coordinate_delta


class _LogSinkhornGPUCudaAdapter:
    def __init__(self, config: dict[str, Any], *, device: torch.device):
        self.device = torch.device(device)
        self.max_error_rel = bool(config.get("max_error_rel", True))
        self._native_module = importlib.import_module("LogSinkhornGPU")
        self._request_cache: SolveRequest | None = None
        self._geometry_cache: dict[str, Any] | None = None

    def _prepare_geometry(self, request: SolveRequest) -> dict[str, Any]:
        if request is self._request_cache and self._geometry_cache is not None:
            return self._geometry_cache

        if request.cost is not None or request.x is None or request.y is None:
            raise ValueError("LogSinkhornGPU image solver requires x/y geometry")
        if request.metadata.get("task") != "domain_decomposition_tile_pool":
            raise ValueError(
                "LogSinkhornGPU CUDA image adapter is limited to frozen DD tile tasks"
            )
        if request.output != "potentials":
            raise ValueError("LogSinkhornGPU adapter requires potential output")
        if request.cost_scale != 1.0:
            raise ValueError("LogSinkhornGPU adapter requires unscaled squared distance")

        batch, n_source = request.a.shape
        if request.b.ndim != 2 or request.b.shape[0] != batch:
            raise ValueError("source and target marginals must share a batch dimension")
        if request.b.shape[1] != n_source:
            raise ValueError("source and target image grids must have the same size")
        side = math.isqrt(n_source)
        if side * side != n_source:
            raise ValueError("LogSinkhornGPU image solver requires square 2D grids")
        if request.x.device != request.a.device or request.y.device != request.a.device:
            raise ValueError("marginals and image coordinates must share a device")
        if request.x.dtype != request.a.dtype or request.y.dtype != request.a.dtype:
            raise ValueError("marginals and image coordinates must share a dtype")
        if request.a.dtype != torch.float32:
            raise ValueError("frozen DD tile tasks use float32 inputs")
        if not request.shared_source:
            raise ValueError("frozen DD tile tasks must declare shared support")

        source_axes = _image_axes(
            request.x, batch=batch, side=side, label="source"
        )
        target_axes = _image_axes(
            request.y, batch=batch, side=side, label="target"
        )
        source_steps = tuple(_spacing_and_rounding(axis) for axis in source_axes)
        target_steps = tuple(_spacing_and_rounding(axis) for axis in target_axes)
        epsilon = _shared_epsilon(request.epsilon)
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")

        geometry = {
            "side": side,
            "source_axes": source_axes,
            "target_axes": target_axes,
            "source_spacing": [item[0] for item in source_steps],
            "target_spacing": [item[0] for item in target_steps],
            "source_coordinate_delta": [item[1] for item in source_steps],
            "target_coordinate_delta": [item[1] for item in target_steps],
            "max_coordinate_delta": max(
                item[1] for item in (*source_steps, *target_steps)
            ),
            "source_mass_total": float(request.a.sum().item()),
            "epsilon": epsilon,
        }
        self._request_cache = request
        self._geometry_cache = geometry
        return geometry

    def _solve_request(self, request: SolveRequest) -> SolveResult:
        geometry = self._prepare_geometry(request)
        if request.iterations is not None or request.tolerance is None:
            raise ValueError(
                "LogSinkhornGPU adapter requires the frozen adaptive stopping contract"
            )
        if request.check_every < 1 or request.max_iterations < 1:
            raise ValueError("check_every and max_iterations must be positive")
        if request.max_iterations % request.check_every:
            raise ValueError(
                "upstream iterate_until_max_error advances in check_every chunks; "
                "max_iterations must be divisible by check_every"
            )

        batch = request.a.shape[0]
        side = geometry["side"]
        solver = self._native_module.LogSinkhornCudaImageOffset(
            request.a.reshape(batch, side, side),
            request.b.reshape(batch, side, side),
            (geometry["source_axes"], geometry["target_axes"]),
            geometry["epsilon"],
            max_error=float(request.tolerance),
            max_error_rel=self.max_error_rel,
            max_iter=int(request.max_iterations),
            inner_iter=int(request.check_every),
        )
        status = solver.iterate_until_max_error()

        # LogSinkhornGPU defaults to muref=mu and nuref=nu. Its native plan is
        # exp((alpha + beta - C) / eps) * mu * nu; absorb those references to
        # meet this harness's exp((f + g - C) / eps) convention.
        epsilon = geometry["epsilon"]
        f = solver.alpha.reshape_as(request.a) + epsilon * request.a.log()
        g = solver.beta.reshape_as(request.b) + epsilon * request.b.log()
        iterations = int(solver.Niter)
        return SolveResult(
            f=f,
            g=g,
            iterations_per_problem=torch.full(
                (batch,), iterations, device=request.a.device, dtype=torch.int64
            ),
            metadata={
                "backend": "LogSinkhornGPU/LogSinkhornCudaImageOffset",
                "backend_repository": LOGSINKHORN_GPU_REPOSITORY,
                "backend_commit": LOGSINKHORN_GPU_REF,
                "backend_version": "0.3.0",
                "domain_decomposition_repository": DOMAIN_DECOMPOSITION_REPOSITORY,
                "domain_decomposition_commit": DOMAIN_DECOMPOSITION_REF,
                "domain_decomposition_callsite": (
                    "lib/DomainDecompositionGPU.py:356"
                ),
                "algorithm_scope": (
                    "native CUDA separable Sinkhorn on the frozen local tile pool; "
                    "does not include the outer domain-decomposition iterations"
                ),
                "native_cuda_solver": True,
                "native_status": status,
                "native_stopping": (
                    "iterate_until_max_error; aggregate batch Y-marginal L1"
                ),
                "native_max_error": float(request.tolerance),
                "native_max_error_rel": self.max_error_rel,
                "native_effective_max_error": (
                    float(request.tolerance)
                    * geometry["source_mass_total"]
                    if self.max_error_rel
                    else float(request.tolerance)
                ),
                "native_source_mass_total": geometry["source_mass_total"],
                "native_max_iterations": int(request.max_iterations),
                "native_inner_iterations": int(request.check_every),
                "native_iterations_per_problem": iterations,
                "native_batch_stop": True,
                "reference_measure": "muref=mu,nuref=nu (upstream defaults)",
                "potential_conversion": (
                    "f=alpha+epsilon*log(a); g=beta+epsilon*log(b)"
                ),
                "grid_shape": [side, side],
                "native_source_spacing": geometry["source_spacing"],
                "native_target_spacing": geometry["target_spacing"],
                "native_source_coordinate_delta_vs_affine_grid": (
                    geometry["source_coordinate_delta"]
                ),
                "native_target_coordinate_delta_vs_affine_grid": (
                    geometry["target_coordinate_delta"]
                ),
                "max_coordinate_delta_vs_affine_grid": (
                    geometry["max_coordinate_delta"]
                ),
            },
        )

    def solve(self, request: SolveRequest) -> SolveResult:
        if self.device.type != "cuda":
            raise ValueError("LogSinkhornGPU CUDA image solver requires a CUDA device")
        if request.a.device.type != "cuda" or request.a.device != self.device:
            raise ValueError(
                f"request must be on the selected CUDA device {self.device}"
            )
        request.validate()
        return self._solve_request(request)


def create_backend(
    config: dict[str, Any], *, device: torch.device
) -> _LogSinkhornGPUCudaAdapter:
    return _LogSinkhornGPUCudaAdapter(config, device=device)
