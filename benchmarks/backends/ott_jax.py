"""OTT-JAX 0.6.0 jit(vmap(Sinkhorn)) baseline for independent OT problems."""

from __future__ import annotations

import os
from typing import Any

import torch

from ..core.protocol import SolveRequest, SolveResult


def _epsilon(value: float | torch.Tensor) -> float:
    if not isinstance(value, torch.Tensor):
        return float(value)
    flat = value.detach().reshape(-1)
    if flat.numel() == 0 or not torch.all(flat == flat[0]):
        raise ValueError("OTT-JAX adapter requires one shared epsilon")
    return float(flat[0])


class _OTTJaxAdapter:
    def __init__(self, config: dict[str, Any], device: torch.device):
        # Set before the first JAX import. PyTorch and JAX share the GPU here.
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        import jax

        # JAX's default GPU matmul precision can use TF32.  For nearby MOT17
        # points that changes the squared-Euclidean cost seen by OTT while the
        # shared Torch consumer evaluates full float32 cost.
        jax.config.update("jax_default_matmul_precision", "highest")
        from ott.geometry import geometry, pointcloud
        from ott.problems.linear import linear_problem
        from ott.solvers.linear import sinkhorn

        self.jax = jax
        self.geometry = geometry
        self.pointcloud = pointcloud
        self.linear_problem = linear_problem
        self.sinkhorn = sinkhorn
        self.online_batch_size = config.get("online_batch_size")
        self.device = device
        if device.type == "cuda" and not jax.devices("gpu"):
            raise RuntimeError("OTT-JAX GPU arm requires a CUDA-enabled JAX installation")
        self.compiled: dict[tuple[Any, ...], Any] = {}

    def _compiled_solve(self, request: SolveRequest, epsilon: float) -> Any:
        n_iters = request.iterations or request.max_iterations
        key = (
            request.cost is not None, tuple(request.a.shape), tuple(request.b.shape),
            tuple(request.x.shape) if request.x is not None else None,
            epsilon, request.cost_scale, n_iters, request.iterations,
            request.tolerance, request.check_every, self.online_batch_size,
        )
        if key not in self.compiled:
            solver = self.sinkhorn.Sinkhorn(
                lse_mode=True,
                threshold=float(request.tolerance or 0.0),
                norm_error=1,
                inner_iterations=request.check_every,
                min_iterations=n_iters if request.iterations is not None else 0,
                max_iterations=n_iters,
                implicit_diff=None,
            )
            if request.cost is not None:
                def one(cost: Any, a: Any, b: Any) -> Any:
                    geom = self.geometry.Geometry(
                        cost_matrix=cost, epsilon=epsilon, scale_cost=1.0,
                    )
                    out = solver(self.linear_problem.LinearProblem(geom, a=a, b=b))
                    return out.f, out.g, out.n_iters
            else:
                def one(x: Any, y: Any, a: Any, b: Any) -> Any:
                    geom = self.pointcloud.PointCloud(
                        x, y, epsilon=epsilon,
                        scale_cost=1.0 / request.cost_scale,
                        batch_size=self.online_batch_size,
                    )
                    out = solver(self.linear_problem.LinearProblem(geom, a=a, b=b))
                    return out.f, out.g, out.n_iters
            self.compiled[key] = self.jax.jit(self.jax.vmap(one))
        return self.compiled[key]

    def solve(self, request: SolveRequest) -> SolveResult:
        epsilon = _epsilon(request.epsilon)
        arrays = (
            (request.cost, request.a, request.b)
            if request.cost is not None
            else (request.x, request.y, request.a, request.b)
        )
        if request.cost is not None and request.cost.ndim == 2:
            arrays = (request.cost.unsqueeze(0).expand(request.a.shape[0], -1, -1),
                      request.a, request.b)
        # DLPack avoids an implicit CPU roundtrip on Linux CUDA JAX. The
        # contiguous conversion is needed for shared zero-stride supports.
        inputs = tuple(self.jax.dlpack.from_dlpack(t.contiguous()) for t in arrays)
        f, g, n_iters = self._compiled_solve(request, epsilon)(*inputs)
        f.block_until_ready()
        g.block_until_ready()
        n_iters.block_until_ready()
        return SolveResult(
            f=torch.from_dlpack(f), g=torch.from_dlpack(g),
            iterations_per_problem=torch.from_dlpack(n_iters),
            metadata={
                "backend": "OTT-JAX/jit(vmap(Sinkhorn))",
                "ott_version": __import__("ott").__version__,
                "jax_version": self.jax.__version__,
                "native_stopping": "L1 error checked every inner_iterations",
                "xla_preallocate": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
                "jax_default_matmul_precision": (
                    self.jax.config.jax_default_matmul_precision
                ),
                "online_batch_size": self.online_batch_size,
                "potential_convention": "absorbed marginals: P=exp((f+g-C)/epsilon)",
            },
        )


def create_backend(config: dict[str, Any], *, device: torch.device) -> _OTTJaxAdapter:
    return _OTTJaxAdapter(config, device)
