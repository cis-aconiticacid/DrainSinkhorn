"""Small weighted OT checks against an independent double-precision reference."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest
import torch

from benchmarks.core.protocol import SolveRequest
from benchmarks.workloads._artifact import plan_statistics


def _request() -> SolveRequest:
    x = torch.tensor(
        [[[0.0, 0.1], [0.7, 0.4], [1.0, 0.9]],
         [[0.2, 0.0], [0.5, 0.8], [0.9, 0.3]]], dtype=torch.float32,
    )
    y = torch.tensor(
        [[[0.1, 0.3], [0.8, 0.7]],
         [[0.0, 0.6], [1.0, 0.1]]], dtype=torch.float32,
    )
    return SolveRequest(
        a=torch.tensor([[0.2, 0.3, 0.5], [0.45, 0.1, 0.45]]),
        b=torch.tensor([[0.65, 0.35], [0.3, 0.7]]),
        x=x, y=y, cost_scale=1.3, epsilon=0.35,
        tolerance=1e-5, max_iterations=500, check_every=5,
    )


def _reference(request: SolveRequest) -> torch.Tensor:
    x, y = request.x.double(), request.y.double()
    cost = request.cost_scale * torch.cdist(x, y).square()
    a, b = request.a.double(), request.b.double()
    f, g = torch.zeros_like(a), torch.zeros_like(b)
    for _ in range(500):
        f = request.epsilon * a.log() - request.epsilon * torch.logsumexp(
            (g[:, None, :] - cost) / request.epsilon, dim=2,
        )
        g = request.epsilon * b.log() - request.epsilon * torch.logsumexp(
            (f[:, :, None] - cost) / request.epsilon, dim=1,
        )
    return torch.exp((f[:, :, None] + g[:, None, :] - cost) / request.epsilon)


def _assert_math(request: SolveRequest, result: object) -> None:
    stats = plan_statistics(request, result, row_chunk=2)
    assert float(stats["maximum_l1"].max()) < 2e-3
    cost = request.cost_scale * torch.cdist(request.x, request.y).square()
    epsilon = float(request.epsilon)
    plan = torch.exp((result.f[:, :, None] + result.g[:, None, :] - cost) / epsilon)
    torch.testing.assert_close(plan.double(), _reference(request), atol=2e-3, rtol=0)


@pytest.mark.skipif(importlib.util.find_spec("geomloss") is None, reason="GeomLoss optional")
@pytest.mark.parametrize("mode", ["ot_batch", "samples_loss"])
def test_geomloss_weighted_objective_and_potentials(mode: str) -> None:
    from benchmarks.backends.geomloss_native import create_backend

    request = _request()
    backend = create_backend(
        {"mode": mode, "samples_backend": "tensorized"}, device=torch.device("cpu")
    )
    _assert_math(request, backend.solve(request))


@pytest.mark.skipif(importlib.util.find_spec("geomloss") is None, reason="GeomLoss optional")
@pytest.mark.skipif(importlib.util.find_spec("pykeops") is None, reason="PyKeOps optional")
def test_geomloss_samples_loss_online_cpu() -> None:
    from benchmarks.backends.geomloss_native import create_backend

    request = _request()
    backend = create_backend(
        {"mode": "samples_loss", "samples_backend": "online"},
        device=torch.device("cpu"),
    )
    _assert_math(request, backend.solve(request))


@pytest.mark.skipif(importlib.util.find_spec("ott") is None, reason="OTT-JAX optional")
def test_ott_jit_vmap_weighted_objective_and_potentials() -> None:
    from benchmarks.backends.ott_jax import create_backend

    request = _request()
    backend = create_backend({}, device=torch.device("cpu"))
    result = backend.solve(request)
    _assert_math(request, result)
    assert result.iterations_per_problem.shape == (2,)


@pytest.mark.skipif(importlib.util.find_spec("ott") is None, reason="OTT-JAX optional")
@pytest.mark.skipif(not torch.cuda.is_available() or sys.platform == "win32", reason="Linux CUDA")
def test_ott_jit_vmap_cuda_dlpack_smoke() -> None:
    from benchmarks.backends.ott_jax import create_backend

    request = _request()
    request = SolveRequest(
        **{**request.__dict__,
           "a": request.a.cuda(), "b": request.b.cuda(),
           "x": request.x.cuda(), "y": request.y.cuda()}
    )
    backend = create_backend({}, device=torch.device("cuda"))
    result = backend.solve(request)
    _assert_math(request, result)
    assert result.f.device.type == "cuda"
    assert result.g.device.type == "cuda"

    # Nearby four-dimensional detections exposed a TF32 cost mismatch that
    # the widely separated toy points above could not reveal.
    rng = np.random.default_rng(7)
    center = np.array([0.65, 0.08, -1.7, -1.1], dtype=np.float32)
    source_cpu = center + rng.normal(0, 0.1, (64, 4)).astype(np.float32)
    target_cpu = source_cpu + rng.normal(0, 0.001, (64, 4)).astype(np.float32)
    source = torch.from_numpy(source_cpu).cuda()
    target = torch.from_numpy(target_cpu).cuda()
    geometry = backend.pointcloud.PointCloud(
        backend.jax.dlpack.from_dlpack(source),
        backend.jax.dlpack.from_dlpack(target),
        epsilon=0.05, scale_cost=1.0,
    )
    native_cost = torch.from_dlpack(geometry.cost_matrix)
    reference_cost = torch.cdist(source.double(), target.double()).square().float()
    torch.testing.assert_close(native_cost, reference_cost, atol=2e-5, rtol=0)


@pytest.mark.skipif(importlib.util.find_spec("flash_sinkhorn") is None, reason="Flash optional")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Flash requires CUDA")
@pytest.mark.skipif(sys.platform == "win32", reason="local Windows Triton lacks libcuda linker")
def test_flash_upstream_batched_potentials_cuda() -> None:
    from benchmarks.backends.flashsinkhorn_upstream import create_backend

    request = _request()
    request = SolveRequest(
        **{**request.__dict__,
           "a": request.a.cuda(), "b": request.b.cuda(),
           "x": request.x.cuda(), "y": request.y.cuda()}
    )
    backend = create_backend({"autotune": False}, device=torch.device("cuda"))
    _assert_math(request, backend.solve(request))


@pytest.mark.skipif(importlib.util.find_spec("geomloss") is None, reason="GeomLoss optional")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_geomloss_ot_batch_cuda_smoke() -> None:
    from benchmarks.backends.geomloss_native import create_backend

    request = _request()
    request = SolveRequest(
        **{**request.__dict__,
           "a": request.a.cuda(), "b": request.b.cuda(),
           "x": request.x.cuda(), "y": request.y.cuda()}
    )
    backend = create_backend({"mode": "ot_batch"}, device=torch.device("cuda"))
    _assert_math(request, backend.solve(request))


@pytest.mark.skipif(importlib.util.find_spec("geomloss") is None, reason="GeomLoss optional")
@pytest.mark.skipif(importlib.util.find_spec("pykeops") is None, reason="PyKeOps optional")
@pytest.mark.skipif(not torch.cuda.is_available() or sys.platform == "win32", reason="Linux CUDA")
def test_geomloss_samples_loss_online_cuda_smoke() -> None:
    import pykeops

    if not pykeops.config.gpu_available:
        pytest.skip("PyKeOps CUDA compiler/runtime unavailable")
    from benchmarks.backends.geomloss_native import create_backend

    request = _request()
    request = SolveRequest(
        **{**request.__dict__,
           "a": request.a.cuda(), "b": request.b.cuda(),
           "x": request.x.cuda(), "y": request.y.cuda()}
    )
    backend = create_backend(
        {"mode": "samples_loss", "samples_backend": "online"},
        device=torch.device("cuda"),
    )
    _assert_math(request, backend.solve(request))
