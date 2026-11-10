"""Public-entry correctness checks for fused Cartesian Sinkhorn (CUDA only)."""

import pytest
import torch

from drainsinkhorn import SquaredEuclideanGeometry, prepare_geometry, solve

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def inputs(xs=(4, 4), ys=(4, 4), zero_mass=False):
    torch.manual_seed(42)
    def points(shape, offset):
        axes = [torch.linspace(-0.4, 0.7, s, device="cuda") ** 3 + offset for s in shape]
        return torch.cartesian_prod(*axes)[None].expand(3, -1, -1)
    x, y = points(xs, 0.), points(ys, 0.03)
    a, b = torch.rand(3, x.shape[1], device="cuda"), torch.rand(3, y.shape[1], device="cuda")
    if zero_mass:
        # Entire axis slices test all-minus-infinity intermediate reductions.
        a[:, :xs[1]] = 0
        b[:, :ys[1]] = 0
    a, b = a / a.sum(1, keepdim=True), b / b.sum(1, keepdim=True)
    return SquaredEuclideanGeometry(x, y, (xs, ys)), a, b


@pytest.mark.parametrize("xs,ys,zero", [((4, 4), (4, 4), False),
    ((8, 8), (8, 8), True), ((16, 16), (16, 16), False),
    ((3, 4), (5, 2), True), ((1, 4), (3, 1), False)])
@pytest.mark.parametrize("k", [0, 25])
def test_fixed_matches_fp64_dense(xs, ys, zero, k):
    geometry, a, b = inputs(xs, ys, zero)
    eps = torch.tensor([0.015, 0.04, 0.1], device="cuda")
    result = solve(geometry, a, b, reg=eps, iterations=k, geometry_execution="separable")
    x, y = result._cost.x.double(), result._cost.y.double()
    c = ((x[:, :, None] - y[:, None]) ** 2).sum(-1)
    f, g = torch.zeros_like(a, dtype=torch.float64), torch.zeros_like(b, dtype=torch.float64)
    e = eps.double()[:, None]
    for _ in range(k):
        f = e * (a.double().log() - torch.logsumexp((g[:, None] - c) / e[:, :, None], 2))
        g = e * (b.double().log() - torch.logsumexp((f[:, :, None] - c) / e[:, :, None], 1))
    torch.testing.assert_close(result.f.double(), f, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(result.g.double(), g, atol=2e-6, rtol=2e-5)
    actual = torch.exp((result.f.double()[:, :, None] + result.g.double()[:, None] - c) / e[:, :, None])
    row = (actual.sum(2) - a.double()).abs().sum(1)
    col = (actual.sum(1) - b.double()).abs().sum(1)
    torch.testing.assert_close(result.row_residual.double(), row, atol=3e-6, rtol=2e-5)
    torch.testing.assert_close(result.column_residual.double(), col, atol=3e-6, rtol=2e-5)
    assert result.backend == "triton-separable-resident"
    assert result.iterations_per_problem.tolist() == [k] * 3


def test_adaptive_prepared_and_consumer():
    geometry, a, b = inputs((8, 8), (8, 8), True)
    prepared = prepare_geometry(geometry.x, geometry.y, grid_shapes=geometry.grid_shapes)
    result = solve(prepared, a, b, reg=0.03, tol=2e-4, max_iter=503, check_every=7,
                   geometry_execution="separable", diagnostics=True, output="plan")
    assert result.converged.all()
    assert (result.iterations_per_problem % 7 == 0).all()
    assert result.logical_active_width_trace[-1] == 0
    assert result.active_width_trace == (3,)
    assert ((result.plan.sum(2) - a).abs().sum(1) < 2.1e-4).all()
    assert ((result.plan.sum(1) - b).abs().sum(1) < 2.1e-4).all()
    v = torch.randn(3, 64, 2, device="cuda")
    torch.testing.assert_close(result.apply(v), result.plan @ v, atol=2e-6, rtol=2e-4)


def test_structure_and_gradient_boundaries():
    geometry, a, b = inputs()
    broken = geometry.x.clone()
    broken[0, 1, 0] += 0.01
    with pytest.raises(ValueError, match="Cartesian"):
        solve(SquaredEuclideanGeometry(broken, geometry.y, geometry.grid_shapes), a, b,
              geometry_execution="separable")
    with pytest.raises(ValueError, match="grid_shapes"):
        solve(SquaredEuclideanGeometry(geometry.x, geometry.y), a, b, geometry_execution="separable")
    with pytest.raises(ValueError, match="inference"):
        solve(geometry, a.requires_grad_(), b, iterations=2, geometry_execution="separable")
    result = solve(geometry, a, b, iterations=2, grad="detach", geometry_execution="separable")
    assert result.backend == "triton-separable-resident"


def test_sequence_preserves_cartesian_structure():
    jobs = []
    for shape in [(2, 4), (4, 2)]:
        geometry, _, _ = inputs(shape, shape)
        jobs.append(SquaredEuclideanGeometry(geometry.x[0], geometry.y[0], geometry.grid_shapes))
    grouped = solve(jobs, iterations=5, geometry_execution="separable")
    for i, job in enumerate(jobs):
        single = solve(job, iterations=5, geometry_execution="separable")
        torch.testing.assert_close(grouped.f[i], single.f)
        torch.testing.assert_close(grouped.g[i], single.g)
