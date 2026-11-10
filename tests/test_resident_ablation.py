"""A1/A4 compare execution modes without changing the Sinkhorn recurrence."""

import pytest
import torch

from drainsinkhorn import SquaredEuclideanGeometry, solve_batch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _problem(n=16, m=16, shared=False):
    torch.manual_seed(1709)
    batch = 8
    x = torch.randn(1 if shared else batch, n, 3, device="cuda") * .15
    y = torch.randn(1 if shared else batch, m, 3, device="cuda") * .15
    x, y = x.expand(batch, -1, -1), y.expand(batch, -1, -1)
    a = torch.rand(batch, n, device="cuda") + .1
    b = torch.rand(batch, m, device="cuda") + .1
    a, b = a / a.sum(1, keepdim=True), b / b.sum(1, keepdim=True)
    eps = torch.linspace(.01, .2, batch, device="cuda")
    return SquaredEuclideanGeometry(x, y), a, b, eps


@pytest.mark.cuda
@cuda
@pytest.mark.parametrize("n,m,shared", [(16, 16, False), (17, 23, False), (64, 47, True)])
def test_modes_share_updates_and_first_passage(n, m, shared):
    from drainsinkhorn._geometry_triton import materialize_small_cost, prepare_geometry
    from drainsinkhorn._resident_triton import finite_k_resident

    geometry, a, b, eps = _problem(n, m, shared)
    options = dict(tolerance=2e-4, max_iterations=53, check_every=5, diagnostics=False)
    default = solve_batch(geometry, a, b, eps, **options)
    active = solve_batch(geometry, a, b, eps, _route="resident", **options)
    for field in ("f", "g", "iterations_per_problem", "residual", "converged"):
        assert torch.equal(getattr(default, field), getattr(active, field))
    assert default.execution_details["geometry_storage"] == "resident_cost"
    assert "first_passage" not in default.execution_details
    checked = solve_batch(geometry, a, b, eps, _route="resident",
                          _resident_mode="static_checked", _static_steps=53, **options)
    fixed = solve_batch(geometry, a, b, eps, _route="resident",
                        _resident_mode="static_fixed", _static_steps=53, **options)
    assert checked.backend == "triton-resident-static-checked"
    assert fixed.backend == "triton-resident-static-fixed"
    assert bool((checked.iterations_per_problem == 53).all())
    expected_passage = torch.where(active.converged, active.iterations_per_problem, -1)
    assert torch.equal(checked.execution_details["first_passage"], expected_passage)
    assert torch.equal(fixed.execution_details["first_passage"],
                       torch.where(fixed.converged, fixed.iterations_per_problem, -1))
    cost = materialize_small_cost(prepare_geometry(geometry.x, geometry.y)).contiguous()
    ref_f, ref_g = finite_k_resident(cost, a, b, eps, 53)
    for result in (checked, fixed):
        torch.testing.assert_close(result.f, ref_f, atol=2e-5, rtol=3e-4)
        torch.testing.assert_close(result.g, ref_g, atol=2e-5, rtol=3e-4)
    torch.testing.assert_close(checked.f, fixed.f, atol=2e-6, rtol=3e-5)
    torch.testing.assert_close(checked.residual, fixed.residual, atol=2e-6, rtol=3e-4)


@pytest.mark.cuda
@cuda
def test_forced_geometry_and_resident_reject_inapplicable_controls():
    geometry, a, b, eps = _problem()
    options = dict(tolerance=2e-4, max_iterations=100, check_every=5, diagnostics=False)
    resident = solve_batch(geometry, a, b, eps, _route="resident", **options)
    streaming = solve_batch(geometry, a, b, eps, _route="geometry", **options)
    assert streaming.backend == "triton-geometry-non-autograd"
    assert bool(((resident.iterations_per_problem - streaming.iterations_per_problem).abs() <= 5).all())
    torch.testing.assert_close(resident.f, streaming.f, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(resident.g, streaming.g, atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="require the resident route"):
        solve_batch(geometry, a, b, eps, _route="geometry",
                    _resident_mode="static_fixed", _static_steps=5, **options)
    with pytest.raises(ValueError, match="N/M<=64"):
        solve_batch(*_problem(65, 16), _route="resident", **options)
    with pytest.raises(ValueError, match="inference only"):
        solve_batch(geometry, a.requires_grad_(), b, eps, _route="resident", **options)


@pytest.mark.cuda
@cuda
def test_zero_mass_support_matches_reduced_problem():
    geometry, a, b, eps = _problem()
    a[:, -1], b[:, -2:] = 0, 0
    a, b = a / a.sum(1, keepdim=True), b / b.sum(1, keepdim=True)
    options = dict(tolerance=2e-4, max_iterations=101, check_every=5, diagnostics=False)
    full = solve_batch(geometry, a, b, eps, _route="resident", **options)
    reduced = solve_batch(SquaredEuclideanGeometry(geometry.x[:, :-1], geometry.y[:, :-2]),
                          a[:, :-1], b[:, :-2], eps, _route="resident", **options)
    assert bool(torch.isneginf(full.f[:, -1]).all())
    assert bool(torch.isneginf(full.g[:, -2:]).all())
    torch.testing.assert_close(full.materialize_plan()[:, :-1, :-2],
                               reduced.materialize_plan(), atol=3e-5, rtol=1e-3)
    assert bool(torch.isfinite(full.residual).all())


@pytest.mark.parametrize("controls,match", [
    ({"_route": "invalid"}, "_route must"),
    ({"_resident_mode": "invalid"}, "_resident_mode must"),
    ({"_resident_mode": "static_fixed"}, "positive integer"),
    ({"_static_steps": 5}, "does not accept"),
    ({"_route": "resident"}, "require geometry"),
])
def test_invalid_ablation_controls(controls, match):
    with pytest.raises(ValueError, match=match):
        solve_batch(torch.zeros(1, 2, 2), **controls)
