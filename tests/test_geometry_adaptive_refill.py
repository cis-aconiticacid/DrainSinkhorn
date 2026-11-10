"""Inference contract for the matrix-free adaptive resident/refill executor."""

import pytest
import torch

pytest.importorskip("triton")

from drainsinkhorn import apply_geometry_transport, solve_batch
from drainsinkhorn._geometry_execution import geometry_adaptive_resident
from drainsinkhorn._geometry_triton import prepare_geometry

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _mixed_jobs(dimension=3):
    """Interleave exact first-check exits with jobs that reach the cap."""
    torch.manual_seed(2209)
    batch, n, m = 9, 80, 72
    x = 0.4 * torch.randn(batch, n, dimension, device="cuda")
    y = 0.4 * torch.randn(batch, m, dimension, device="cuda")
    a = torch.rand(batch, n, device="cuda") + 0.1
    b = torch.rand(batch, m, device="cuda") + 0.1
    a /= a.sum(dim=1, keepdim=True)
    b /= b.sum(dim=1, keepdim=True)
    # Zero-mass support is valid for inference and must not turn verifier
    # reductions into NaNs when the matching potential is -inf.
    a[2, 0] = 0
    b[2, 0] = 0
    a[2] /= a[2].sum()
    b[2] /= b[2].sum()
    epsilon = torch.full((batch,), 0.02, device="cuda")
    for job in (1, 4, 7):
        x[job].zero_()
        y[job].zero_()
        a[job].fill_(1 / n)
        b[job].fill_(1 / m)
        epsilon[job] = 0.2
    values = torch.randn(batch, m, 5, device="cuda")
    return x, y, a, b, epsilon, values


@pytest.mark.parametrize("dimension", [1, 2, 3, 4])
@torch.no_grad()
def test_refill_preserves_original_jobs_and_verifies_each_final_iterate(dimension):
    x, y, a, b, epsilon, values = _mixed_jobs(dimension)
    prepared = prepare_geometry(x, y)
    options = dict(tolerance=1e-5, max_iterations=17, check_every=5)

    one_per_job = geometry_adaptive_resident(
        prepared, a, b, epsilon, workers=None, tile=8, num_warps=4, **options
    )
    refill = geometry_adaptive_resident(
        prepared, a, b, epsilon, workers=2, tile=8, num_warps=4, **options
    )
    public = solve_batch(prepared, a, b, epsilon, completion="active",
                         geometry_execution="streaming", **options)
    routed = solve_batch(
        prepared, a, b, epsilon, completion="active", geometry_execution="autotune", **options
    )
    automatic = solve_batch(prepared, a, b, epsilon, completion="active", **options)
    assert automatic.execution_details["geometry_execution_requested"] == "auto"
    assert automatic.execution_details["geometry_executor"] == routed.backend
    torch.testing.assert_close(automatic.f, routed.f, atol=0, rtol=0)

    assert one_per_job.execution_details is not None
    assert refill.execution_details is not None
    assert set(refill.iterations_per_problem.tolist()) == {5, 17}
    assert torch.equal(refill.iterations_per_problem, one_per_job.iterations_per_problem)
    assert torch.equal(refill.iterations_per_problem, public.iterations_per_problem)
    assert torch.equal(routed.iterations_per_problem, public.iterations_per_problem)
    assert torch.equal(refill.converged, one_per_job.converged)
    assert torch.equal(refill.converged, public.converged)
    assert bool(refill.converged[[1, 4, 7]].all())
    assert not bool(refill.converged[[0, 2, 3, 5, 6, 8]].any())

    for field in ("f", "g", "row_residual", "column_residual", "residual"):
        torch.testing.assert_close(
            getattr(routed, field), getattr(one_per_job, field), atol=3e-4, rtol=3e-3
        )
        torch.testing.assert_close(
            getattr(refill, field), getattr(one_per_job, field), atol=3e-5, rtol=3e-4
        )
        torch.testing.assert_close(
            getattr(refill, field), getattr(public, field), atol=3e-4, rtol=3e-3
        )

    # This calculation uses original coordinates and FP64, independently of
    # the in-kernel release decision and centered preparation.
    cost = (x.double()[:, :, None] - y.double()[:, None, :]).square().sum(dim=-1)
    plan = torch.exp(
        (refill.f.double()[:, :, None] + refill.g.double()[:, None, :] - cost)
        / epsilon.double()[:, None, None]
    )
    row = (plan.sum(dim=2) - a.double()).abs().sum(dim=1)
    column = (plan.sum(dim=1) - b.double()).abs().sum(dim=1)
    torch.testing.assert_close(refill.row_residual.double(), row, atol=3e-5, rtol=3e-3)
    torch.testing.assert_close(refill.column_residual.double(), column, atol=3e-5, rtol=3e-3)
    assert bool((torch.maximum(row, column)[refill.converged] <= 1.1e-5).all())

    with pytest.raises(ValueError, match="positive row mass"):
        apply_geometry_transport(prepared, refill.f, refill.g, epsilon, values, normalization="row")
    # Row normalization has an existing positive-row-mass contract. Test its
    # consumer parity on the other jobs without changing that contract.
    selected = torch.tensor([0, 1, 3, 4, 5, 6, 7, 8], device="cuda")
    selected_geometry = prepare_geometry(x[selected], y[selected])
    consumed = apply_geometry_transport(
        selected_geometry,
        refill.f[selected],
        refill.g[selected],
        epsilon[selected],
        values[selected],
        normalization="row",
    )
    reference = apply_geometry_transport(
        selected_geometry,
        public.f[selected],
        public.g[selected],
        epsilon[selected],
        values[selected],
        normalization="row",
    )
    torch.testing.assert_close(consumed, reference, atol=3e-4, rtol=3e-3)


@pytest.mark.parametrize("dimension", [2, 4])
@torch.no_grad()
def test_resident_interval_preserves_indexed_slots_and_screened_first_update(dimension):
    from drainsinkhorn._geometry_triton import (
        geometry_lse_update_prepared, geometry_resident_steps_prepared,
    )
    x, y, a, b, eps, _ = _mixed_jobs(dimension)
    p = prepare_geometry(x, y, autotune=False)
    ids = torch.tensor([7, 2, 5], device="cuda")
    la, lb = a.log(), b.log()
    f, g = torch.zeros_like(a), torch.zeros_like(b)
    geometry_lse_update_prepared(p, g, la, eps, f, ids)
    expected_f, expected_g = f.clone(), g.clone()
    for step in range(3):
        if step:
            geometry_lse_update_prepared(p, expected_g, la, eps, expected_f, ids)
        geometry_lse_update_prepared(p.swapped(), expected_f, lb, eps, expected_g, ids)
    geometry_resident_steps_prepared(p, f, g, la, lb, eps, 3, ids,
                                     _tile=8, _num_warps=4, _first_f_ready=True)
    torch.testing.assert_close(f, expected_f, atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(g, expected_g, atol=3e-5, rtol=3e-4)


@torch.no_grad()
def test_public_warm_relaxation_and_caller_state_ownership():
    from drainsinkhorn import DrainSinkhorn, DrainSinkhornConfig, SquaredEuclideanGeometry, solve

    torch.manual_seed(2612)
    x = torch.randn(3, 80, 3, device="cuda") * 0.1
    y = torch.randn(3, 72, 3, device="cuda") * 0.1
    cost = SquaredEuclideanGeometry(x, y)
    cold = solve(cost, reg=0.1, tol=1e-5)
    saved = (cold.f.clone(), cold.g.clone())
    solver = DrainSinkhorn(DrainSinkhornConfig(reg=0.1, tol=1e-5, relaxation=1.5))
    warm = solver.solve(cost, initial_potentials=(cold.f, cold.g))
    assert bool(warm.converged.all())
    assert warm.execution_details["choice"] is not None
    for before, after in zip(saved, (cold.f, cold.g)):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    torch.testing.assert_close(
        warm.materialize_plan(), cold.materialize_plan(), atol=1e-6, rtol=1e-3
    )
    with pytest.raises(ValueError, match="fixed-K"):
        solver.prepare(cost)
    with pytest.raises(ValueError, match="adaptive active"):
        solve(cost, iterations=5, relaxation=1.5)
    with pytest.raises(ValueError, match="inference only"):
        with torch.enable_grad():
            solve(SquaredEuclideanGeometry(x.requires_grad_(), y), relaxation=1.5)
