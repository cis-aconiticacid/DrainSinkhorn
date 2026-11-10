import pytest
import torch
from drainsinkhorn import (
    SquaredEuclideanGeometry,
    prepare_geometry_solve,
    solve,
    DrainSinkhorn,
    DrainSinkhornConfig,
)
from drainsinkhorn._geometry_triton import prepare_geometry

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")]
pytest.importorskip("cuda.bindings")


@pytest.mark.parametrize("single,cap,check", [(False, 37, 5), (True, 11, 4)])
def test_conditional_replay_changed_inputs_and_owned_results(single, cap, check):
    tolerance = None if single else 1e-5
    torch.manual_seed(431)
    shape = () if single else (3,)
    geometry = SquaredEuclideanGeometry(
        torch.randn(*shape, 33, 3, device="cuda") * 0.2,
        torch.randn(*shape, 47, 3, device="cuda") * 0.2,
    )
    plan = DrainSinkhorn(
        DrainSinkhornConfig(iterations=None, max_iter=cap, check_every=check, reg=0.08, tol=tolerance)
    ).prepare(geometry)
    previous = []
    for eps in (0.08, 0.4, 0.015, None):
        a = torch.rand(*shape, 33, device="cuda")
        b = torch.rand(*shape, 47, device="cuda")
        a[..., 0] = 0
        b[..., 1] = 0
        a = a / a.sum(-1, keepdim=True)
        b = b / b.sum(-1, keepdim=True)
        result = plan(a, b, reg=eps)
        ref = solve(
            geometry,
            a,
            b,
            reg=0.08 if eps is None else eps,
            iterations=None,
            max_iter=cap,
            check_every=check,
            tol=tolerance,
        )
        for field in (
            "f",
            "g",
            "residual",
            "row_residual",
            "column_residual",
            "iterations_per_problem",
            "converged",
        ):
            torch.testing.assert_close(
                getattr(result, field), getattr(ref, field), atol=3e-5, rtol=3e-4
            )
        torch.testing.assert_close(
            result.compute_transport_cost(), ref.compute_transport_cost(), atol=3e-5, rtol=3e-4
        )
        assert result.completion == "masked"
        assert result.host_synchronizations == 0
        previous.append((result, result.f.clone(), result.compute_transport_cost().clone()))
    for result, f, cost in previous:
        torch.testing.assert_close(result.f, f)
        torch.testing.assert_close(result.compute_transport_cost(), cost)
    # Omitted values restore construction-time inputs after all the changes.
    expected = solve(geometry, reg=0.08, max_iter=cap, check_every=check, tol=tolerance)
    restored = plan()
    torch.testing.assert_close(restored.f, expected.f, atol=3e-5, rtol=3e-4)
    plan.close()


def test_fixed_plan_survives_shared_boundary_refactor():
    geometry = SquaredEuclideanGeometry(
        torch.randn(17, 3, device="cuda"), torch.randn(19, 3, device="cuda")
    )
    plan = prepare_geometry_solve(geometry, iterations=3)
    torch.testing.assert_close(plan().f, solve(geometry, iterations=3).f)


@pytest.mark.parametrize("iterations", [3, None])
def test_prepared_graph_plan_preserves_shared_coordinate_storage(iterations):
    torch.manual_seed(917)
    x = torch.randn(1, 27, 3, device="cuda")
    y = torch.randn(1, 31, 3, device="cuda")
    geometry = prepare_geometry(x.expand(4, -1, -1), y.expand(4, -1, -1), shared_source=True)
    plan = prepare_geometry_solve(geometry, iterations=iterations, max_iter=8, check_every=2)
    for value in (
        plan.prepared.x,
        plan.prepared.y,
        plan.prepared.x_squared,
        plan.prepared.y_squared,
    ):
        assert value.stride(0) == 0
        assert value.untyped_storage().nbytes() == value[0].numel() * value.element_size()
    result = plan()
    expected = solve(geometry, iterations=iterations, max_iter=8, check_every=2)
    torch.testing.assert_close(result.f, expected.f, atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(result.g, expected.g, atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(
        result.compute_transport_cost(), expected.compute_transport_cost(), atol=3e-5, rtol=3e-4
    )
    if iterations is None:
        plan.close()
