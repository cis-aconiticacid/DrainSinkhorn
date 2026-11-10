import pytest
import torch

from drainsinkhorn import SquaredEuclideanGeometry, solve

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("steps", [0, 1, 4, None])
@pytest.mark.parametrize("layout", ["shape_grouped", "padded", "ragged"])
def test_geometry_sequence_matches_individual_first_steps_and_consumers(steps, layout):
    torch.manual_seed(8631)
    costs = [
        SquaredEuclideanGeometry(
            torch.randn(n, 3, device="cuda") * 0.2, torch.randn(m, 3, device="cuda") * 0.2
        )
        for n, m in [(17, 23), (35, 19), (17, 23)]
    ]
    eps = torch.tensor([0.1, 0.2, 0.3], device="cuda")
    common = dict(iterations=steps, tol=1e-5, max_iter=300)
    result = solve(costs, reg=eps, specialization=layout, **common)
    plans = result.materialize_plan()
    scalars = result.compute_transport_cost()
    values = [torch.randn(c.y.shape[0], 4, device="cuda") for c in costs]
    consumed = result.apply(values, normalization="row")
    cached = solve(costs, reg=eps, specialization=layout, output="transport_cost", **common)
    for i, c in enumerate(costs):
        ref = solve(c, reg=eps[i], **common)
        # Raw potentials already agree: artificial supports were excluded
        # from g0, not hidden later by a gauge-alignment tolerance.
        torch.testing.assert_close(result.f[i], ref.f, atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(result.g[i], ref.g, atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(plans[i], ref.materialize_plan(), atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(scalars[i], ref.compute_transport_cost(), atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(cached.output[i], scalars[i], atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(
            consumed[i], ref.apply(values[i], normalization="row"), atol=2e-5, rtol=2e-4
        )


def test_geometry_grouping_preserves_shared_coordinate_gradients():
    x = (torch.randn(13, 3, device="cuda") * 0.1).requires_grad_()
    y = (torch.randn(17, 3, device="cuda") * 0.1).requires_grad_()
    c = SquaredEuclideanGeometry(x, y)
    grouped = solve([c, c], iterations=4, grad="unroll", history_policy="full")
    for support in ("x", "y", "x_squared", "y_squared"):
        left, right = (getattr(p, support) for p in grouped._cost)
        assert left.data_ptr() == right.data_ptr()
        assert left.stride(0) == right.stride(0) == 0
    gradients = torch.autograd.grad(sum(grouped.compute_transport_cost()), (x, y))
    reference = solve(c, iterations=4, grad="unroll", history_policy="full")
    expected = torch.autograd.grad(2 * reference.compute_transport_cost(), (x, y))
    for actual, ref in zip(gradients, expected):
        torch.testing.assert_close(actual, ref, atol=2e-5, rtol=2e-4)


def test_geometry_grouping_keeps_shared_source_with_distinct_targets():
    x = (torch.randn(13, 3, device="cuda") * 0.1).requires_grad_()
    ys = [torch.randn(17, 3, device="cuda") * 0.1 for _ in range(3)]
    grouped = solve(
        [SquaredEuclideanGeometry(x, y) for y in ys], iterations=4, grad="unroll"
    )
    reference = solve(
        SquaredEuclideanGeometry(x[None].expand(3, -1, -1), torch.stack(ys)),
        iterations=4,
        grad="unroll",
    )
    assert all(p.x.data_ptr() == grouped._cost[0].x.data_ptr() for p in grouped._cost)
    for got, want in zip(grouped.f, reference.f):
        torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(
        torch.stack(grouped.compute_transport_cost()), reference.compute_transport_cost(),
        atol=2e-5, rtol=2e-4,
    )
    actual = torch.autograd.grad(sum(grouped.compute_transport_cost()), x)[0]
    expected = torch.autograd.grad(reference.compute_transport_cost().sum(), x)[0]
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-4)


def test_ragged_geometry_retires_tiles_and_preserves_capped_jobs():
    torch.manual_seed(9145)
    costs = [SquaredEuclideanGeometry(torch.rand(n, 3, device="cuda"),
                                      torch.rand(m, 3, device="cuda"))
             for n, m in ((83, 97), (93, 71), (69, 87), (101, 77))]
    eps = torch.tensor([.5, .15, .05, .01], device="cuda")
    options = dict(reg=eps, tol=1e-5, max_iter=40, check_every=5)
    result = solve(costs, specialization="ragged", diagnostics=True, **options)
    ref = solve(costs, specialization="shape_grouped", **options)
    assert result.converged.any() and not result.converged.all()
    trace = result.execution_details["row_tile_trace"]
    assert trace[-1] < trace[0]
    torch.testing.assert_close(result.iterations_per_problem, ref.iterations_per_problem)
    for got, want in zip((*result.f, *result.g, *result.compute_transport_cost()),
                         (*ref.f, *ref.g, *ref.compute_transport_cost())):
        torch.testing.assert_close(got, want, atol=5e-5, rtol=5e-4)
