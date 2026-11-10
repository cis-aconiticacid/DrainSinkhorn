"""Cached/streaming equivalence, batch identity, and memory ownership."""
import pytest
import torch

pytest.importorskip("triton")
from drainsinkhorn import DrainSinkhorn, DrainSinkhornConfig, SquaredEuclideanGeometry, solve
from drainsinkhorn._geometry_triton import (
    cache_geometry_dot_products, geometry_lse_update_prepared,
    geometry_marginal_prepared, prepare_geometry,
)

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")]


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("allow_tf32", [False, True])
def test_cached_dot_preserves_indexed_updates_and_outputs(shared, allow_tf32):
    # Cache reuse must preserve active identity, precision policy and consumers.
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    try:
        torch.manual_seed(981)
        width, n, m, d = 4, 79, 113, 64
        x = torch.randn(1 if shared else width, n, d, device="cuda") / d**0.5
        y = torch.randn(1 if shared else width, m, d, device="cuda") / d**0.5
        p = prepare_geometry(x.expand(width, -1, -1), y.expand(width, -1, -1),
                             shared_source=shared)
        c = cache_geometry_dot_products(p, budget_bytes=4 * p.batch * p.n * p.m)
        assert c.dot_products is not None
        assert c.dot_products.untyped_storage().nbytes() == (1 if shared else width) * n * m * 4
        assert c.swapped().dot_products.data_ptr() == c.dot_products.data_ptr()
        ids = torch.tensor([3, 1], device="cuda")
        eps = torch.linspace(.2, .5, width, device="cuda")
        g = torch.randn(width, m, device="cuda") * .1
        a = torch.rand(width, n, device="cuda")
        a[:, 0] = 0
        a /= a.sum(-1, keepdim=True)
        b = torch.full((width, m), 1 / m, device="cuda")
        expected = torch.full_like(a, 77.)
        actual = expected.clone()
        geometry_lse_update_prepared(p, g, a.log(), eps, expected, ids)
        geometry_lse_update_prepared(c, g, a.log(), eps, actual, ids)
        torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)
        assert torch.equal(actual[[0, 2]], expected[[0, 2]])
        mr, mc = torch.full_like(a, 77.), torch.full_like(a, 77.)
        geometry_marginal_prepared(p, expected, g, eps, mr, ids)
        geometry_marginal_prepared(c, actual, g, eps, mc, ids)
        torch.testing.assert_close(mc, mr, rtol=3e-5, atol=3e-6)
        # Actual public entry, followed by every lazy consumer on the same cache.
        # Row normalization has a positive-row-mass contract.
        a += .01
        a /= a.sum(-1, keepdim=True)
        result = solve(SquaredEuclideanGeometry(x, y), a, b, reg=eps,
                       iterations=6, geometry_cache_budget_bytes=4 * width * n * m)
        control = solve(SquaredEuclideanGeometry(x, y), a, b, reg=eps,
                        iterations=6, geometry_execution="streaming")
        assert result.execution_details["geometry_storage"] == "cached_dot_products"
        pc, ps = result.materialize_plan(), control.materialize_plan()
        torch.testing.assert_close(pc, ps, rtol=8e-5, atol=2e-7)
        torch.testing.assert_close(result.compute_transport_cost(), control.compute_transport_cost(),
                                   rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(result.compute_regularized_value(), control.compute_regularized_value(),
                                   rtol=2e-5, atol=2e-6)
        values = torch.randn(width, m, 5, device="cuda")
        reference_apply = (pc.double() @ values.double()).float()
        torch.testing.assert_close(result.apply(values), reference_apply, rtol=5e-5, atol=2e-6)
        torch.testing.assert_close(result.apply(values, normalization="row"),
                                   reference_apply / pc.sum(-1, keepdim=True),
                                   rtol=5e-5, atol=2e-6)
        assert torch.backends.cuda.matmul.allow_tf32 == allow_tf32
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def test_cache_budget_and_differentiation_keep_streaming(monkeypatch):
    # Explicit capacity, never currently free VRAM, determines cache admission.
    x = torch.randn(2, 80, 64, device="cuda") * .1
    y = torch.randn(2, 81, 64, device="cuda") * .1
    p = prepare_geometry(x, y)
    small = prepare_geometry(x[:, :64, :4], y[:, :64, :4])
    assert cache_geometry_dot_products(small, budget_bytes=2 * 64 * 64 * 4) is small
    assert cache_geometry_dot_products(p, budget_bytes=2 * 80 * 81 * 4 - 1) is p
    assert cache_geometry_dot_products(p, budget_bytes=1024) is p
    def unexpected_runtime_query(*args):
        raise AssertionError("routing queried runtime free memory")
    monkeypatch.setattr(torch.cuda, "mem_get_info", unexpected_runtime_query)
    assert cache_geometry_dot_products(p, budget_bytes=2 * 80 * 81 * 4).dot_products is not None
    x.requires_grad_()
    result = solve(SquaredEuclideanGeometry(x, y), iterations=2, output="transport_cost")
    assert result._cost.dot_products is None
    result.output.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_default_facade_and_grouped_results_retain_cache():
    # Configured cache ownership survives the public facade and grouped slicing.
    torch.manual_seed(982)
    x = torch.randn(79, 64, device="cuda") * .1
    y = torch.randn(83, 64, device="cuda") * .1
    cost = SquaredEuclideanGeometry(x, y)
    default = solve(cost, iterations=3)
    assert default.execution_details["geometry_storage"] == "streaming"
    assert default.execution_details["geometry_cache_budget_bytes"] == 0
    individual = DrainSinkhorn(DrainSinkhornConfig(iterations=3, geometry_cache_budget_bytes=79 * 83 * 4)).solve(cost)
    assert individual._cost.dot_products is not None
    grouped = solve([cost, cost], iterations=3, geometry_cache_budget_bytes=79 * 83 * 4)
    assert grouped._cost[0].dot_products.data_ptr() == grouped._cost[1].dot_products.data_ptr()
    for p in grouped.materialize_plan():
        torch.testing.assert_close(p, individual.materialize_plan(), rtol=3e-5, atol=2e-7)
