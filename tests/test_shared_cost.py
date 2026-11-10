"""Numerical and controller contracts for tiled shared-cost execution."""

import pytest
import torch

from drainsinkhorn import solve_batch
from drainsinkhorn._dense_triton import available


pytestmark = pytest.mark.skipif(not available(), reason="CUDA and Triton required")


def _reference(cost, a, b, epsilon, steps):
    cost, a, b, epsilon = (t.double() for t in (cost, a, b, epsilon))
    g = torch.zeros_like(b)
    f = torch.zeros_like(a)
    for _ in range(steps):
        f = epsilon[:, None] * (
            a.log() - torch.logsumexp((g[:, None, :] - cost) / epsilon[:, None, None], 2)
        )
        g = epsilon[:, None] * (
            b.log() - torch.logsumexp((f[:, :, None] - cost) / epsilon[:, None, None], 1)
        )
    return f, g


@pytest.mark.parametrize("batch,n,m,steps", [(1, 17, 23, 0), (1, 17, 23, 7), (5, 257, 259, 6)])
def test_fixed_steps_against_fp64_with_zero_mass_tiles(batch, n, m, steps):
    torch.manual_seed(37)
    # Transpose tests spatial strides; expand must never become a batch-sized cost copy.
    cost = torch.rand(m, n, device="cuda").T[None].expand(batch, -1, -1)
    a = torch.rand(batch, n, device="cuda")
    b = torch.rand(batch, m, device="cuda")
    a[:, :n // 2 + 1] = 0
    b[:, :m // 2 + 1] = 0
    a /= a.sum(1, keepdim=True)
    b /= b.sum(1, keepdim=True)
    epsilon = torch.linspace(.007, .2, batch, device="cuda")
    result = solve_batch(cost, a, b, epsilon, iterations=steps, output="plan", specialization="shared_cost")
    f, g = _reference(cost, a, b, epsilon, steps)
    plan = torch.exp((f[:, :, None] + g[:, None, :] - cost) / epsilon[:, None, None])
    assert result.backend == "triton-shared-cost"
    torch.testing.assert_close(result.f.double(), f, atol=2e-6, rtol=3e-5)
    torch.testing.assert_close(result.g.double(), g, atol=2e-6, rtol=3e-5)
    torch.testing.assert_close(result.plan.double(), plan, atol=3e-7, rtol=8e-5)
    torch.testing.assert_close(result.row_residual.double(), (plan.sum(2) - a).abs().sum(1), atol=3e-6, rtol=3e-5)


def test_active_nonprefix_retirement_and_outputs():
    torch.manual_seed(11)
    batch, n, m = 6, 37, 43
    cost = torch.rand(n, m, device="cuda")[None].expand(batch, -1, -1)
    a = torch.rand(batch, n, device="cuda")
    b = torch.rand(batch, m, device="cuda")
    a /= a.sum(1, keepdim=True)
    b /= b.sum(1, keepdim=True)
    epsilon = torch.tensor([.02, 2., .05, 1., .03, .4], device="cuda")
    options = dict(tolerance=1e-4, check_every=2, max_iterations=300, specialization="shared_cost")
    active = solve_batch(cost, a, b, epsilon, completion="active", output="plan", **options)
    masked = solve_batch(cost, a, b, epsilon, completion="masked", output="transport_cost", **options)
    static = solve_batch(cost, a, b, epsilon, completion="static", output="regularized_value", **options)
    assert active.converged.all() and masked.converged.all() and static.converged.all()
    assert any(ids and ids != tuple(range(len(ids))) for ids in active.active_ids_trace)
    assert 0 < min(w for w in active.active_width_trace if w) < batch
    assert all(w == batch for w in masked.active_width_trace)
    torch.testing.assert_close(active.iterations_per_problem, masked.iterations_per_problem)
    torch.testing.assert_close(active.f, masked.f, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(active.g, masked.g, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(masked.transport_cost, (active.plan * cost).sum((1, 2)), atol=2e-6, rtol=3e-5)
    for lane, steps in enumerate(active.iterations_per_problem.tolist()):
        f, g = _reference(cost[lane:lane+1], a[lane:lane+1], b[lane:lane+1], epsilon[lane:lane+1], steps)
        torch.testing.assert_close(active.f[lane].double(), f[0], atol=3e-6, rtol=3e-5)
        torch.testing.assert_close(active.g[lane].double(), g[0], atol=3e-6, rtol=3e-5)
    log_p = (static.f[:, :, None] + static.g[:, None, :] - cost) / epsilon[:, None, None]
    expected = (log_p.exp() * (cost + epsilon[:, None, None] * (log_p - 1))).sum((1, 2))
    torch.testing.assert_close(static.regularized_value, expected, atol=3e-6, rtol=3e-5)


def test_shared_contract_does_not_silently_copy_or_drop_gradients():
    cost = torch.rand(2, 9, 13, device="cuda")
    with pytest.raises(ValueError, match="zero batch stride"):
        solve_batch(cost, iterations=3, specialization="shared_cost")
    shared = cost[:1].expand(2, -1, -1).requires_grad_()
    with pytest.raises(ValueError, match="without gradients"):
        solve_batch(shared, iterations=3, specialization="shared_cost")
