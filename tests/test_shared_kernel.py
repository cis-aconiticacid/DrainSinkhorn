"""Shared-K fixed-work mapping and its explicit numerical-domain boundary."""

import pytest
import torch

from drainsinkhorn import solve_batch
from drainsinkhorn._dense_triton import available


pytestmark = pytest.mark.skipif(not available(), reason="CUDA and Triton required")


@pytest.mark.parametrize("batch,n,m,steps", [(1, 17, 23, 0), (1, 17, 23, 7), (5, 67, 73, 50)])
def test_shared_kernel_matches_fp64_finite_mapping(batch, n, m, steps):
    torch.manual_seed(61)
    cost = torch.rand(m, n, device="cuda").T[None].expand(batch, -1, -1)
    a = torch.rand(batch, n, device="cuda")
    b = torch.rand(batch, m, device="cuda")
    a[:, :min(20, n - 1)] = 0
    b[:, :5] = 0
    a /= a.sum(1, keepdim=True)
    b /= b.sum(1, keepdim=True)
    epsilon = .3
    # Independent FP64 log-domain oracle, including zero-mass coordinates.
    c, aa, bb = cost.double(), a.double(), b.double()
    f, g = torch.zeros_like(aa), torch.zeros_like(bb)
    for _ in range(steps):
        f = epsilon * (aa.log() - torch.logsumexp((g[:, None, :] - c) / epsilon, 2))
        g = epsilon * (bb.log() - torch.logsumexp((f[:, :, None] - c) / epsilon, 1))
    log_plan = (f[:, :, None] + g[:, None, :] - c) / epsilon
    plan = log_plan.exp()
    transport = (plan * c).sum((1, 2))
    entropy = torch.where(plan > 0, plan * (log_plan - 1), 0).sum((1, 2))
    for output in ("plan", "transport_cost", "regularized_value"):
        result = solve_batch(cost, a, b, epsilon, iterations=steps,
                             output=output, specialization="shared_kernel")
        assert result.backend == "shared-kernel-fixed"
        assert (result.iterations_per_problem == steps).all()
        torch.testing.assert_close(result.f.double(), f, atol=2e-6, rtol=3e-5)
        torch.testing.assert_close(result.g.double(), g, atol=2e-6, rtol=3e-5)
        expected = {"plan": plan, "transport_cost": transport,
                    "regularized_value": transport + epsilon * entropy}[output]
        torch.testing.assert_close(result.output.double(), expected, atol=3e-6, rtol=3e-5)
        torch.testing.assert_close(result.row_residual.double(),
                                   (plan.sum(2) - aa).abs().sum(1), atol=3e-6, rtol=3e-5)
        torch.testing.assert_close(result.column_residual.double(),
                                   (plan.sum(1) - bb).abs().sum(1), atol=3e-6, rtol=3e-5)


def test_standard_domain_failure_is_explicit():
    cost = torch.full((1, 9, 13), 10., device="cuda").expand(3, -1, -1)
    with pytest.raises(FloatingPointError, match="non-finite"):
        solve_batch(cost, epsilon=.01, iterations=3, specialization="shared_kernel")
    stable = solve_batch(cost, epsilon=.01, iterations=3, specialization="shared_cost")
    assert torch.isfinite(stable.f).all() and torch.isfinite(stable.g).all()
    assert stable.residual.max() < 2e-4


def test_shared_kernel_contract():
    cost = torch.rand(1, 9, 13, device="cuda").expand(3, -1, -1)
    with pytest.raises(ValueError, match="one shared epsilon"):
        solve_batch(cost, epsilon=torch.tensor([.1, .2, .3], device="cuda"),
                    iterations=3, specialization="shared_kernel")
    with pytest.raises(ValueError, match="fixed iterations"):
        solve_batch(cost, specialization="shared_kernel")
    with pytest.raises(ValueError, match="zero batch stride"):
        solve_batch(cost.contiguous(), iterations=3, specialization="shared_kernel")
    with pytest.raises(ValueError, match="without gradients"):
        solve_batch(cost.requires_grad_(), iterations=3, specialization="shared_kernel")


@pytest.mark.parametrize("regularized", [False, True])
def test_shared_statistics_reconstruct_original_cost(regularized):
    from drainsinkhorn._dense_statistics_triton import forward_scalar_value_and_marginals

    torch.manual_seed(92)
    batch, n, m = 3, 37, 131
    cost = (120 + torch.rand(m, n, device="cuda")).T[None].expand(batch, -1, -1)
    f = 60 + torch.rand(batch, n, device="cuda")
    g = 60 + torch.rand(batch, m, device="cuda")
    f[:, :20] = -torch.inf
    g[:, :5] = -torch.inf
    epsilon = torch.ones(batch, device="cuda")
    # The unscaled FP32 Gibbs kernel is zero, while the original-cost plan
    # remains representable after adding the potentials. Audit that plan.
    assert torch.count_nonzero(torch.exp(-cost)) == 0
    score = f.double()[:, :, None] + g.double()[:, None, :] - cost.double()
    plan = score.exp()
    weight = cost.double() + score - 1 if regularized else cost.double()
    expected_value = torch.where(plan > 0, plan * weight, 0).sum((1, 2))
    value, row, column = forward_scalar_value_and_marginals(
        cost, f, g, epsilon, regularized=regularized,
    )
    torch.testing.assert_close(value.double(), expected_value, atol=1e-4, rtol=2e-5)
    torch.testing.assert_close(row.double(), plan.sum(2), atol=1e-4, rtol=2e-5)
    torch.testing.assert_close(column.double(), plan.sum(1), atol=1e-4, rtol=2e-5)
