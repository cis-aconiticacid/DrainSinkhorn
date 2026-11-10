from __future__ import annotations

import pytest
import torch

from drainsinkhorn import solve_batch
from drainsinkhorn import _dense_statistics_triton as statistics


pytestmark = pytest.mark.skipif(not statistics.available(), reason="CUDA Triton required")


def _value(cost, f, g, epsilon, regularized):
    score = (f[:, :, None] + g[:, None, :] - cost) / epsilon[:, None, None]
    plan = score.exp()
    value = (plan * cost).sum((1, 2))
    if regularized:
        value = value + epsilon * torch.nan_to_num(plan * (score - 1), nan=0).sum((1, 2))
    return value


@pytest.mark.parametrize("n,m", [(17, 23), (65, 137)])
def test_indexed_marginals_match_independent_double_plan(n, m):
    torch.manual_seed(19)
    # Non-contiguous rectangular costs and non-prefix original IDs.
    cost = torch.rand(3, m, n, device="cuda").transpose(1, 2)
    ids = torch.tensor([2, 0], device="cuda")
    f = torch.randn(2, n, device="cuda") * 0.1
    g = torch.randn(2, m, device="cuda") * 0.1
    epsilon = torch.tensor([0.3, 0.7], device="cuda")
    f[0, 3] = -torch.inf
    g[1, 2] = -torch.inf
    plan = ((f.double()[:, :, None] + g.double()[:, None, :] - cost[ids].double())
            / epsilon.double()[:, None, None]).exp()
    row, col = statistics.marginals(cost, f, g, epsilon, ids)
    torch.testing.assert_close(row.double(), plan.sum(2), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(col.double(), plan.sum(1), rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("regularized", [False, True])
def test_scalar_value_and_all_input_vjps_match_double_reference(regularized):
    torch.manual_seed(20)
    tensors = [
        torch.rand(3, 23, 17, device="cuda").transpose(1, 2),
        torch.randn(3, 17, device="cuda") * 0.1,
        torch.randn(3, 23, device="cuda") * 0.1,
        torch.tensor([0.3, 0.7, 1.1], device="cuda"),
    ]
    actual_inputs = [t.detach().requires_grad_() for t in tensors]
    reference_inputs = [t.double().detach().requires_grad_() for t in tensors]
    weight = torch.tensor([0.4, -0.7, 1.3], device="cuda")
    actual = statistics.scalar_value(*actual_inputs, regularized=regularized)
    expected = _value(*reference_inputs, regularized)
    actual_grads = torch.autograd.grad((actual * weight).sum(), actual_inputs)
    expected_grads = torch.autograd.grad((expected * weight.double()).sum(), reference_inputs)
    torch.testing.assert_close(actual.double(), expected, rtol=3e-5, atol=3e-5)
    for observed, reference in zip(actual_grads, expected_grads):
        torch.testing.assert_close(observed.double(), reference, rtol=3e-4, atol=2e-5)


@pytest.mark.parametrize("output", ["transport_cost", "regularized_value"])
def test_scalar_finite_k_chain_matches_independent_solver(output):
    torch.manual_seed(21)
    cost = torch.rand(2, 17, 23, device="cuda", requires_grad=True)
    a = torch.rand(2, 17, device="cuda"); a = (a / a.sum(1, keepdim=True)).requires_grad_()
    b = torch.rand(2, 23, device="cuda"); b = (b / b.sum(1, keepdim=True)).requires_grad_()
    eps = torch.tensor([0.2, 0.6], device="cuda", requires_grad=True)
    values = [cost, a, b, eps]
    reference_values = [t.double().detach().requires_grad_() for t in values]
    actual = solve_batch(cost, a, b, eps, iterations=5, output=output)
    expected = solve_batch(*reference_values, iterations=5, output=output)
    actual_grads = torch.autograd.grad(actual.output.sum(), values)
    expected_grads = torch.autograd.grad(expected.output.sum(), reference_values)
    torch.testing.assert_close(actual.output.double(), expected.output, rtol=3e-5, atol=2e-6)
    for observed, reference in zip(actual_grads, expected_grads):
        torch.testing.assert_close(observed.double(), reference, rtol=5e-4, atol=5e-5)


@pytest.mark.parametrize("completion", ["active", "masked", "static"])
def test_dense_completion_with_zero_mass_and_actual_final_audit(completion):
    torch.manual_seed(22)
    cost = torch.rand(3, 17, 23, device="cuda")
    cost[0].zero_()
    a = torch.ones(3, 17, device="cuda"); a[:, 2] = 0; a /= a.sum(1, keepdim=True)
    b = torch.ones(3, 23, device="cuda"); b[:, 4] = 0; b /= b.sum(1, keepdim=True)
    eps = torch.tensor([0.3, 0.1, 0.2], device="cuda")
    result = solve_batch(cost, a, b, eps, tolerance=1e-4, max_iterations=200,
                         check_every=2, completion=completion, output="regularized_value")
    score = (result.f.double()[:, :, None] + result.g.double()[:, None, :] - cost.double()) / eps.double()[:, None, None]
    plan = score.exp()
    residual = torch.maximum((plan.sum(2)-a.double()).abs().sum(1), (plan.sum(1)-b.double()).abs().sum(1))
    assert result.converged.all()
    torch.testing.assert_close(result.residual.double(), residual, atol=2e-6, rtol=2e-4)
    torch.testing.assert_close(result.output.double(), _value(cost.double(), result.f.double(), result.g.double(), eps.double(), True), atol=3e-6, rtol=2e-5)
    assert result.iterations_per_problem[0] < result.iterations_per_problem[1]
