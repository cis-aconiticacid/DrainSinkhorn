import pytest
import torch

pytest.importorskip("triton")
from drainsinkhorn import solve_batch

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


def _reference(cost, a, b, eps, iterations):
    f, g = torch.zeros_like(a), torch.zeros_like(b)
    for _ in range(iterations):
        f = eps[:, None] * (a.log() - torch.logsumexp((g[:, None, :] - cost) / eps[:, None, None], 2))
        g = eps[:, None] * (b.log() - torch.logsumexp((f[:, :, None] - cost) / eps[:, None, None], 1))
    return ((f[:, :, None] + g[:, None, :] - cost) / eps[:, None, None]).exp()


@pytest.mark.parametrize("n,m,iterations", [(17, 23, 5), (65, 65, 100), (128, 97, 3), (3, 4, 0)])
def test_resident_finite_map_and_all_input_vjps(n, m, iterations):
    torch.manual_seed(73)
    cost = torch.rand(2, m, n, device="cuda").transpose(1, 2).requires_grad_()
    a = torch.rand(2, n, device="cuda") + 0.1
    b = torch.rand(2, m, device="cuda") + 0.1
    a, b = (a / a.sum(1, keepdim=True)).requires_grad_(), (b / b.sum(1, keepdim=True)).requires_grad_()
    eps = torch.tensor([0.2, 0.6], device="cuda", requires_grad=True)
    inputs = [cost, a, b, eps]
    ref_inputs = [t.detach().double().requires_grad_() for t in inputs]
    result = solve_batch(*inputs, iterations=iterations, output="plan", specialization="resident")
    expected = _reference(*ref_inputs, iterations)
    weights = torch.randn_like(cost)
    observed_grads = torch.autograd.grad((result.plan * weights).sum(), inputs)
    reference_grads = torch.autograd.grad((expected * weights.double()).sum(), ref_inputs, allow_unused=True)
    assert result.backend == "triton-resident-fixed"
    assert result.iterations_per_problem.tolist() == [iterations, iterations]
    torch.testing.assert_close(result.plan.double(), expected, atol=3e-6, rtol=5e-5)
    for observed, reference in zip(observed_grads, reference_grads):
        if reference is None:
            assert torch.equal(observed, torch.zeros_like(observed))
        else:
            torch.testing.assert_close(observed.double(), reference, atol=5e-5, rtol=5e-4)


def test_resident_zero_mass_plan_gradient_and_no_grad_output():
    torch.manual_seed(31)
    cost = torch.rand(2, 65, 65, device="cuda", requires_grad=True)
    a = torch.ones(2, 65, device="cuda")
    b = torch.ones_like(a)
    a[:, :17] = 0
    b[:, 31:47] = 0
    a, b = a / a.sum(1, keepdim=True), b / b.sum(1, keepdim=True)
    eps = torch.tensor([0.1, 0.3], device="cuda")
    ref_cost = cost.detach().double().requires_grad_()
    result = solve_batch(cost, a, b, eps, iterations=100, output="plan", specialization="resident")
    expected = _reference(ref_cost, a.double(), b.double(), eps.double(), 100)
    weights = torch.randn_like(cost)
    actual_grad, = torch.autograd.grad((result.plan * weights).sum(), cost)
    expected_grad, = torch.autograd.grad((expected * weights.double()).sum(), ref_cost)
    torch.testing.assert_close(result.plan.double(), expected, atol=3e-6, rtol=5e-5)
    torch.testing.assert_close(actual_grad.double(), expected_grad, atol=5e-5, rtol=5e-4)
    no_grad = solve_batch(cost.detach(), a, b, eps, iterations=100, output="plan", specialization="resident")
    torch.testing.assert_close(no_grad.plan, result.plan.detach(), rtol=0, atol=0)
