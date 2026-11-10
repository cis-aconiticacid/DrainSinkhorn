"""Independent finite-map value/VJP checks for the explicit scaling mode."""
import pytest
import torch

pytest.importorskip("triton")
from drainsinkhorn._scaling_triton import transport_cost

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


def reference(cost, a, b, eps, iterations, shift, low, high):
    kernel = (-cost / eps).clamp(low, high).exp()
    u, v = torch.ones_like(a), torch.ones_like(b)
    for _ in range(iterations):
        u = a / (torch.bmm(kernel, v[:, :, None]).squeeze(2) + shift)
        v = b / (torch.bmm(kernel.transpose(1, 2), u[:, :, None]).squeeze(2) + shift)
    return (u[:, :, None] * kernel * v[:, None, :] * cost).sum((1, 2))


@pytest.mark.parametrize("shape,iterations", [((2, 17, 23), 0), ((2, 17, 23), 5), ((3, 250, 250), 100)])
def test_finite_scaling_cost_and_first_order_vjp(shape, iterations):
    torch.manual_seed(108)
    batch, n, m = shape
    cost = torch.randn(batch, m, n, device="cuda").transpose(1, 2).requires_grad_()
    a, b = torch.rand(batch, n, device="cuda"), torch.rand(batch, m, device="cuda")
    a[:, 0], b[:, 0] = 0, 0
    a, b = a / a.sum(1, keepdim=True), b / b.sum(1, keepdim=True)
    weights = torch.randn(batch, device="cuda")
    # Exercise both clamp boundaries with ordinary finite values, including
    # their inclusive derivative and a non-negligible denominator shift.
    eps, shift, low, high = 0.7, 1e-3, -1.5, 1.5
    with torch.no_grad():
        cost[:, 1, 1], cost[:, 2, 2] = -eps * low, -eps * high
    actual = transport_cost(cost, a, b, eps, iterations=iterations,
                            denominator_shift=shift, exponent_min=low, exponent_max=high)
    dc = torch.autograd.grad((actual * weights).sum(), cost)[0]
    independent = cost.detach().double().requires_grad_()
    expected = reference(independent, a.double(), b.double(), eps, iterations, shift, low, high)
    dc64 = torch.autograd.grad((expected * weights.double()).sum(), independent)[0]
    # FP32 rounding of a clamp-boundary input can put it outside the FP64
    # interval. Use an FP32 independent graph for the exact boundary VJP.
    ref32 = cost.detach().clone().requires_grad_()
    expected32 = reference(ref32, a, b, eps, iterations, shift, low, high)
    dc32 = torch.autograd.grad((expected32 * weights).sum(), ref32)[0]
    torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(dc, dc32, atol=2e-5, rtol=2e-3)
    away_from_boundary = torch.ones_like(dc, dtype=torch.bool)
    away_from_boundary[:, 1, 1] = away_from_boundary[:, 2, 2] = False
    torch.testing.assert_close(dc.double()[away_from_boundary], dc64[away_from_boundary], atol=2e-5, rtol=2e-3)
    untracked = transport_cost(cost.detach(), a, b, eps, iterations=iterations,
                              denominator_shift=shift, exponent_min=low, exponent_max=high)
    torch.testing.assert_close(untracked, actual.detach(), atol=2e-6, rtol=2e-5)
