"""Converged transport derivatives, distinct from a fixed iteration map."""

import pytest
import torch

from drainsinkhorn import SquaredEuclideanGeometry, solve

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("consumer", ["row", "cost"])
def test_implicit_public_transport_gradients(consumer):
    torch.manual_seed(2991)
    x = (torch.randn(2, 17, 3, device="cuda") * 0.12).requires_grad_()
    y = (torch.randn(2, 23, 3, device="cuda") * 0.12).requires_grad_()
    la = torch.randn(2, 17, device="cuda", requires_grad=True)
    lb = torch.randn(2, 23, device="cuda", requires_grad=True)
    e = torch.tensor([0.2, 0.05], device="cuda", requires_grad=True)
    v = torch.randn(2, 23, 4, device="cuda", requires_grad=True)
    inputs = (x, y, la, lb, e, v)
    refs = tuple(t.detach().double().requires_grad_() for t in inputs)
    xx, yy, aa, bb, ee, vv = refs
    a, b = la.softmax(-1), lb.softmax(-1)
    result = solve(
        SquaredEuclideanGeometry(x, y), a, b, reg=e, grad="implicit", tol=1e-6, max_iter=1000
    )
    got = (
        result.apply(v, normalization="row")
        if consumer == "row"
        else result.compute_transport_cost()
    )
    c = (xx[:, :, None] - yy[:, None, :]).square().sum(-1)
    f, g = torch.zeros_like(aa), torch.zeros_like(bb)
    a64, b64 = aa.softmax(-1), bb.softmax(-1)
    for _ in range(200):
        f = ee[:, None] * (a64.log() - torch.logsumexp((g[:, None] - c) / ee[:, None, None], 2))
        g = ee[:, None] * (b64.log() - torch.logsumexp((f[:, :, None] - c) / ee[:, None, None], 1))
    p = ((f[:, :, None] + g[:, None] - c) / ee[:, None, None]).exp()
    assert (p.sum(2) - a64).abs().max() < 1e-10
    assert (p.sum(1) - b64).abs().max() < 1e-10
    expected = (p / p.sum(2, keepdim=True)) @ vv if consumer == "row" else (p * c).sum((1, 2))
    probe = torch.randn_like(got)
    grads = torch.autograd.grad((got * probe).sum(), inputs, allow_unused=True)
    ref_grads = torch.autograd.grad((expected * probe.double()).sum(), refs, allow_unused=True)
    torch.testing.assert_close(got.double(), expected, atol=2e-4, rtol=2e-3)
    for actual, reference in zip(grads, ref_grads):
        if reference is None:
            assert actual is None
        else:
            torch.testing.assert_close(actual.double(), reference, atol=2e-3, rtol=2e-2)
    assert result.execution_details["trace"][0]["relative_residual"].max() < 1e-4


def test_implicit_rejects_gauge_sensitive_dual_loss():
    x = torch.randn(1, 7, 3, device="cuda", requires_grad=True) * 0.1
    y = torch.randn(1, 9, 3, device="cuda") * 0.1
    result = solve(SquaredEuclideanGeometry(x, y), grad="implicit", tol=1e-6)
    with pytest.raises(ValueError, match="gauge-invariant"):
        result.f.sum().backward()
