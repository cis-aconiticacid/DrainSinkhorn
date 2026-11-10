"""Compare the public truncated derivative with an independent finite-map oracle."""

import pytest
import torch

from drainsinkhorn import SquaredEuclideanGeometry, solve


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("history", ["full", "checkpoint"])
@pytest.mark.parametrize("tail", [1, 3, 7])
def test_public_truncated_map(history, tail):
    torch.manual_seed(844)
    x = torch.randn(2, 9, 3, device="cuda") * 0.15
    y = torch.randn(2, 11, 3, device="cuda") * 0.15
    a = torch.softmax(torch.randn(2, 9, device="cuda"), -1)
    b = torch.softmax(torch.randn(2, 11, device="cuda"), -1)
    eps = torch.tensor([0.2, 0.4], device="cuda")
    actual = tuple(t.detach().requires_grad_() for t in (x, y, a, b, eps))
    reference = tuple(t.double().detach().requires_grad_() for t in (x, y, a, b, eps))
    result = solve(
        SquaredEuclideanGeometry(*actual[:2]), *actual[2:4], reg=actual[4],
        iterations=7, grad="truncated", backward_steps=tail,
        history_policy=history, output="transport_cost",
    )
    rx, ry, ra, rb, re = reference
    cost = (rx[:, :, None] - ry[:, None]).square().sum(-1)
    f, g = torch.zeros_like(ra), torch.zeros_like(rb)
    for step in range(7):
        if step == 7 - tail:
            f, g = f.detach(), g.detach()
        f = re[:, None] * (ra.log() - torch.logsumexp((g[:, None] - cost) / re[:, None, None], 2))
        g = re[:, None] * (rb.log() - torch.logsumexp((f[:, :, None] - cost) / re[:, None, None], 1))
    plan = ((f[:, :, None] + g[:, None] - cost) / re[:, None, None]).exp()
    expected = (cost * plan).sum((1, 2))
    torch.testing.assert_close(result.output.double(), expected, atol=2e-6, rtol=2e-5)
    got = torch.autograd.grad(result.output.sum(), actual)
    want = torch.autograd.grad(expected.sum(), reference)
    for left, right in zip(got, want):
        torch.testing.assert_close(left.double(), right, atol=2e-5, rtol=2e-4)
