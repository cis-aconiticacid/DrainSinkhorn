"""Adaptive graph reuse never reuses a forward decision or saved numerical state."""

import pytest
import torch

from drainsinkhorn import DrainSinkhorn, DrainSinkhornConfig, SquaredEuclideanGeometry, solve

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")]


@pytest.mark.parametrize("history", ["full", "checkpoint"])
@pytest.mark.parametrize("consumer", ["cost", "row"])
def test_repeated_and_changed_schedule(history, consumer):
    torch.manual_seed(8901)
    x = torch.randn(17, 3, device="cuda") * .2  # Shared X also checks alias gradients.
    y = torch.randn(4, 23, 3, device="cuda") * .2
    a = torch.full((4, 17), 1 / 17, device="cuda")
    b = torch.full((4, 23), 1 / 23, device="cuda")
    eps = torch.tensor([.3, .1, .05, .02], device="cuda")
    config = DrainSinkhornConfig(grad="unroll", reg=eps, tol=1e-5, max_iter=80,
                                check_every=5, history_policy=history)
    plan = DrainSinkhorn(config).prepare(SquaredEuclideanGeometry(x, y), a, b)
    value = torch.randn(4, 23, 3, device="cuda")
    weight = torch.randn(4, 17, 3, device="cuda") if consumer == "row" else torch.ones(4, device="cuda")
    original_depths = None
    for factor in (1., 1., 1., 5., 5., 5.):
        inputs = tuple(t.detach().requires_grad_() for t in (x, y, a, b, eps * factor, value))
        refs = tuple(t.detach().clone().requires_grad_() for t in inputs)
        got = plan(*inputs[:4], reg=inputs[4])
        expected = solve(SquaredEuclideanGeometry(*refs[:2]), *refs[2:4], reg=refs[4],
                         tol=1e-5, max_iter=80, check_every=5, grad="unroll", history_policy=history)
        torch.testing.assert_close(got.iterations_per_problem, expected.iterations_per_problem)
        if original_depths is None:
            original_depths = got.iterations_per_problem.clone()
        if factor == 5:
            assert not torch.equal(original_depths, got.iterations_per_problem)
        out = got.apply(inputs[5], normalization="row") if consumer == "row" else got.compute_transport_cost()
        ref = expected.apply(refs[5], normalization="row") if consumer == "row" else expected.compute_transport_cost()
        torch.testing.assert_close(out, ref, atol=2e-5, rtol=3e-4)
        gradients = torch.autograd.grad((out * weight).sum(), inputs, allow_unused=True)
        reference = torch.autograd.grad((ref * weight).sum(), refs, allow_unused=True)
        for actual, target in zip(gradients, reference):
            if target is None:
                assert actual is None
            else:
                torch.testing.assert_close(actual, target, atol=2e-4, rtol=2e-3)
    assert plan.reverse.statistics == {"eager_misses": 2, "captures": 2, "replays": 4}


def test_outstanding_forwards_and_input_gradient_subsets():
    torch.manual_seed(8902)
    x = torch.randn(2, 19, 3, device="cuda") * .2
    y = torch.randn(2, 25, 3, device="cuda") * .2
    config = DrainSinkhornConfig(grad="unroll", reg=.05, tol=1e-5, max_iter=60,
                                check_every=5, history_policy="full")
    plan = DrainSinkhorn(config).prepare(SquaredEuclideanGeometry(x, y))
    for only_x in (False, False, False, True, True, True):
        pending = []
        for scale in (1., 1.1):
            xx = (x * scale).detach().requires_grad_()
            yy = y.detach().requires_grad_(not only_x)
            result = plan(xx, yy)
            reference = solve(SquaredEuclideanGeometry(xx, yy), reg=.05, tol=1e-5,
                              max_iter=60, check_every=5, grad="unroll", history_policy="full")
            pending.append((xx, yy, result, reference))
        for xx, yy, result, reference in reversed(pending):
            targets = (xx,) if only_x else (xx, yy)
            got = torch.autograd.grad(result.compute_transport_cost().sum(), targets)
            want = torch.autograd.grad(reference.compute_transport_cost().sum(), targets)
            for actual, expected in zip(got, want):
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-3)
