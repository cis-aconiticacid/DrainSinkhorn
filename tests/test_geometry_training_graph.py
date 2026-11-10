"""The fixed-K training graph matches public unroll and its result consumers."""

import pytest
import torch

from drainsinkhorn import (
    DrainSinkhorn,
    DrainSinkhornConfig,
    SquaredEuclideanGeometry,
    prepare_geometry_training,
    solve,
)

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


def _marginal(batch, width):
    value = torch.rand(batch, width, device="cuda") + 0.2
    return value / value.sum(-1, keepdim=True)


def _reference(x, y, a, b, eps, iterations):
    return solve(
        SquaredEuclideanGeometry(x, y),
        a,
        b,
        reg=eps,
        iterations=iterations,
        grad="unroll",
        history_policy="full",
    )


def _weighted_loss(result, weights):
    wf, wg = weights
    return (result.f * wf).sum() + (result.g * wg).sum()


def test_configured_training_plan_preserves_residual_tolerance():
    torch.manual_seed(8441)
    geometry = SquaredEuclideanGeometry(
        torch.randn(2, 13, 3, device="cuda") * 0.3,
        torch.randn(2, 19, 3, device="cuda") * 0.3,
    )
    expected = solve(geometry, iterations=1, reg=0.1)
    tolerance = float(expected.residual.max()) * 2
    assert tolerance > 1e-4
    plan = DrainSinkhorn(DrainSinkhornConfig(
        grad="unroll", iterations=1, reg=0.1, tol=tolerance,
    )).prepare(geometry)
    result = plan(geometry.x, geometry.y)
    torch.testing.assert_close(result.residual, expected.residual)
    assert bool(result.converged.all())


@pytest.mark.parametrize("history_policy", ["full", "checkpoint"])
def test_replay_uses_new_coordinates_and_retains_two_autograd_results(history_policy):
    pytest.importorskip("triton")
    torch.manual_seed(2609)
    batch, n, m, dimension, iterations = 2, 17, 23, 3, 5
    x0 = torch.randn(batch, n, dimension, device="cuda") * 0.12
    y0 = torch.randn(batch, m, dimension, device="cuda") * 0.12
    a, b = _marginal(batch, n), _marginal(batch, m)
    eps = torch.tensor([0.35, 0.7], device="cuda")
    plan = prepare_geometry_training(
        SquaredEuclideanGeometry(x0, y0),
        a,
        b,
        reg=eps,
        iterations=iterations,
        history_policy=history_policy,
    )
    x1, y1 = (value.detach().requires_grad_() for value in (x0, y0))
    x2 = (x0 + 0.07).detach().requires_grad_()
    y2 = (y0 - 0.04).detach().requires_grad_()
    weights = (
        (torch.randn(batch, n, device="cuda"), torch.randn(batch, m, device="cuda")),
        (torch.randn(batch, n, device="cuda"), torch.randn(batch, m, device="cuda")),
    )

    first = plan(x1, y1)
    first_saved = (first.f.detach().clone(), first.g.detach().clone())
    second = plan(x2, y2)
    for actual, saved in zip(first.potentials, first_saved):
        torch.testing.assert_close(actual, saved, atol=0, rtol=0)

    rx1, ry1 = (value.detach().requires_grad_() for value in (x1, y1))
    rx2, ry2 = (value.detach().requires_grad_() for value in (x2, y2))
    references = (
        _reference(rx1, ry1, a, b, eps, iterations),
        _reference(rx2, ry2, a, b, eps, iterations),
    )
    for actual_result, expected_result in zip((first, second), references):
        for actual, expected in zip(actual_result.potentials, expected_result.potentials):
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=4e-4)

    # Reverse the forward order after the plan's scratch has been replayed.
    actual_grads = (
        *torch.autograd.grad(_weighted_loss(second, weights[1]), (x2, y2)),
        *torch.autograd.grad(_weighted_loss(first, weights[0]), (x1, y1)),
    )
    expected_grads = (
        *torch.autograd.grad(_weighted_loss(references[1], weights[1]), (rx2, ry2)),
        *torch.autograd.grad(_weighted_loss(references[0], weights[0]), (rx1, ry1)),
    )
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, expected, atol=5e-5, rtol=2e-3)


@pytest.mark.parametrize("history_policy", ["full", "checkpoint"])
def test_shared_broadcast_and_changed_marginal_epsilon_vjp(history_policy):
    pytest.importorskip("triton")
    torch.manual_seed(2610)
    batch, n, m, dimension, iterations = 3, 19, 29, 4, 4
    x0 = torch.randn(n, dimension, device="cuda") * 0.1
    y0 = torch.randn(batch, m, dimension, device="cuda") * 0.1
    a0, b0 = _marginal(1, n)[0], _marginal(batch, m)
    eps0 = torch.tensor(0.4, device="cuda")
    plan = DrainSinkhorn(
        DrainSinkhornConfig(
            reg=eps0,
            iterations=iterations,
            grad="unroll",
            history_policy=history_policy,
        )
    ).prepare(SquaredEuclideanGeometry(x0, y0), a0, b0)

    x = (x0 + 0.05).detach().requires_grad_()
    y = (y0 - 0.03).detach().requires_grad_()
    a = _marginal(1, n)[0].detach().requires_grad_()
    b = _marginal(batch, m).detach().requires_grad_()
    eps = torch.tensor(0.6, device="cuda", requires_grad=True)
    weights = (torch.randn(batch, n, device="cuda"), torch.randn(batch, m, device="cuda"))
    actual = plan(x, y, a, b, reg=eps)
    assert actual.f.shape == (batch, n)
    assert actual.g.shape == (batch, m)

    refs = tuple(value.detach().requires_grad_() for value in (x, y, a, b, eps))
    expected = _reference(*refs, iterations)
    for got, want in zip(actual.potentials, expected.potentials):
        torch.testing.assert_close(got, want, atol=2e-5, rtol=4e-4)
    actual_grads = torch.autograd.grad(_weighted_loss(actual, weights), (x, y, a, b, eps))
    expected_grads = torch.autograd.grad(_weighted_loss(expected, weights), refs)
    for got, want in zip(actual_grads, expected_grads):
        torch.testing.assert_close(got, want, atol=5e-5, rtol=2e-3)


@pytest.mark.parametrize("history_policy", ["full", "checkpoint"])
@pytest.mark.parametrize("consumer", ["row_apply", "transport_cost"])
def test_result_consumer_first_order_vjp_matches_public_unroll(history_policy, consumer):
    pytest.importorskip("triton")
    torch.manual_seed(2612)
    batch, n, m, dimension, iterations, channels = 2, 13, 21, 3, 5, 4
    x0 = torch.randn(batch, n, dimension, device="cuda") * 0.1
    y0 = torch.randn(batch, m, dimension, device="cuda") * 0.1
    a0, b0 = _marginal(batch, n), _marginal(batch, m)
    eps0 = torch.tensor([0.3, 0.5], device="cuda")
    plan = prepare_geometry_training(
        SquaredEuclideanGeometry(x0, y0),
        a0,
        b0,
        reg=eps0,
        iterations=iterations,
        history_policy=history_policy,
    )
    inputs = (
        (x0 + 0.04).detach().requires_grad_(),
        (y0 - 0.02).detach().requires_grad_(),
        _marginal(batch, n).detach().requires_grad_(),
        _marginal(batch, m).detach().requires_grad_(),
        torch.tensor([0.4, 0.6], device="cuda", requires_grad=True),
    )
    reference_inputs = tuple(value.detach().clone().requires_grad_() for value in inputs)
    actual = plan(*inputs[:4], reg=inputs[4])
    expected = _reference(*reference_inputs, iterations)

    if consumer == "row_apply":
        values = torch.randn(batch, m, channels, device="cuda", requires_grad=True)
        reference_values = values.detach().clone().requires_grad_()
        got = actual.apply(values, normalization="row")
        want = expected.apply(reference_values, normalization="row")
        targets, reference_targets = (*inputs, values), (*reference_inputs, reference_values)
    else:
        got = actual.compute_transport_cost()
        want = expected.compute_transport_cost()
        targets, reference_targets = inputs, reference_inputs

    weight = torch.randn_like(got)
    torch.testing.assert_close(got, want, atol=5e-5, rtol=2e-3)
    got_loss, want_loss = (got * weight).sum(), (want * weight).sum()
    for got_grad, want_grad in zip(
        torch.autograd.grad(got_loss, targets),
        torch.autograd.grad(want_loss, reference_targets),
    ):
        torch.testing.assert_close(got_grad, want_grad, atol=1e-4, rtol=3e-3)
