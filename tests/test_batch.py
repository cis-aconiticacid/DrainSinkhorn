from __future__ import annotations

import torch

from drainsinkhorn import solve_batch
from drainsinkhorn.batch import _prepare_dense_epsilon, _prepare_dense_marginal


def test_dense_tensor_preparation_avoids_restacking() -> None:
    a = torch.rand(3, 4, dtype=torch.float64, requires_grad=True)
    epsilon = torch.rand(3, dtype=torch.float64, requires_grad=True)
    prepared_a = _prepare_dense_marginal(a, 3, 4, a.device, a.dtype, "a")
    prepared_epsilon = _prepare_dense_epsilon(
        epsilon, 3, epsilon.device, epsilon.dtype
    )
    assert prepared_a.data_ptr() == a.data_ptr()
    assert prepared_epsilon.data_ptr() == epsilon.data_ptr()
    assert prepared_a.is_contiguous()
    assert prepared_epsilon.is_contiguous()


def test_dense_shared_preparation_is_single_batched_operation() -> None:
    shared = torch.rand(4, dtype=torch.float64, requires_grad=True)
    prepared = _prepare_dense_marginal(
        shared, 3, 4, shared.device, shared.dtype, "a"
    )
    uniform = _prepare_dense_marginal(None, 3, 4, shared.device, shared.dtype, "a")
    epsilon = _prepare_dense_epsilon(0.2, 3, shared.device, shared.dtype)
    assert prepared.shape == (3, 4) and prepared.is_contiguous()
    assert uniform.shape == (3, 4) and uniform.is_contiguous()
    assert epsilon.shape == (3,) and epsilon.is_contiguous()
    torch.testing.assert_close(uniform, torch.full((3, 4), 0.25, dtype=torch.float64))
    prepared.sum().backward()
    torch.testing.assert_close(shared.grad, torch.full_like(shared, 3.0))


def test_fixed_iterations_and_plan_marginals() -> None:
    cost = torch.rand(2, 4, 5, dtype=torch.float64)
    a = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]], dtype=torch.float64)
    b = torch.full((2, 5), 0.2, dtype=torch.float64)
    result = solve_batch(cost, a, b, epsilon=torch.tensor([0.2, 0.3]), iterations=5, output="plan")
    assert result.plan is not None
    assert result.plan.shape == cost.shape
    assert torch.equal(result.iterations_per_problem, torch.full((2,), 5, dtype=torch.long))
    assert torch.allclose(
        torch.maximum(
            torch.sum(torch.abs(result.plan.sum(dim=2) - a), dim=1),
            torch.sum(torch.abs(result.plan.sum(dim=1) - b), dim=1),
        ),
        result.residual,
    )
    assert result.output is result.plan


def test_fixed_k_cost_gradient_is_finite() -> None:
    cost = torch.rand(3, 4, 4, dtype=torch.float64, requires_grad=True)
    result = solve_batch(cost, epsilon=0.4, iterations=3, output="transport_cost")
    loss = result.output.sum()
    loss.backward()
    assert cost.grad is not None
    assert torch.isfinite(cost.grad).all()


def test_scalar_outputs_do_not_retain_plan() -> None:
    cost = torch.rand(2, 3, 4, dtype=torch.float64)
    transport = solve_batch(cost, iterations=2, output="transport_cost")
    regularized = solve_batch(cost, iterations=2, output="regularized_value")
    assert transport.plan is None
    assert regularized.plan is None
    assert transport.output.shape == (2,)
    assert regularized.output.shape == (2,)


def test_zero_marginal_and_convergence_status() -> None:
    cost = torch.rand(4, 3, dtype=torch.float64)
    a = torch.tensor([0.0, 0.25, 0.25, 0.5], dtype=torch.float64)
    b = torch.tensor([0.4, 0.0, 0.6], dtype=torch.float64)
    result = solve_batch(cost, a, b, epsilon=0.8, iterations=100, output="plan")
    assert result.plan is not None
    assert torch.allclose(result.plan.sum(1), a, atol=1e-8)
    assert torch.allclose(result.plan.sum(0), b, atol=1e-8)
    assert torch.isfinite(result.residual).all()


def test_heterogeneous_sequence_restores_order() -> None:
    costs = [torch.rand(3, 4), torch.rand(2, 5), torch.rand(3, 4)]
    result = solve_batch(costs, epsilon=[0.2, 0.3, 0.4], iterations=2, output="potentials")
    assert result.heterogeneous
    assert len(result.f) == 3
    assert result.f[0].shape == (3,)
    assert result.f[1].shape == (2,)
    assert result.f[2].shape == (3,)
    assert result.iterations_per_problem.tolist() == [2, 2, 2]


def test_active_convergence_reduces_host_visible_width() -> None:
    cost = torch.zeros(4, 3, 3, dtype=torch.float64)
    result = solve_batch(cost, epsilon=1.0, tolerance=1e-10, max_iterations=20, check_every=1)
    assert result.host_synchronizations >= 1
    assert result.active_width_trace[0] == 4
    assert result.converged.all()


def test_active_trace_shrinks_before_next_update() -> None:
    torch.manual_seed(7)
    cost = torch.rand(4, 4, 4)
    cost[0].zero_()
    result = solve_batch(
        cost,
        epsilon=0.1,
        tolerance=1e-6,
        max_iterations=100,
        check_every=1,
        completion="active",
    )
    assert result.active_width_trace[0:2] == (4, 3)
    assert result.active_ids_trace[1] == (1, 2, 3)
    assert result.active_width_trace[-1] == 0


def test_masked_freeze_matches_active_and_reports_two_widths() -> None:
    torch.manual_seed(7)
    cost = torch.rand(4, 4, 4)
    cost[0].zero_()
    active = solve_batch(
        cost,
        epsilon=0.1,
        tolerance=1e-6,
        max_iterations=100,
        check_every=1,
        completion="active",
    )
    masked = solve_batch(
        cost,
        epsilon=0.1,
        tolerance=1e-6,
        max_iterations=100,
        check_every=1,
        completion="masked",
    )
    torch.testing.assert_close(masked.f, active.f, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(masked.g, active.g, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(masked.residual, active.residual, atol=1e-6, rtol=1e-6)
    assert torch.equal(masked.iterations_per_problem, active.iterations_per_problem)
    assert masked.logical_active_width_trace == active.active_width_trace
    assert masked.active_width_trace == tuple(4 for _ in masked.active_width_trace)
    fixed_static = solve_batch(cost, epsilon=0.1, iterations=3, completion="static")
    fixed_masked = solve_batch(cost, epsilon=0.1, iterations=3, completion="masked")
    torch.testing.assert_close(fixed_masked.f, fixed_static.f)
    torch.testing.assert_close(fixed_masked.g, fixed_static.g)
    assert fixed_masked.logical_active_width_trace == fixed_static.active_width_trace


def test_static_and_active_match_at_common_boundary() -> None:
    torch.manual_seed(11)
    cost = torch.rand(4, 5, 6, dtype=torch.float64)
    static = solve_batch(
        cost, epsilon=0.3, tolerance=1e-8, max_iterations=100, check_every=5,
        completion="static", output="plan"
    )
    active = solve_batch(
        cost, epsilon=0.3, tolerance=1e-8, max_iterations=100, check_every=5,
        completion="active", output="plan"
    )
    assert static.converged.all() and active.converged.all()
    assert static.residual.max() <= 1e-8
    assert active.residual.max() <= 1e-8


def test_static_reports_first_passage_once() -> None:
    torch.manual_seed(7)
    cost = torch.rand(4, 4, 4)
    cost[0].zero_()
    result = solve_batch(
        cost,
        epsilon=0.1,
        tolerance=1e-6,
        max_iterations=100,
        check_every=1,
        completion="static",
    )
    assert result.converged.all()
    assert result.iterations_per_problem[0].item() == 1
    assert result.iterations_per_problem.max().item() > 1
