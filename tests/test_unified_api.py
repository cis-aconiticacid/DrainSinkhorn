"""Public-contract checks against an independent FP64 Sinkhorn recurrence."""

import pytest
import torch

from drainsinkhorn import DrainSinkhorn, DrainSinkhornConfig, SquaredEuclideanGeometry, solve


def reference(cost, a, b, eps, steps):
    c, a, b = cost.double(), a.double(), b.double()
    f, g = torch.zeros_like(a), torch.zeros_like(b)
    for _ in range(steps):
        f = eps * (a.log() - torch.logsumexp((g[:, None, :] - c) / eps, 2))
        g = eps * (b.log() - torch.logsumexp((f[:, :, None] - c) / eps, 1))
    return ((f[:, :, None] + g[:, None, :] - c) / eps).exp()


def test_unified_class_and_function_consumers_and_gradient():
    torch.manual_seed(10)
    c = torch.rand(2, 4, 5, dtype=torch.float64, requires_grad=True)
    solver = DrainSinkhorn(DrainSinkhornConfig(reg=0.7, iterations=5, grad="unroll"))
    r = solver(c)
    a, b = torch.full((2, 4), 0.25), torch.full((2, 5), 0.2)
    # Use exact double-precision masses for the independent recurrence.
    expected = reference(c, a.double().fill_(0.25), b.double().fill_(0.2), 0.7, 5)
    torch.testing.assert_close(r.materialize_plan(), expected)
    values = torch.randn(2, 5, 3, dtype=torch.float64)
    torch.testing.assert_close(r.apply(values), expected @ values)
    scalar = r.compute_transport_cost()
    torch.testing.assert_close(scalar, (expected * c).sum((1, 2)))
    actual_grad = torch.autograd.grad(scalar.sum(), c, retain_graph=True)[0]
    expected_grad = torch.autograd.grad((expected * c).sum(), c)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
    assert r.active_width_trace == ()
    assert not solve(c, iterations=5, grad="detach").f.requires_grad


def test_shared_dense_and_ragged_keep_batch_order():
    c = torch.rand(4, 5, dtype=torch.float64)
    a = torch.rand(3, 4, dtype=torch.float64)
    a /= a.sum(1, keepdim=True)
    r = solve(c, a=a, iterations=5)
    assert r.f.shape == (3, 4)
    torch.testing.assert_close(
        r.materialize_plan(), solve(c.expand(3, -1, -1), a=a, iterations=5).materialize_plan()
    )
    costs = [c, c[:2, :3]]
    r = solve(costs, reg=[0.2, 0.7], iterations=3)
    for i, item in enumerate(r.materialize_plan()):
        torch.testing.assert_close(
            item, solve(costs[i], reg=[0.2, 0.7][i], iterations=3).materialize_plan()
        )


def test_gradient_contract_is_explicit():
    with pytest.raises(ValueError, match="fixed iterations"):
        solve(torch.rand(3, 4), grad="unroll")
    with pytest.raises(ValueError, match="grad must"):
        solve(torch.rand(3, 4), grad="envelope")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("single", [False, True])
def test_prepared_graph_public_replay_and_result_ownership(single):
    torch.manual_seed(805)
    shape = () if single else (2,)
    x = torch.randn(*shape, 19, 3, device="cuda") * .1
    y = torch.randn(*shape, 23, 3, device="cuda") * .1
    geometry = SquaredEuclideanGeometry(x, y)
    solver = DrainSinkhorn(DrainSinkhornConfig(iterations=5, reg=.3, grad="detach"))
    plan = solver.prepare(geometry)
    previous = plan.solve()
    previous_f = previous.f.clone()
    values = torch.randn(*shape, 23, 5, device="cuda")
    a, b = torch.rand(*shape, 19, device="cuda"), torch.rand(*shape, 23, device="cuda")
    a[..., 0], b[..., 0] = 0., 0.
    a, b = a / a.sum(-1, keepdim=True), b / b.sum(-1, keepdim=True)
    actual = plan.solve(a, b, reg=.5)
    expected = solve(geometry, a, b, reg=.5, iterations=5)
    torch.testing.assert_close(actual.f, expected.f)
    torch.testing.assert_close(actual.g, expected.g)
    torch.testing.assert_close(actual.apply(values), expected.apply(values))
    torch.testing.assert_close(previous.f, previous_f, atol=0, rtol=0)
    torch.testing.assert_close(previous.compute_transport_cost(), solver(geometry).compute_transport_cost())
    torch.testing.assert_close(plan.solve().f, previous_f, atol=0, rtol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("iterations", [5, None])
def test_public_shared_geometry_device_plan_and_channel_consumer(iterations):
    from drainsinkhorn._geometry_consumer_triton import _CHANNEL_CHOICES

    torch.manual_seed(809)
    x = torch.randn(1, 19, 5, device="cuda").expand(3, -1, -1) * .1
    y = torch.randn(1, 23, 5, device="cuda").expand(3, -1, -1) * .1
    # Preserve true broadcast storage rather than just equal values.
    x, y = x[:1].expand(3, -1, -1), y[:1].expand(3, -1, -1)
    geometry = SquaredEuclideanGeometry(x, y)
    reg = torch.tensor([.02, .2, 1.], device="cuda")
    options = dict(reg=reg, iterations=iterations, max_iter=12, check_every=3, diagnostics=True)
    reference = solve(geometry, **options)
    actual = solve(geometry, geometry_execution="autotune", **options)
    torch.testing.assert_close(actual.f, reference.f, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actual.g, reference.g, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actual.iterations_per_problem, reference.iterations_per_problem)
    values = torch.randn(3, 23, 67, device="cuda")
    torch.testing.assert_close(actual.apply(values), reference.apply(values), atol=2e-5, rtol=2e-5)
    assert _CHANNEL_CHOICES


@pytest.mark.parametrize(
    "kwargs",
    [
        {"history_policy": "full"},
        {"history_policy": "budgeted", "history_budget_bytes": 0},
        {"geometry_execution": "autotune"},
    ],
)
def test_geometry_only_options_reject_dense_costs(kwargs):
    with pytest.raises(ValueError):
        solve(torch.rand(3, 4), iterations=2, **kwargs)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"history_policy": "unknown"}, "history_policy"),
        ({"geometry_execution": "unknown"}, "geometry_execution"),
        ({"history_policy": "budgeted"}, "history_budget_bytes"),
        ({"history_policy": "budgeted", "history_budget_bytes": -1}, "history_budget_bytes"),
    ],
)
def test_geometry_option_names_and_budget_are_validated(kwargs, message):
    with pytest.raises(ValueError, match=message):
        solve(torch.rand(3, 4), iterations=2, **kwargs)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("n,m", [(17, 23), (65, 129)])
def test_geometry_zero_mass_and_all_consumers(n, m):
    pytest.importorskip("triton")
    torch.manual_seed(42)
    x = torch.randn(2, n, 3, device="cuda") * 0.1
    y = torch.randn(2, m, 3, device="cuda") * 0.1
    a = torch.rand(2, n, device="cuda")
    b = torch.rand(2, m, device="cuda")
    a[:, :3] = 0
    # An entire first column tile has zero support in the streaming case.
    b[:, : 128 if m > 128 else 3] = 0
    a /= a.sum(1, keepdim=True)
    b /= b.sum(1, keepdim=True)
    cost = (x.double()[:, :, None] - y.double()[:, None]).square().sum(-1)
    expected = reference(cost, a, b, 0.5, 100)
    r = solve(SquaredEuclideanGeometry(x, y), a, b, reg=0.5, tol=2e-6, max_iter=100, check_every=5)
    assert r.converged.all()
    if n <= 64:
        assert r.backend == "triton-resident-active"
    else:
        assert r.backend in {"triton-geometry-non-autograd", "triton-geometry-resident-adaptive"}
    assert r.execution_details["geometry_executor"] == r.backend
    plan = r.materialize_plan()
    torch.testing.assert_close(plan.double(), expected, atol=2e-6, rtol=2e-4)
    values = torch.randn(2, m, 3, device="cuda")
    torch.testing.assert_close(
        r.apply(values).double(), expected @ values.double(), atol=3e-6, rtol=2e-4
    )
    torch.testing.assert_close(
        r.compute_transport_cost().double(), (expected * cost).sum((1, 2)), atol=2e-6, rtol=2e-4
    )
    entropy = torch.where(expected > 0, expected * (expected.log() - 1), 0).sum((1, 2))
    torch.testing.assert_close(
        r.compute_regularized_value().double(),
        (expected * cost).sum((1, 2)) + 0.5 * entropy,
        atol=3e-6,
        rtol=2e-4,
    )
    assert r.active_ids_trace == ()


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("iterations", [5, None], ids=["fixed", "adaptive"])
def test_geometry_full_and_checkpoint_history_match_outputs_and_gradients(iterations):
    pytest.importorskip("triton")
    torch.manual_seed(713)
    x0 = torch.randn(2, 7, 2, device="cuda") * 0.15
    y0 = torch.randn(2, 8, 2, device="cuda") * 0.15
    weights = torch.randn(2, 7, 8, device="cuda")

    def run(history_policy):
        x = x0.clone().requires_grad_()
        y = y0.clone().requires_grad_()
        solver = DrainSinkhorn(
            DrainSinkhornConfig(
                reg=0.4,
                tol=1e-4,
                max_iter=12,
                check_every=2,
                iterations=iterations,
                grad="unroll",
                history_policy=history_policy,
            )
        )
        result = solver(SquaredEuclideanGeometry(x, y))
        plan = result.materialize_plan()
        gradients = torch.autograd.grad((plan * weights).sum(), (x, y))
        return result, plan, gradients

    full, full_plan, full_gradients = run("full")
    checkpoint, checkpoint_plan, checkpoint_gradients = run("checkpoint")
    torch.testing.assert_close(full.f, checkpoint.f, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(full.g, checkpoint.g, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(full_plan, checkpoint_plan, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(
        full.iterations_per_problem, checkpoint.iterations_per_problem
    )
    for actual, expected in zip(full_gradients, checkpoint_gradients):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("budget", [0, 1_000_000_000], ids=["low", "high"])
def test_geometry_budgeted_history_preserves_adaptive_depth_and_gradients(budget):
    pytest.importorskip("triton")
    torch.manual_seed(714)
    x0 = torch.randn(2, 6, 2, device="cuda") * 0.15
    y0 = torch.randn(2, 7, 2, device="cuda") * 0.15
    weights = torch.randn(2, 6, 7, device="cuda")

    def run(history_policy, history_budget_bytes=None):
        x = x0.clone().requires_grad_()
        y = y0.clone().requires_grad_()
        result = solve(
            SquaredEuclideanGeometry(x, y),
            reg=0.4,
            tol=1e-4,
            max_iter=10,
            check_every=2,
            grad="unroll",
            history_policy=history_policy,
            history_budget_bytes=history_budget_bytes,
        )
        plan = result.materialize_plan()
        gradients = torch.autograd.grad((plan * weights).sum(), (x, y))
        return result, plan, gradients

    checkpoint, checkpoint_plan, checkpoint_gradients = run("checkpoint")
    budgeted, budgeted_plan, budgeted_gradients = run("budgeted", budget)
    torch.testing.assert_close(
        budgeted.iterations_per_problem, checkpoint.iterations_per_problem
    )
    torch.testing.assert_close(budgeted.f, checkpoint.f, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(budgeted.g, checkpoint.g, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(budgeted_plan, checkpoint_plan, atol=2e-6, rtol=2e-5)
    for actual, expected in zip(budgeted_gradients, checkpoint_gradients):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)


@cuda
@pytest.mark.cuda
def test_geometry_autotune_is_rejected_for_training():
    pytest.importorskip("triton")
    x = torch.rand(1, 5, 2, device="cuda", requires_grad=True)
    y = torch.rand(1, 6, 2, device="cuda", requires_grad=True)
    with pytest.raises(ValueError):
        solve(
            SquaredEuclideanGeometry(x, y),
            iterations=2,
            geometry_execution="autotune",
        )


@cuda
@pytest.mark.cuda
def test_dense_resident_accepts_strides_shared_cost_and_zero_masses():
    pytest.importorskip("triton")
    torch.manual_seed(19)
    c = torch.rand(23, 17, device="cuda").T
    a = torch.rand(3, 17, device="cuda")
    b = torch.rand(3, 23, device="cuda")
    a[:, 0], b[:, 1] = 0, 0
    a /= a.sum(1, keepdim=True)
    b /= b.sum(1, keepdim=True)
    r = solve(c, a, b, reg=0.5, tol=1e-6, max_iter=100, output="plan")
    assert r.backend == "triton-resident-active"
    expected = reference(c.expand(3, -1, -1), a, b, 0.5, 100)
    torch.testing.assert_close(r.plan.double(), expected, atol=2e-6, rtol=2e-4)


@cuda
@pytest.mark.cuda
def test_geometry_single_broadcast_prepared_and_explicit_output():
    pytest.importorskip("triton")
    from drainsinkhorn import prepare_geometry

    x, y = torch.rand(9, 3, device="cuda"), torch.rand(2, 11, 3, device="cuda")
    a = torch.full((9,), 1 / 9, device="cuda")
    problem = SquaredEuclideanGeometry(x, y)
    r = solve(problem, a=a, reg=0.7, output="transport_cost", max_iter=100)
    prepared = prepare_geometry(x[None].expand(2, -1, -1), y, shared_source=True)
    p = solve(prepared, a=a, reg=0.7, max_iter=100)
    torch.testing.assert_close(r.output, p.compute_transport_cost())
    one = solve(SquaredEuclideanGeometry(x, y[0]), a=a, reg=0.7, output="plan")
    assert one.plan.shape == (9, 11)
    torch.testing.assert_close(one.plan, r.materialize_plan()[0])
    assert r._cost.x.stride(0) == 0
    shared = solve(SquaredEuclideanGeometry(x, y[0]), a=a.expand(2, -1), reg=0.7)
    assert shared.f.shape == (2, 9)
    torch.testing.assert_close(shared.materialize_plan()[1], one.plan)
    # Explicit detachment must also work on previously prepared coordinates.
    differentiable = prepare_geometry(x[None].requires_grad_(), y[:1])
    detached = solve(differentiable, reg=0.7, grad="detach")
    torch.testing.assert_close(detached.materialize_plan()[0], one.plan)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("representation", ["resident", "dense", "geometry"])
@pytest.mark.parametrize("completion", ["active", "masked", "static"])
def test_diagnostics_do_not_change_stopping_or_potentials(representation, completion):
    from drainsinkhorn import solve_batch

    torch.manual_seed(57)
    n = 17 if representation == "resident" else 65
    x = torch.randn(3, n, 3, device="cuda") * 0.2
    y = torch.randn(3, n + 2, 3, device="cuda") * 0.2
    cost = (
        SquaredEuclideanGeometry(x, y)
        if representation == "geometry"
        else (x[:, :, None] - y[:, None]).square().sum(-1)
    )
    eps = torch.tensor([0.03, 0.2, 0.7], device="cuda")
    options = dict(
        epsilon=eps, tolerance=1e-5, max_iterations=21, check_every=4, completion=completion
    )
    traced = solve_batch(cost, diagnostics=True, **options)
    quiet = solve_batch(cost, diagnostics=False, **options)
    for name in ("f", "g", "iterations_per_problem", "converged", "residual"):
        torch.testing.assert_close(getattr(quiet, name), getattr(traced, name))
    assert traced.active_width_trace
    assert quiet.active_width_trace == quiet.active_ids_trace == ()


@cuda
@pytest.mark.cuda
def test_default_finite_unroll_noncontiguous_cost_gradient():
    torch.manual_seed(91)
    c = torch.rand(2, 23, 17, device="cuda").transpose(1, 2).requires_grad_()
    r = solve(c, reg=0.7, iterations=5, grad="unroll", output="plan")
    ref_c = c.detach().double().requires_grad_()
    a = torch.full((2, 17), 1 / 17, device="cuda")
    b = torch.full((2, 23), 1 / 23, device="cuda")
    expected = reference(ref_c, a, b, 0.7, 5)
    w = torch.randn_like(c)
    (actual_grad,) = torch.autograd.grad((r.plan * w).sum(), c)
    (expected_grad,) = torch.autograd.grad((expected * w.double()).sum(), ref_c)
    torch.testing.assert_close(r.plan.double(), expected, atol=3e-6, rtol=5e-5)
    torch.testing.assert_close(actual_grad.double(), expected_grad, atol=5e-5, rtol=5e-4)
    assert r.backend == "triton-resident-fixed"
