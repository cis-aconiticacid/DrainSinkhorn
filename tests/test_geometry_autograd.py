"""Independent FP64 derivatives of the same finite geometry iteration map."""

import pytest
import torch

from drainsinkhorn import SquaredEuclideanGeometry, solve, solve_batch

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA required",
    ),
]


def oracle(x, y, a, b, eps, depths):
    cost = (x[:, :, None] - y[:, None]).square().sum(-1)
    f, g = torch.zeros_like(a), torch.zeros_like(b)
    for step in range(1, int(depths.max()) + 1):
        nf = eps[:, None] * (
            a.log() - torch.logsumexp((g[:, None] - cost) / eps[:, None, None], dim=2)
        )
        ng = eps[:, None] * (
            b.log() - torch.logsumexp((nf[:, :, None] - cost) / eps[:, None, None], dim=1)
        )
        active = (depths >= step)[:, None]
        f, g = torch.where(active, nf, f), torch.where(active, ng, g)
    plan = ((f[:, :, None] + g[:, None] - cost) / eps[:, None, None]).exp()
    return cost, f, g, plan


@pytest.mark.parametrize("dimension,directions", [(2, 1), (3, 7)])
def test_public_transport_jvp_matches_fp64_finite_map(dimension, directions):
    from drainsinkhorn import transport_cost_jvp

    torch.manual_seed(806)
    x = torch.randn(2, 19, dimension, device="cuda") * .2
    y = torch.randn(2, 23, dimension, device="cuda") * .2
    a, b = torch.rand(2, 19, device="cuda") + .1, torch.rand(2, 23, device="cuda") + .1
    a, b = a / a.sum(-1, keepdim=True), b / b.sum(-1, keepdim=True)
    eps = torch.tensor([.3, .6], device="cuda")
    inputs = (x, y, a, b, eps)
    tangents = tuple(torch.randn((*t.shape, directions), device="cuda") * .02 for t in inputs)
    value, jvp = transport_cost_jvp(
        SquaredEuclideanGeometry(x, y), *tangents[:2], a, b, reg=eps,
        a_tangent=tangents[2], b_tangent=tangents[3], reg_tangent=tangents[4], iterations=5,
    )
    leaves = tuple(t.double().requires_grad_() for t in inputs)
    c, _, _, plan = oracle(*leaves, torch.full((2,), 5, device="cuda"))
    expected = (c * plan).sum((1, 2))
    gradients = torch.autograd.grad(expected.sum(), leaves)
    derivative = sum((g[..., None] * t.double()).reshape(2, -1, directions).sum(1)
                     for g, t in zip(gradients, tangents))
    torch.testing.assert_close(value.double(), expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(jvp.double(), derivative, atol=2e-6, rtol=2e-4)


def select_history_path(monkeypatch, full_history):
    if not full_history:
        return
    from functools import partial

    from drainsinkhorn import _geometry_autograd_triton as geometry_autograd

    monkeypatch.setattr(
        geometry_autograd,
        "differentiable_geometry_solve",
        partial(geometry_autograd.differentiable_geometry_solve, _full_history=True),
    )


@pytest.mark.parametrize(
    "kind", ["potentials", "plan", "transport_cost", "regularized_value", "apply", "row"]
)
@pytest.mark.parametrize("steps", [0, 1, 7])
@pytest.mark.parametrize("full_history", [False, True])
def test_finite_geometry_derivatives(kind, steps, full_history, monkeypatch):
    pytest.importorskip("triton")
    select_history_path(monkeypatch, full_history)
    torch.manual_seed(42)
    # Non-square, partial tiles, multiple feature/value tiles, shared X.
    x = (torch.randn(35, 17, device="cuda").T * 0.12).detach().requires_grad_()
    y = (torch.randn(2, 37, 35, device="cuda") * 0.12).requires_grad_()
    a = torch.rand(2, 17, device="cuda").add_(0.1)
    b = torch.rand(2, 37, device="cuda").add_(0.1)
    a = (a / a.sum(1, keepdim=True)).requires_grad_()
    b = (b / b.sum(1, keepdim=True)).requires_grad_()
    eps = torch.tensor([0.4, 0.8], device="cuda", requires_grad=True)
    v = torch.randn(2, 37, 33, device="cuda", requires_grad=True)
    inputs = (x, y, a, b, eps, v)
    refs = tuple(t.detach().double().requires_grad_() for t in inputs)
    xx, yy, aa, bb, ee, vv = refs
    c, f, g, p = oracle(
        xx.expand(2, -1, -1), yy, aa, bb, ee, torch.full((2,), steps, device="cuda")
    )
    result = solve(SquaredEuclideanGeometry(x, y), a, b, reg=eps, iterations=steps, grad="unroll")
    assert result.backend == "triton-geometry-unroll"
    if kind == "potentials":
        actual, expected = torch.cat((result.f, result.g), 1), torch.cat((f, g), 1)
    elif kind == "plan":
        actual, expected = result.materialize_plan(), p
    elif kind == "transport_cost":
        actual, expected = result.compute_transport_cost(), (p * c).sum((1, 2))
    elif kind == "regularized_value":
        actual = result.compute_regularized_value()
        expected = (p * c + ee[:, None, None] * p * (p.log() - 1)).sum((1, 2))
    else:
        actual = result.apply(v, normalization="row" if kind == "row" else None)
        expected = (p / p.sum(-1, keepdim=True) if kind == "row" else p) @ vv
    torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=3e-4)
    weights = torch.randn_like(actual)
    actual_grads = torch.autograd.grad((actual * weights).sum(), inputs, allow_unused=True)
    reference_loss = (expected * weights.double()).sum()
    expected_grads = (
        torch.autograd.grad(reference_loss, refs, allow_unused=True)
        if reference_loss.requires_grad
        else (None,) * len(refs)
    )
    for got, want in zip(actual_grads, expected_grads):
        if want is None:
            assert got is None or torch.count_nonzero(got) == 0
        else:
            torch.testing.assert_close(got.double(), want, atol=4e-5, rtol=1e-3)
    assert result.plan is None


@pytest.mark.parametrize("target", ["x", "y", "a", "b", "eps", "v"])
@pytest.mark.parametrize("normalization", [None, "row"])
def test_partial_geometry_apply_gradients(target, normalization):
    pytest.importorskip("triton")
    torch.manual_seed(314)
    batch, n, m, dimension, channels = 2, 17, 37, 3, 5
    base_x = torch.randn(batch, n, dimension, device="cuda") * 0.12
    base_y = torch.randn(batch, m, dimension, device="cuda") * 0.12
    base_a = torch.rand(batch, n, device="cuda") + 0.1
    base_a = base_a / base_a.sum(1, keepdim=True)
    base_b = torch.rand(batch, m, device="cuda") + 0.1
    base_b = base_b / base_b.sum(1, keepdim=True)
    base_eps = torch.tensor([0.4, 0.8], device="cuda")
    base_v = torch.randn(batch, m, channels, device="cuda")
    names = ("x", "y", "a", "b", "eps", "v")
    inputs = tuple(
        value.detach().requires_grad_(name == target)
        for name, value in zip(names, (base_x, base_y, base_a, base_b, base_eps, base_v))
    )
    x, y, a, b, eps, v = inputs
    result = solve(
        SquaredEuclideanGeometry(x, y),
        a,
        b,
        reg=eps,
        iterations=3,
        grad="unroll",
    )
    expected_backend = (
        "triton-geometry-non-autograd" if target == "v" else "triton-geometry-unroll"
    )
    assert result.backend == expected_backend
    actual = result.apply(v, normalization=normalization)

    refs = tuple(value.detach().double().requires_grad_(name == target)
                 for name, value in zip(names, (x, y, a, b, eps, v)))
    xx, yy, aa, bb, ee, vv = refs
    depths = torch.full((batch,), 3, device="cuda")
    _, _, _, plan = oracle(xx, yy, aa, bb, ee, depths)
    expected = (plan / plan.sum(-1, keepdim=True) if normalization == "row" else plan) @ vv
    weights = torch.randn(batch, n, channels, device="cuda")
    torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=3e-4)
    (actual_grad,) = torch.autograd.grad(
        (actual * weights).sum(), (inputs[names.index(target)],)
    )
    (expected_grad,) = torch.autograd.grad(
        (expected * weights.double()).sum(), (refs[names.index(target)],)
    )
    torch.testing.assert_close(actual_grad.double(), expected_grad, atol=4e-5, rtol=1e-3)


def test_v_only_geometry_apply_gradient_with_zero_marginals():
    pytest.importorskip("triton")
    torch.manual_seed(315)
    batch, n, m, dimension, channels = 2, 17, 37, 3, 5
    x = torch.randn(batch, n, dimension, device="cuda") * 0.12
    y = torch.randn(batch, m, dimension, device="cuda") * 0.12
    a = torch.rand(batch, n, device="cuda") + 0.1
    b = torch.rand(batch, m, device="cuda") + 0.1
    a[:, 0] = 0
    b[:, :2] = 0
    a = a / a.sum(1, keepdim=True)
    b = b / b.sum(1, keepdim=True)
    eps = torch.tensor([0.4, 0.8], device="cuda")
    with torch.no_grad():
        result = solve(
            SquaredEuclideanGeometry(x, y),
            a,
            b,
            reg=eps,
            iterations=3,
            grad="unroll",
        )
    assert result.backend == "triton-geometry-non-autograd"
    v = torch.randn(batch, m, channels, device="cuda", requires_grad=True)
    actual = result.apply(v)

    xx, yy = x.double(), y.double()
    aa, bb, ee = a.double(), b.double(), eps.double()
    vv = v.detach().double().requires_grad_()
    depths = torch.full((batch,), 3, device="cuda")
    _, _, _, plan = oracle(xx, yy, aa, bb, ee, depths)
    expected = plan @ vv
    weights = torch.randn(batch, n, channels, device="cuda")
    torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=3e-4)
    (actual_grad,) = torch.autograd.grad((actual * weights).sum(), v)
    (expected_grad,) = torch.autograd.grad((expected * weights.double()).sum(), vv)
    torch.testing.assert_close(actual_grad.double(), expected_grad, atol=4e-5, rtol=1e-3)


@pytest.mark.parametrize("completion", ["active", "masked", "static"])
@pytest.mark.parametrize("full_history", [False, True])
def test_adaptive_geometry_replays_executed_path(completion, full_history, monkeypatch):
    pytest.importorskip("triton")
    select_history_path(monkeypatch, full_history)
    torch.manual_seed(9)
    x = (torch.randn(3, 19, 3, device="cuda") * 0.4).requires_grad_()
    y = (torch.randn(3, 23, 3, device="cuda") * 0.4).requires_grad_()
    eps = torch.tensor([0.04, 0.3, 1.2], device="cuda", requires_grad=True)
    a, b = torch.full((3, 19), 1 / 19, device="cuda"), torch.full((3, 23), 1 / 23, device="cuda")
    result = solve_batch(
        SquaredEuclideanGeometry(x, y),
        a,
        b,
        eps,
        completion=completion,
        tolerance=1e-4,
        check_every=2,
        max_iterations=40,
        diagnostics=True,
    )
    if completion == "static":
        assert result.active_width_trace
        depths = torch.full_like(
            result.iterations_per_problem, len(result.active_width_trace) - 1
        )
    else:
        depths = result.iterations_per_problem
        assert depths.unique().numel() > 1
    if completion == "static":
        assert depths.unique().numel() == 1
    xx, yy, ee = (t.detach().double().requires_grad_() for t in (x, y, eps))
    c, f, g, p = oracle(xx, yy, a.double(), b.double(), ee, depths)
    # Y is both matching geometry and transported values: both paths must add.
    actual = result.apply(y, normalization="row")
    expected = (p / p.sum(-1, keepdim=True)) @ yy
    weights = torch.randn_like(actual)
    torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=5e-4)
    got = torch.autograd.grad((actual * weights).sum(), (x, y, eps))
    want = torch.autograd.grad((expected * weights.double()).sum(), (xx, yy, ee))
    for g1, g2 in zip(got, want):
        torch.testing.assert_close(g1.double(), g2, atol=8e-5, rtol=2e-3)


@pytest.mark.parametrize("completion", ["active", "masked", "static"])
@pytest.mark.parametrize("full_history", [False, True])
def test_adaptive_full_history_direct_f_cotangent_with_cap_survivors(
    completion, full_history, monkeypatch
):
    pytest.importorskip("triton")
    select_history_path(monkeypatch, full_history)
    torch.manual_seed(173)
    x0 = torch.randn(3, 19, 3, device="cuda") * 0.4
    y0 = torch.randn(3, 23, 3, device="cuda") * 0.4
    # Lane zero has an exact zero-cost geometry and passes after one sweep.
    x0[0].zero_()
    y0[0].zero_()
    x, y = x0.requires_grad_(), y0.requires_grad_()
    eps = torch.tensor([0.2, 0.03, 0.03], device="cuda", requires_grad=True)
    a = torch.full((3, 19), 1 / 19, device="cuda")
    b = torch.full((3, 23), 1 / 23, device="cuda")
    result = solve_batch(
        SquaredEuclideanGeometry(x, y),
        a,
        b,
        eps,
        completion=completion,
        tolerance=1e-4,
        check_every=1,
        max_iterations=2,
        diagnostics=True,
    )

    expected_first_passage = torch.tensor([1, 2, 2], device="cuda")
    torch.testing.assert_close(
        result.iterations_per_problem, expected_first_passage, rtol=0, atol=0
    )
    assert bool(result.converged[0])
    assert not bool(result.converged[1:].any())
    if completion == "static":
        assert result.active_width_trace
        executed_depth = len(result.active_width_trace) - 1
        assert executed_depth == 2
        depths = torch.full_like(result.iterations_per_problem, executed_depth)
    else:
        depths = result.iterations_per_problem
        assert depths.unique().numel() > 1

    xx, yy, ee = (t.detach().double().requires_grad_() for t in (x, y, eps))
    aa, bb = a.detach().double(), b.detach().double()
    _, expected_f, expected_g, _ = oracle(xx, yy, aa, bb, ee, depths)
    torch.testing.assert_close(result.f.double(), expected_f, atol=2e-5, rtol=5e-4)
    torch.testing.assert_close(result.g.double(), expected_g, atol=2e-5, rtol=5e-4)

    f_cotangent = torch.randn_like(result.f)
    actual_grads = torch.autograd.grad(
        (result.f * f_cotangent).sum(), (x, y, eps)
    )
    expected_grads = torch.autograd.grad(
        (expected_f * f_cotangent.double()).sum(), (xx, yy, ee)
    )
    for got, want in zip(actual_grads, expected_grads):
        torch.testing.assert_close(got.double(), want, atol=8e-5, rtol=2e-3)


def test_no_grad_and_zero_mass_contract():
    x = torch.rand(1, 5, 3, device="cuda", requires_grad=True)
    y = torch.rand(1, 7, 3, device="cuda", requires_grad=True)
    with torch.no_grad():
        result = solve(SquaredEuclideanGeometry(x, y), iterations=2)
        assert not result.apply(y).requires_grad
    a = torch.tensor([[0.0, 0.25, 0.25, 0.25, 0.25]], device="cuda")
    with pytest.raises(ValueError, match="strictly positive"):
        solve(SquaredEuclideanGeometry(x, y), a=a, iterations=2)


def test_active_permutation_and_checkpoint_storage():
    torch.manual_seed(91)
    x = (torch.randn(13, 3, device="cuda") * 0.3).requires_grad_()
    y = (torch.randn(3, 21, 3, device="cuda") * 0.3).requires_grad_()
    eps = torch.tensor([0.03, 0.2, 1.0], device="cuda")
    weights = torch.randn(3, 13, 3, device="cuda")
    kwargs = dict(tol=1e-5, max_iter=31, check_every=2, grad="unroll")

    def evaluate(xx, yy, ee, ww):
        r = solve(SquaredEuclideanGeometry(xx, yy), reg=ee, **kwargs)
        z = r.apply(yy, normalization="row")
        grads = torch.autograd.grad((z * ww).sum(), (xx, yy))
        return z.detach(), grads, r.iterations_per_problem

    out, (dx, dy), depths = evaluate(x, y, eps, weights)
    order = torch.tensor([2, 0, 1], device="cuda")
    px, py = x.detach().requires_grad_(), y.detach()[order].requires_grad_()
    po, (pdx, pdy), pd = evaluate(px, py, eps[order], weights[order])
    torch.testing.assert_close(po, out[order], atol=2e-5, rtol=5e-4)
    torch.testing.assert_close(pdx, dx, atol=3e-5, rtol=1e-3)
    torch.testing.assert_close(pdy, dy[order], atol=3e-5, rtol=1e-3)
    assert torch.equal(pd, depths[order])
    sum_dx = torch.zeros_like(dx)
    for i in range(3):
        xx, yy = x.detach().requires_grad_(), y.detach()[i : i + 1].requires_grad_()
        so, (sdx, sdy), sd = evaluate(xx, yy, eps[i : i + 1], weights[i : i + 1])
        torch.testing.assert_close(so, out[i : i + 1], atol=2e-5, rtol=5e-4)
        torch.testing.assert_close(sdy, dy[i : i + 1], atol=3e-5, rtol=1e-3)
        assert torch.equal(sd, depths[i : i + 1])
        sum_dx += sdx
    torch.testing.assert_close(sum_dx, dx, atol=3e-5, rtol=1e-3)

    saved = []

    def pack(t):
        saved.append(tuple(t.shape))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        r = solve(SquaredEuclideanGeometry(x, y), reg=0.2, iterations=25)
        r.apply(y).sum().backward()
    assert (3, 13, 21) not in saved  # neither cost nor plan saved for reverse
    # g checkpoints at 0,5,...25, not every forward step.
    assert saved.count((3, 21)) < 15


@pytest.mark.parametrize("adaptive", [False, True])
def test_budgeted_saved_g_replay_matches_full_history(adaptive):
    """Intermediate budgets must preserve terminal-f and coordinate VJPs."""
    torch.manual_seed(2104)
    x = (torch.randn(2, 17, 3, device="cuda") * .1).requires_grad_()
    y = (torch.randn(2, 23, 3, device="cuda") * .1).requires_grad_()
    eps = torch.tensor([.015, .2], device="cuda", requires_grad=True)
    weight = torch.randn(2, 17, device="cuda")
    options = dict(reg=eps, iterations=None if adaptive else 7,
                   check_every=3, max_iter=11, tol=1e-5)
    def run(policy):
        result = solve(SquaredEuclideanGeometry(x, y), history_policy=policy,
                       history_budget_bytes=4 * 2 * 23 * 6 if policy == "budgeted" else None,
                       **options)
        loss = (result.f * weight).sum() + result.apply(y, normalization="row").square().sum()
        grads = torch.autograd.grad(loss, (x, y, eps))
        return result, grads
    reference, expected = run("full")
    result, actual = run("budgeted")
    torch.testing.assert_close(result.f, reference.f)
    torch.testing.assert_close(result.g, reference.g)
    assert torch.equal(result.iterations_per_problem, reference.iterations_per_problem)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=5e-5, rtol=2e-3)
