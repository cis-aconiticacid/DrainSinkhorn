import pytest
import torch

import drainsinkhorn._resident_triton as resident
from drainsinkhorn import solve

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _reference(cost, a, b, eps, steps):
    f, g = torch.zeros_like(a), torch.zeros_like(b)
    neg = torch.tensor(-float("inf"), dtype=a.dtype, device=a.device)
    for _ in range(steps):
        f = torch.where(a > 0, eps[:, None] * (torch.log(a.clamp_min(1e-300)) - torch.logsumexp(
            (g[:, None, :] - cost) / eps[:, None, None], 2)), neg)
        g = torch.where(b > 0, eps[:, None] * (torch.log(b.clamp_min(1e-300)) - torch.logsumexp(
            (f[:, :, None] - cost) / eps[:, None, None], 1)), neg)
    return f, g


def _problem(batch, n, m, zero_rows):
    torch.manual_seed(7)
    cost = torch.randn(batch, n, m, device="cuda") * 0.3
    a = torch.rand(batch, n, device="cuda") + 0.1
    b = torch.rand(batch, m, device="cuda") + 0.1
    if zero_rows:
        a[::7, 0] = 0
    a /= a.sum(1, keepdim=True)
    b /= b.sum(1, keepdim=True)
    eps = torch.rand(batch, device="cuda") * 0.2 + 0.05
    return cost, a, b, eps


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(1000, 4, 4), (777, 8, 8), (333, 5, 7), (65, 3, 33),
                                   (129, 16, 16), (50, 64, 64)])
def test_packed_fixed_map_matches_fp64_forward_and_gradients(shape):
    """Packed fixed-K resident kernels keep the K-step map and all four input gradients."""
    batch, n, m = shape
    zero_rows = batch % 2 == 0
    cost, a, b, eps = _problem(batch, n, m, zero_rows)
    w1, w2 = torch.randn(batch, n, device="cuda"), torch.randn(batch, m, device="cuda")

    def loss(f, g, x1, x2):
        return (torch.where(torch.isfinite(f), f, 0) * x1).sum() + (
            torch.where(torch.isfinite(g), g, 0) * x2).sum()

    ref_inputs = [t.double().clone().requires_grad_() for t in (cost, a, b, eps)]
    f64, g64 = _reference(*ref_inputs, 20)
    ref_grads = torch.autograd.grad(loss(f64, g64, w1.double(), w2.double()), ref_inputs)
    inputs = [t.clone().requires_grad_() for t in (cost, a, b, eps)]
    f, g = resident.finite_k_resident(*inputs, 20)
    grads = torch.autograd.grad(loss(f, g, w1, w2), inputs)
    assert torch.equal(torch.isinf(f), torch.isinf(f64))
    finite = torch.isfinite(f64)
    torch.testing.assert_close(f[finite].double(), f64[finite], atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(g.double(), g64, atol=2e-5, rtol=1e-5)
    checked = grads if not zero_rows else grads[:3]  # the FP64 epsilon gradient is NaN at zero mass
    for actual, expected in zip(checked, ref_grads):
        assert ((actual.double() - expected).norm() / expected.norm()).item() < 2e-5


@cuda
@pytest.mark.cuda
def test_packed_and_one_problem_per_program_agree():
    """Changing the pack width changes only floating-point reduction order."""
    cost, a, b, eps = _problem(300, 5, 7, zero_rows=True)
    packed = resident.finite_k_resident(cost, a, b, eps, 20)
    old = resident._PACK_ELEMENTS
    resident._PACK_ELEMENTS = 1
    try:
        single = resident.finite_k_resident(cost, a, b, eps, 20)
    finally:
        resident._PACK_ELEMENTS = old
    for x, y in zip(packed, single):
        assert torch.equal(torch.isinf(x), torch.isinf(y))
        torch.testing.assert_close(x[torch.isfinite(y)], y[torch.isfinite(y)], atol=2e-6, rtol=1e-6)


@cuda
@pytest.mark.cuda
def test_public_fixed_small_route_residuals_and_validation():
    """Fixed-K small dense solves use the resident map, report exact residuals, and still validate."""
    cost, a, b, eps = _problem(1000, 4, 4, zero_rows=False)
    result = solve(cost, a, b, reg=eps, iterations=20, output="plan")
    assert result.backend == "triton-resident-fixed"
    row = (result.plan.sum(2) - a).abs().sum(1)
    column = (result.plan.sum(1) - b).abs().sum(1)
    torch.testing.assert_close(result.row_residual, row, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(result.column_residual, column, atol=1e-6, rtol=1e-5)
    bad = a.clone()
    bad[5, 1] = -bad[5, 1]
    with pytest.raises(ValueError, match="nonnegative"):
        solve(cost, bad, b, reg=eps, iterations=20)
    bad = a.clone()
    bad[9, 0] += 0.5
    with pytest.raises(ValueError, match="equal source and target mass"):
        solve(cost, bad, b, reg=eps, iterations=20)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(4, 9, 512), (3, 33, 2048)])
def test_short_side_rectangular_fixed_route_matches_fp64(shape):
    """Small-by-large fixed-K problems use the resident map and keep FP64-level gradients."""
    batch, n, m = shape
    torch.manual_seed(3)
    cost = torch.rand(batch, n, m, device="cuda")
    a = torch.rand(batch, n, device="cuda") + 0.1
    a /= a.sum(1, keepdim=True)
    b = torch.full((batch, m), 1 / m, device="cuda")
    eps = torch.full((batch,), 0.1, device="cuda")
    w1, w2 = torch.randn(batch, n, device="cuda"), torch.randn(batch, m, device="cuda")
    ref_cost = cost.double().requires_grad_()
    f64, g64 = _reference(ref_cost, a.double(), b.double(), eps.double(), 50)
    (ref_grad,) = torch.autograd.grad((f64 * w1.double()).sum() + (g64 * w2.double()).sum(), ref_cost)
    x = cost.clone().requires_grad_()
    result = solve(x, a, b, reg=eps, iterations=50, grad="unroll")
    assert result.backend == "triton-resident-fixed"
    (grad,) = torch.autograd.grad((result.f * w1).sum() + (result.g * w2).sum(), x)
    torch.testing.assert_close(result.f.double(), f64, atol=2e-5, rtol=1e-5)
    assert ((grad.double() - ref_grad).norm() / ref_grad.norm()).item() < 2e-5


@cuda
@pytest.mark.cuda
def test_unvalidated_fixed_route_is_sync_free_and_graph_capturable():
    """validate=False removes the only host synchronization of fixed-K dense solves."""
    cost, a, b, _ = _problem(1000, 4, 4, zero_rows=False)
    reference = solve(cost, a, b, reg=0.1, iterations=20, output="plan").plan
    x = cost.clone().requires_grad_()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        result = solve(x, a, b, reg=0.1, iterations=20, output="plan", validate=False)
        result.plan.square().sum().backward()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    assert result.backend == "triton-resident-fixed"
    torch.testing.assert_close(result.plan.detach(), reference, atol=0, rtol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        solve(cost, a, b, reg=0.1, iterations=20, output="plan", validate=False)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = solve(cost, a, b, reg=0.1, iterations=20, output="plan", validate=False).plan
    graph.replay()
    torch.testing.assert_close(captured, reference, atol=0, rtol=0)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(1000, 4, 4), (777, 8, 8), (333, 5, 7)])
def test_fused_plan_route_matches_fp64_plan_and_gradients(shape):
    """The plan written in the forward epilogue and the plan-adjoint prologue keep the exact map."""
    batch, n, m = shape
    cost, a, b, eps = _problem(batch, n, m, zero_rows=batch % 2 == 0)
    up_plan = torch.randn(batch, n, m, device="cuda")
    up_f = torch.randn(batch, n, device="cuda")

    def loss(plan, f):
        return (plan * up_plan).sum() + (torch.where(torch.isfinite(f), f, 0) * up_f).sum()

    ref_inputs = [t.double().clone().requires_grad_() for t in (cost, a, b, eps)]
    f64, g64 = _reference(*ref_inputs, 20)
    plan64 = torch.exp((f64[:, :, None] + g64[:, None, :] - ref_inputs[0]) / ref_inputs[3][:, None, None])
    ref_grads = torch.autograd.grad(loss(plan64, f64), ref_inputs)
    inputs = [t.clone().requires_grad_() for t in (cost, a, b, eps)]
    result = solve(inputs[0], inputs[1], inputs[2], reg=inputs[3], iterations=20, output="plan")
    assert result.backend == "triton-resident-fixed"
    grads = torch.autograd.grad(loss(result.plan, result.f), inputs)
    torch.testing.assert_close(result.plan.double(), plan64, atol=2e-6, rtol=1e-5)
    row = (result.plan.sum(2) - a).abs().sum(1)
    torch.testing.assert_close(result.row_residual, row, atol=1e-6, rtol=1e-5)
    checked = grads if batch % 2 else grads[:3]  # the FP64 epsilon gradient is NaN at zero mass
    for actual, expected in zip(checked, ref_grads):
        assert ((actual.double() - expected).norm() / expected.norm()).item() < 2e-5
