import pytest
import torch

pytest.importorskip("triton")
from drainsinkhorn import solve_batch

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


@pytest.mark.parametrize("iterations", [0, 5])
@pytest.mark.parametrize("output", ["potentials", "plan", "transport_cost", "regularized_value"])
def test_ragged_fixed_matches_independent_double_mapping(iterations, output):
    torch.manual_seed(94)
    shapes = [(96, 4), (80, 2), (112, 5), (17, 137), (137, 17)]
    costs, a, b = [], [], []
    for n, m in shapes:
        costs.append(torch.rand(m, n, device="cuda").T)
        aa, bb = torch.rand(n, device="cuda"), torch.rand(m, device="cuda")
        aa[0] = 0
        if m == 137:
            bb[:128] = 0  # Entire first reduction tile has zero mass.
        a.append(aa / aa.sum())
        b.append(bb / bb.sum())
    eps = torch.tensor([0.1, 0.3, 0.5, 0.2, 0.4], device="cuda")
    result = solve_batch(costs, a, b, eps, iterations=iterations, output=output)
    assert result.backend == ("triton-ragged-fixed",) * len(shapes)
    assert result.iterations_per_problem.tolist() == [iterations] * len(shapes)
    for i, cost in enumerate(costs):
        c, aa, bb, epsilon = cost.double(), a[i].double(), b[i].double(), eps[i].double()
        f, g = torch.zeros_like(aa), torch.zeros_like(bb)
        for _ in range(iterations):
            f = epsilon * (aa.log() - torch.logsumexp((g[None] - c) / epsilon, 1))
            g = epsilon * (bb.log() - torch.logsumexp((f[:, None] - c) / epsilon, 0))
        plan = ((f[:, None] + g[None] - c) / epsilon).exp()
        torch.testing.assert_close(result.f[i].double(), f, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(result.g[i].double(), g, atol=2e-5, rtol=2e-5)
        row, col = (plan.sum(1) - aa).abs().sum(), (plan.sum(0) - bb).abs().sum()
        torch.testing.assert_close(result.residual[i].double(), torch.maximum(row, col), atol=2e-4, rtol=2e-5)
        if output == "potentials":
            assert result.output[i][0] is result.f[i] or torch.equal(result.output[i][0], result.f[i])
        else:
            expected = plan
            if output == "transport_cost":
                expected = (plan * c).sum()
            if output == "regularized_value":
                expected = torch.where(plan > 0, plan * (c + epsilon * (plan.log() - 1)), 0).sum()
            torch.testing.assert_close(result.output[i].double(), expected, atol=2e-4, rtol=3e-5)


def test_ragged_dispatch_preserves_differentiable_path_and_explicit_control():
    costs = [torch.rand(3, 5, device="cuda", requires_grad=True),
             torch.rand(7, 2, device="cuda", requires_grad=True)]
    with pytest.raises(ValueError, match="no gradients"):
        solve_batch(costs, iterations=3, specialization="ragged")
    result = solve_batch(costs, iterations=3, output="regularized_value")
    sum(result.output).backward()
    assert all(torch.isfinite(c.grad).all() for c in costs)
    controls = solve_batch([c.detach() for c in costs], iterations=3, specialization="shape_grouped")
    # Each shape group takes the default fixed-K backend for its size.
    assert all(name == "triton-resident-fixed" for name in controls.backend)


@pytest.mark.parametrize("iterations", [5, 50])
def test_long_ragged_reductions_both_axes_and_zero_mass_segment(iterations):
    """Real OTA aspect ratio plus a mixed batch, checked against FP64 updates."""
    torch.manual_seed(95)
    shapes = [(5, 21486), (21486, 5), (17, 23)]
    costs, a, b = [], [], []
    for n, m in shapes:
        costs.append(torch.rand(m, n, device="cuda").T)
        aa, bb = torch.rand(n, device="cuda"), torch.rand(m, device="cuda")
        if n > 2048:
            aa[:512] = 0
        if m > 2048:
            bb[:512] = 0
        a.append(aa / aa.sum())
        b.append(bb / bb.sum())
    eps = torch.tensor([0.1, 0.3, 0.2], device="cuda")
    result = solve_batch(costs, a, b, eps, iterations=iterations, output="plan")
    for i, cost in enumerate(costs):
        c, aa, bb, e = cost.double(), a[i].double(), b[i].double(), eps[i].double()
        f, g = torch.zeros_like(aa), torch.zeros_like(bb)
        for _ in range(iterations):
            f = e * (aa.log() - torch.logsumexp((g[None] - c) / e, 1))
            g = e * (bb.log() - torch.logsumexp((f[:, None] - c) / e, 0))
        torch.testing.assert_close(result.f[i].double(), f, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(result.g[i].double(), g, atol=2e-5, rtol=2e-5)
        expected = ((f[:, None] + g[None] - c) / e).exp()
        torch.testing.assert_close(result.plan[i].double(), expected, atol=2e-6, rtol=2e-4)
