import pytest
import torch

import drainsinkhorn._wide_triton as wide
from drainsinkhorn import solve_batch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _map(cost, a, b, eps, steps):
    f, g = torch.zeros_like(a), torch.zeros_like(b)
    for _ in range(steps):
        f = eps * (a.log() - torch.logsumexp((g[None] - cost) / eps, 1))
        g = eps * (b.log() - torch.logsumexp((f[:, None] - cost) / eps, 0))
    return f, g


def _problems(shapes, seed=5):
    torch.manual_seed(seed)
    costs, a, b = [], [], []
    for n, m in shapes:
        costs.append(torch.rand(n, m, device="cuda") * 3)
        mu = torch.randint(1, 9, (n,), device="cuda").float()   # unnormalized, OTA-style
        nu = torch.rand(m, device="cuda") + 0.5
        nu[::97] = 0                                              # zero-mass long entries
        a.append(mu)
        b.append(nu / nu.sum() * mu.sum())
    return costs, a, b


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("steps", [1, 2, 50])
@pytest.mark.parametrize("launches", ["one", "per-step"])
def test_short_by_long_map_matches_fp64(steps, launches, monkeypatch):
    """Chunked short-by-long updates keep the K-step map for both orientations and mixed shapes,
    in one launch with a barrier between steps and in one launch per step.

    Per-step chunks of 128 give more than one block of partials to combine per problem."""
    if launches == "per-step":
        monkeypatch.setattr(wide, "LOOP_CHUNKS", ())
        monkeypatch.setattr(wide, "CHUNK", 128)
    shapes = [(9, 5000), (33, 21486), (100, 3000), (4100, 17), (21000, 65), (3, 2100)]
    costs, a, b = _problems(shapes)
    eps = torch.tensor([0.1, 0.1, 0.3, 0.1, 0.2, 0.05], device="cuda")
    f, g = wide.fixed_iterations(costs, a, b, eps, steps)
    for i, cost in enumerate(costs):
        f64, g64 = _map(cost.double(), a[i].double(), b[i].double(), eps[i].double(), steps)
        live = torch.isfinite(g64)
        torch.testing.assert_close(f[i].double(), f64, atol=5e-5, rtol=2e-5)
        assert torch.equal(torch.isfinite(g[i]), live)
        torch.testing.assert_close(g[i].double()[live], g64[live], atol=5e-5, rtol=2e-5)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("short_rows", [True, False])
def test_penalized_box_keeps_fp32_plan(short_rows):
    """A box whose costs all carry a 1e6 penalty (label assignment) keeps an accurate FP32 plan:
    unshifted, its potential near 1e6 has FP32 spacing 0.06 and the plan errs by O(1)."""
    torch.manual_seed(3)
    boxes, anchors = 7, 20000
    cost = torch.rand(boxes, anchors, device="cuda") * 3
    cost[:-1] += 1e6 * (torch.rand(boxes - 1, anchors, device="cuda") < 0.97)
    cost[2] += 1e6                                                  # a box with no anchor inside
    a = torch.randint(1, 9, (boxes,), device="cuda").float()
    a[-1] = anchors - a[:-1].sum()                                  # background row takes the rest
    b = torch.ones(anchors, device="cuda")
    if not short_rows:
        cost, a, b = cost.t().contiguous(), b, a
    eps = torch.tensor([0.1], device="cuda")
    f, g, plans = wide.fixed_iterations([cost], [a], [b], eps, 50, plans=True)
    f64, g64 = _map(cost.double(), a.double(), b.double(), 0.1, 50)
    plan64 = ((f64[:, None] + g64[None, :] - cost.double()) / 0.1).exp()
    torch.testing.assert_close(plans[0].double(), plan64, atol=2e-5, rtol=1e-4)


@cuda
@pytest.mark.cuda
def test_refused_single_launch_runs_per_step(monkeypatch):
    """If the driver refuses the cooperative single launch, the call runs one launch per step."""
    costs, a, b = _problems([(9, 22000), (41, 18000)], seed=4)
    eps = torch.full((2,), 0.1, device="cuda")
    f_ref, g_ref = wide.fixed_iterations(costs, a, b, eps, 20)
    monkeypatch.setattr(wide, "_sms", lambda device: 1 << 20)   # claim room for every program
    monkeypatch.setattr(wide, "LOOP_CHUNKS", (128,))             # more programs than can be resident
    monkeypatch.setattr(wide, "_REFUSED", set())
    f, g = wide.fixed_iterations(costs, a, b, eps, 20)
    assert wide._REFUSED == {costs[0].device}
    for i in range(2):
        torch.testing.assert_close(f[i], f_ref[i], atol=5e-5, rtol=2e-5)
        torch.testing.assert_close(g[i][torch.isfinite(g_ref[i])], g_ref[i][torch.isfinite(g_ref[i])], atol=5e-5, rtol=2e-5)


@cuda
@pytest.mark.cuda
def test_public_ragged_route_uses_short_by_long_kernel():
    """Heterogeneous fixed-K label-assignment batches take the chunked route and match the ragged kernels."""
    costs, a, b = _problems([(9, 22000), (41, 18000), (2, 20000)], seed=9)
    result = solve_batch(costs, a, b, 0.1, iterations=50, output="plan")
    assert set(result.backend) == {"triton-wide-fixed"}
    from drainsinkhorn._ragged_triton import fixed_iterations as ragged
    eps = torch.full((3,), 0.1, device="cuda")
    f_old, g_old = ragged(costs, a, b, eps, 50)
    for i in range(3):
        torch.testing.assert_close(result.f[i], f_old[i], atol=5e-5, rtol=2e-5)
        plan = ((result.f[i][:, None] + result.g[i][None] - costs[i]) / 0.1).exp()
        torch.testing.assert_close(result.plan[i], plan, atol=1e-6, rtol=1e-4)
