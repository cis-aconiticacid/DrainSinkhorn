"""Check resident retirement against an independent double precision solver."""
import pytest
import torch

pytest.importorskip('triton')
from drainsinkhorn import SquaredEuclideanGeometry, solve_batch
from drainsinkhorn._geometry_triton import prepare_geometry, materialize_small_cost

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('n,m,d,shared', [(1, 1, 1, False), (16, 16, 4, False),
                                      (17, 23, 7, False), (32, 32, 3, True),
                                      (64, 47, 4, False), (64, 64, 3, True)])
def test_small_geometry_retirement_and_final_state(n, m, d, shared):
    torch.manual_seed(927)
    batch = 8
    x = torch.randn(1 if shared else batch, n, d, device='cuda') * .15
    y = torch.randn(1 if shared else batch, m, d, device='cuda') * .15
    x, y = x.expand(batch, -1, -1), y.expand(batch, -1, -1)
    a, b = torch.rand(batch, n, device='cuda') + .1, torch.rand(batch, m, device='cuda') + .1
    a, b = a / a.sum(1, keepdim=True), b / b.sum(1, keepdim=True)
    # Include tiny positive padding masses and heterogeneous regularization.
    if n > 1:
        a[:, -1] = 1e-8
        a /= a.sum(1, keepdim=True)
    eps = torch.linspace(.01, .2, batch, device='cuda')
    geometry = prepare_geometry(x, y, shared_source=True) if shared else SquaredEuclideanGeometry(x, y)
    if shared:
        c = materialize_small_cost(geometry)
        assert c.stride(0) == 0
        assert c.untyped_storage().nbytes() == n * m * 4
    result = solve_batch(geometry, a, b, eps, tolerance=2e-4, max_iterations=53, check_every=5)
    assert result.backend == 'triton-resident-active'
    cost = (x.double()[:, :, None] - y.double()[:, None, :]).square().sum(-1)
    f, g = torch.zeros_like(a, dtype=torch.float64), torch.zeros_like(b, dtype=torch.float64)
    # Compare every problem at precisely its own returned iteration count.
    for step in range(1, int(result.iterations_per_problem.max()) + 1):
        live = result.iterations_per_problem >= step
        nf = eps[:, None] * (a.double().log() - torch.logsumexp((g[:, None] - cost) / eps[:, None, None], 2))
        ng = eps[:, None] * (b.double().log() - torch.logsumexp((nf[:, :, None] - cost) / eps[:, None, None], 1))
        f, g = torch.where(live[:, None], nf, f), torch.where(live[:, None], ng, g)
    torch.testing.assert_close(result.f.double(), f, atol=2e-5, rtol=3e-4)
    torch.testing.assert_close(result.g.double(), g, atol=2e-5, rtol=3e-4)
    plan = ((result.f.double()[:, :, None] + result.g.double()[:, None, :] - cost) / eps[:, None, None]).exp()
    residual = torch.maximum((plan.sum(2) - a).abs().sum(1), (plan.sum(1) - b).abs().sum(1))
    torch.testing.assert_close(result.residual.double(), residual, atol=1e-5, rtol=1e-3)
    early = result.iterations_per_problem < 53
    assert bool((residual[early] <= 2.1e-4).all())
    assert all(x >= y for x, y in zip(result.active_width_trace, result.active_width_trace[1:]))
    if n > 1:
        assert result.iterations_per_problem.unique().numel() > 1
