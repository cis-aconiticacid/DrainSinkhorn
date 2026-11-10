import pytest
import torch

from drainsinkhorn import SquaredEuclideanGeometry, solve

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _check(run, batch):
    torch.manual_seed(1)
    full = run(torch.arange(batch))
    order = torch.randperm(batch)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(batch)
    subset = order[: batch // 3]
    for whole, shuffled in zip(full, run(order)):
        assert torch.equal(whole, shuffled[inverse])
    for whole, part in zip(full, run(subset)):
        assert torch.equal(whole[subset], part)


@cuda
@pytest.mark.cuda
def test_packed_fixed_map_is_bitwise_independent_of_batch_composition():
    """A problem's fixed-K plan and potentials do not depend on its neighbours or position."""
    torch.manual_seed(0)
    cost = torch.randn(3000, 4, 4, device="cuda") * 3
    a = torch.full((3000, 4), 0.25, device="cuda")

    def run(index):
        result = solve(cost[index], a[index], a[index], reg=0.1, iterations=20, output="plan")
        return result.plan, result.f, result.g

    _check(run, 3000)


@cuda
@pytest.mark.cuda
def test_resident_tolerance_solve_is_bitwise_independent_of_batch_composition():
    """Release by program exit keeps each instance's potentials and depth independent of the batch."""
    torch.manual_seed(0)
    x = torch.rand(2000, 32, 4, device="cuda")
    y = torch.rand(2000, 32, 4, device="cuda")
    w = torch.full((2000, 32), 1 / 32, device="cuda")

    def run(index):
        result = solve(SquaredEuclideanGeometry(x[index], y[index]), w[index], w[index],
                       reg=0.05, tol=1e-4, max_iter=500)
        return result.f, result.g, result.iterations_per_problem

    _check(run, 2000)
