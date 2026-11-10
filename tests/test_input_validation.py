"""Numerical input requirements shared by CPU and fused CUDA validation."""

import pytest
import torch

from drainsinkhorn._dense_triton import available
from drainsinkhorn._validation_triton import validate_values


pytestmark = pytest.mark.skipif(not available(), reason="CUDA and Triton required")


def _inputs():
    cost = torch.rand(13, 9, device="cuda").T[None].expand(3, -1, -1)
    a = torch.full((3, 9), 1 / 9, device="cuda")
    b = torch.full((3, 13), 1 / 13, device="cuda")
    epsilon = torch.full((3,), .1, device="cuda")
    return cost, a, b, epsilon


def test_shared_transposed_cost_and_independent_lanes():
    values = _inputs()
    validate_values(*values)
    cost, a, b, epsilon = values
    # Independent C must check every lane, including a nonleading invalid lane.
    cost = cost.contiguous()
    cost[2, 4, 5] = float("nan")
    with pytest.raises(ValueError, match="cost must contain only finite"):
        validate_values(cost, a, b, epsilon)


def test_rectangular_marginals_across_reduction_tiles():
    torch.manual_seed(9)
    cost = torch.rand(259, 257, device="cuda").T[None].expand(5, -1, -1)
    a = torch.rand(257, 5, device="cuda").T
    b = torch.rand(259, 5, device="cuda").T
    a[:, :17] = 0
    b[:, :31] = 0
    a /= a.sum(1, keepdim=True)
    b /= b.sum(1, keepdim=True)
    validate_values(cost, a, b, torch.full((5,), .1, device="cuda"))


@pytest.mark.parametrize("kind,message", [
    ("a_nan", "a must contain only finite"),
    ("b_inf", "b must contain only finite"),
    ("epsilon_nan", "epsilon must contain only finite"),
    ("negative", "marginals must be nonnegative"),
    ("zero_mass", "positive total mass"),
    ("unequal_mass", "equal source and target mass"),
    ("zero_epsilon", "epsilon must be finite and positive"),
])
def test_existing_invalid_input_contract(kind, message):
    cost, a, b, epsilon = _inputs()
    if kind == "a_nan":
        a[2, 0] = float("nan")
    elif kind == "b_inf":
        b[1, 2] = float("inf")
    elif kind == "epsilon_nan":
        epsilon[1] = float("nan")
    elif kind == "negative":
        a[1, 0] = -.1
    elif kind == "zero_mass":
        a[2].zero_()
    elif kind == "unequal_mass":
        b[1] *= 2
    else:
        epsilon[2] = 0
    with pytest.raises(ValueError, match=message):
        validate_values(cost, a, b, epsilon)
