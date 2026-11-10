"""Stable multi-RHS Sinkhorn updates over one shared dense cost matrix.

Each program loads a cost tile once for a small group of problems. Potentials,
marginals and epsilon remain problem-specific. Online log-sum-exp visits the
entire reduction axis before writing an update; tiles are not separate OT
problems. No Gibbs kernel or batch-sized cost copy is constructed.
"""

from __future__ import annotations

import torch

from ._dense_triton import triton, tl


if triton is not None:

    @triton.jit
    def _update(
        cost_ptr, other_ptr, log_mass_ptr, eps_ptr, ids_ptr, out_ptr,
        width, output_size: tl.constexpr, reduction_size: tl.constexpr,
        output_stride: tl.constexpr, reduction_stride: tl.constexpr,
        RHS: tl.constexpr, ROWS: tl.constexpr, REDUCE: tl.constexpr,
    ):
        lanes = tl.program_id(0) * RHS + tl.arange(0, RHS)
        rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
        valid_lanes, valid_rows = lanes < width, rows < output_size
        original = tl.load(ids_ptr + lanes, valid_lanes, other=0)
        epsilon = tl.load(eps_ptr + original, valid_lanes, other=1.0)
        maximum = tl.full((RHS, ROWS), -float("inf"), tl.float32)
        total = tl.full((RHS, ROWS), 0.0, tl.float32)
        for base in tl.range(0, reduction_size, REDUCE):
            cols = base + tl.arange(0, REDUCE)
            valid_cols = cols < reduction_size
            # No problem axis in this load: all RHS reuse these cost values.
            cost = tl.load(
                cost_ptr + rows[:, None] * output_stride + cols[None, :] * reduction_stride,
                valid_rows[:, None] & valid_cols[None, :], other=0.0,
            )
            other = tl.load(
                other_ptr + lanes[:, None] * reduction_size + cols[None, :],
                valid_lanes[:, None] & valid_cols[None, :], other=-float("inf"),
            )
            scores = (other[:, None, :] - cost[None, :, :]) / epsilon[:, None, None]
            scores = tl.where(valid_cols[None, None, :], scores, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(scores, 2))
            # Zero marginal mass may make an entire reduction tile -inf.
            # Retain its zero sum until finite mass appears in another tile.
            shift = tl.where(new_max == -float("inf"), 0.0, new_max)
            total = total * tl.exp(maximum - shift) + tl.sum(
                tl.exp(scores - shift[:, :, None]), 2
            )
            maximum = new_max
        offsets = lanes[:, None] * output_size + rows[None, :]
        valid = valid_lanes[:, None] & valid_rows[None, :]
        log_mass = tl.load(log_mass_ptr + offsets, valid, other=0.0)
        result = epsilon[:, None] * (log_mass - maximum - tl.log(total))
        tl.store(out_ptr + offsets, result, valid)


def half_step(
    cost: torch.Tensor,
    g_active: torch.Tensor,
    log_a_active: torch.Tensor,
    log_b_active: torch.Tensor,
    epsilon: torch.Tensor,
    active_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update compact RHS buffers; map their epsilon through original IDs.

    ``solve_batch`` validates the zero batch stride / single-matrix contract.
    Cost spatial strides are preserved, including transposed matrix views.
    """
    width, n, m = active_ids.numel(), cost.shape[1], cost.shape[2]
    next_f = torch.empty((width, n), device=cost.device, dtype=cost.dtype)
    next_g = torch.empty((width, m), device=cost.device, dtype=cost.dtype)
    rhs = min(4, triton.next_power_of_2(width))
    for other, log_mass, out, size, reduce, stride_o, stride_r in (
        (g_active, log_a_active, next_f, n, m, cost.stride(1), cost.stride(2)),
        (next_f, log_b_active, next_g, m, n, cost.stride(2), cost.stride(1)),
    ):
        # Give the contiguous cost axis room in either update direction.
        rows, reduce_tile = (8, 128) if stride_r == 1 else (32, 32)
        _update[(triton.cdiv(width, rhs), triton.cdiv(size, rows))](
            cost, other, log_mass, epsilon, active_ids, out,
            width, size, reduce, stride_o, stride_r,
            RHS=rhs, ROWS=rows, REDUCE=reduce_tile, num_warps=4,
        )
    return next_f, next_g
