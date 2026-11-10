"""Small generic-cost Triton kernels used by the dense batch solver.

The kernels implement one Gauss--Seidel Sinkhorn half-step directly on a
candidate batch. The kernels themselves do not register an autograd backward.
CUDA float32 fixed-K differentiation uses the finite-K wrapper and Triton VJP
kernels in ``_dense_autograd_triton``; other differentiable calls use the
independent PyTorch path.
"""

from __future__ import annotations

import torch

try:  # Triton is optional for CPU/reference use.
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised only without Triton
    triton = None
    tl = None


def available() -> bool:
    """Whether the direct dense kernels can be launched in this process."""

    return triton is not None and torch.cuda.is_available()


if triton is not None:

    @triton.jit
    def _row_update(
        cost_ptr,
        other_ptr,
        log_marginal_ptr,
        epsilon_ptr,
        active_ids_ptr,
        out_ptr,
        n_rows,
        n_cols,
        COST_BATCH: tl.constexpr,
        COST_ROW: tl.constexpr,
        COST_COL: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        active = pid // n_rows
        row = pid - active * n_rows
        batch = tl.load(active_ids_ptr + active)
        epsilon = tl.load(epsilon_ptr + batch)
        row_offset = batch * COST_BATCH + row * COST_ROW
        other_offset = active * n_cols
        log_marginal = tl.load(log_marginal_ptr + other_offset // n_cols * n_rows + row)
        maximum = -float("inf")
        total = 0.0
        for start in tl.range(0, n_cols, BLOCK):
            offsets = start + tl.arange(0, BLOCK)
            mask = offsets < n_cols
            values = tl.load(cost_ptr + row_offset + offsets * COST_COL, mask=mask, other=0.0)
            other = tl.load(other_ptr + other_offset + offsets, mask=mask, other=-float("inf"))
            logits = tl.where(mask, (other - values) / epsilon, -float("inf"))
            block_max = tl.max(logits, axis=0)
            new_max = tl.maximum(maximum, block_max)
            total = total * tl.exp(maximum - new_max) + tl.sum(
                tl.exp(logits - new_max), axis=0
            )
            maximum = new_max
        lse = maximum + tl.log(total)
        tl.store(out_ptr + active * n_rows + row, epsilon * (log_marginal - lse))


    @triton.jit
    def _column_update(
        cost_ptr,
        other_ptr,
        log_marginal_ptr,
        epsilon_ptr,
        active_ids_ptr,
        out_ptr,
        n_rows,
        n_cols,
        COST_BATCH: tl.constexpr,
        COST_ROW: tl.constexpr,
        COST_COL: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        active = pid // n_cols
        col = pid - active * n_cols
        batch = tl.load(active_ids_ptr + active)
        epsilon = tl.load(epsilon_ptr + batch)
        column_offset = batch * COST_BATCH + col * COST_COL
        other_offset = active * n_rows
        log_marginal = tl.load(log_marginal_ptr + active * n_cols + col)
        maximum = -float("inf")
        total = 0.0
        for start in tl.range(0, n_rows, BLOCK):
            offsets = start + tl.arange(0, BLOCK)
            mask = offsets < n_rows
            values = tl.load(
                cost_ptr + column_offset + offsets * COST_ROW,
                mask=mask,
                other=0.0,
            )
            other = tl.load(other_ptr + other_offset + offsets, mask=mask, other=-float("inf"))
            logits = tl.where(mask, (other - values) / epsilon, -float("inf"))
            block_max = tl.max(logits, axis=0)
            new_max = tl.maximum(maximum, block_max)
            total = total * tl.exp(maximum - new_max) + tl.sum(
                tl.exp(logits - new_max), axis=0
            )
            maximum = new_max
        lse = maximum + tl.log(total)
        tl.store(out_ptr + active * n_cols + col, epsilon * (log_marginal - lse))


def half_step(
    cost: torch.Tensor,
    g_active: torch.Tensor,
    log_a_active: torch.Tensor,
    log_b_active: torch.Tensor,
    epsilon: torch.Tensor,
    active_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run row then column updates for ``active_ids`` of a full cost batch."""

    if not available():
        raise RuntimeError("Triton dense kernels are unavailable")
    if cost.dtype != torch.float32 or not cost.is_cuda:
        raise ValueError("direct dense Triton requires CUDA float32 costs")
    g_active = g_active.contiguous()
    log_a_active = log_a_active.contiguous()
    log_b_active = log_b_active.contiguous()
    epsilon = epsilon.contiguous()
    active_ids = active_ids.contiguous()
    width, n_rows, n_cols = cost.shape
    active_count = active_ids.numel()
    next_f = torch.empty((active_count, n_rows), device=cost.device, dtype=cost.dtype)
    next_g = torch.empty((active_count, n_cols), device=cost.device, dtype=cost.dtype)
    block = 128
    _row_update[(active_count * n_rows,)](
        cost,
        g_active,
        log_a_active,
        epsilon,
        active_ids,
        next_f,
        n_rows,
        n_cols,
        *cost.stride(),
        BLOCK=block,
    )
    _column_update[(active_count * n_cols,)](
        cost,
        next_f,
        log_b_active,
        epsilon,
        active_ids,
        next_g,
        n_rows,
        n_cols,
        *cost.stride(),
        BLOCK=block,
    )
    return next_f, next_g


__all__ = ["available", "half_step"]
