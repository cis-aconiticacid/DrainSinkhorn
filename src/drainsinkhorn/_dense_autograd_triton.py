"""Finite-K autograd wrapper for the generic dense Triton updates.

The forward and state recomputation use the direct Triton half-step.  The
backward is an explicit reverse pass through the recorded finite-K Sinkhorn
map, recomputing one pair of softmax weights at a time.  It is intentionally
not an implicit or converged-solution gradient.
"""

from __future__ import annotations

import torch

from . import _dense_triton

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU/reference environments
    triton = None
    tl = None


def _forward_states(
    cost: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    epsilon: torch.Tensor,
    iterations: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    log_a = torch.log(a)
    log_b = torch.log(b)
    f = torch.zeros_like(a)
    g = torch.zeros_like(b)
    active_ids = torch.arange(cost.shape[0], device=cost.device, dtype=torch.long)
    f_states = [f]
    g_states = [g]
    with torch.no_grad():
        for _ in range(iterations):
            f, g = _dense_triton.half_step(
                cost, g, log_a, log_b, epsilon, active_ids
            )
            f_states.append(f)
            g_states.append(g)
    return f_states, g_states


if triton is not None:

    @triton.jit
    def _column_vjp_kernel(
        cost_ptr,
        f_ptr,
        g_ptr,
        grad_g_ptr,
        b_ptr,
        epsilon_ptr,
        grad_f_ptr,
        grad_b_ptr,
        grad_epsilon_ptr,
        grad_cost_ptr,
        n_rows,
        n_cols,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        batch = pid // n_cols
        col = pid - batch * n_cols
        epsilon = tl.load(epsilon_ptr + batch)
        marginal = tl.load(b_ptr + batch * n_cols + col)
        valid = marginal > 0
        upstream = tl.load(grad_g_ptr + batch * n_cols + col)
        upstream = tl.where(valid, upstream, 0.0)
        safe_marginal = tl.where(valid, marginal, 1.0)
        column_offset = batch * n_rows * n_cols + col
        f_offset = batch * n_rows
        maximum = -float("inf")
        for start in tl.range(0, n_rows, BLOCK):
            offsets = start + tl.arange(0, BLOCK)
            mask = offsets < n_rows
            f_value = tl.load(f_ptr + f_offset + offsets, mask=mask, other=0.0)
            cost_value = tl.load(
                cost_ptr + column_offset + offsets * n_cols,
                mask=mask,
                other=0.0,
            )
            logits = tl.where(
                mask, (f_value - cost_value) / epsilon, -float("inf")
            )
            maximum = tl.maximum(maximum, tl.max(logits, axis=0))
        total = 0.0
        for start in tl.range(0, n_rows, BLOCK):
            offsets = start + tl.arange(0, BLOCK)
            mask = offsets < n_rows
            f_value = tl.load(f_ptr + f_offset + offsets, mask=mask, other=0.0)
            cost_value = tl.load(
                cost_ptr + column_offset + offsets * n_cols,
                mask=mask,
                other=0.0,
            )
            logits = tl.where(
                mask, (f_value - cost_value) / epsilon, -float("inf")
            )
            total += tl.sum(tl.exp(logits - maximum), axis=0)
        inverse_total = 1.0 / total
        g_value = tl.load(g_ptr + batch * n_cols + col)
        safe_g = tl.where(valid, g_value, 0.0)
        epsilon_mean = 0.0
        for start in tl.range(0, n_rows, BLOCK):
            offsets = start + tl.arange(0, BLOCK)
            mask = offsets < n_rows
            f_value = tl.load(f_ptr + f_offset + offsets, mask=mask, other=0.0)
            cost_value = tl.load(
                cost_ptr + column_offset + offsets * n_cols,
                mask=mask,
                other=0.0,
            )
            logits = tl.where(
                mask, (f_value - cost_value) / epsilon, -float("inf")
            )
            weights = tl.exp(logits - maximum) * inverse_total
            epsilon_mean += tl.sum(
                weights * (f_value - cost_value) / epsilon, axis=0
            )
            grad_f_value = -upstream * weights
            tl.atomic_add(
                grad_f_ptr + f_offset + offsets,
                grad_f_value,
                mask=mask,
            )
            tl.atomic_add(
                grad_cost_ptr + column_offset + offsets * n_cols,
                upstream * weights,
                mask=mask,
            )
        tl.atomic_add(
            grad_b_ptr + batch * n_cols + col,
            upstream * epsilon / safe_marginal,
        )
        tl.atomic_add(
            grad_epsilon_ptr + batch,
            upstream * (safe_g / epsilon + epsilon_mean),
        )


    @triton.jit
    def _row_vjp_kernel(
        cost_ptr,
        g_prev_ptr,
        f_ptr,
        grad_f_ptr,
        a_ptr,
        epsilon_ptr,
        grad_g_prev_ptr,
        grad_a_ptr,
        grad_epsilon_ptr,
        grad_cost_ptr,
        n_rows,
        n_cols,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        batch = pid // n_rows
        row = pid - batch * n_rows
        epsilon = tl.load(epsilon_ptr + batch)
        marginal = tl.load(a_ptr + batch * n_rows + row)
        valid = marginal > 0
        upstream = tl.load(grad_f_ptr + batch * n_rows + row)
        upstream = tl.where(valid, upstream, 0.0)
        safe_marginal = tl.where(valid, marginal, 1.0)
        row_offset = batch * n_rows * n_cols + row * n_cols
        g_offset = batch * n_cols
        maximum = -float("inf")
        for start in tl.range(0, n_cols, BLOCK):
            offsets = start + tl.arange(0, BLOCK)
            mask = offsets < n_cols
            g_value = tl.load(g_prev_ptr + g_offset + offsets, mask=mask, other=0.0)
            cost_value = tl.load(cost_ptr + row_offset + offsets, mask=mask, other=0.0)
            logits = tl.where(
                mask, (g_value - cost_value) / epsilon, -float("inf")
            )
            maximum = tl.maximum(maximum, tl.max(logits, axis=0))
        total = 0.0
        for start in tl.range(0, n_cols, BLOCK):
            offsets = start + tl.arange(0, BLOCK)
            mask = offsets < n_cols
            g_value = tl.load(g_prev_ptr + g_offset + offsets, mask=mask, other=0.0)
            cost_value = tl.load(cost_ptr + row_offset + offsets, mask=mask, other=0.0)
            logits = tl.where(
                mask, (g_value - cost_value) / epsilon, -float("inf")
            )
            total += tl.sum(tl.exp(logits - maximum), axis=0)
        inverse_total = 1.0 / total
        f_value = tl.load(f_ptr + batch * n_rows + row)
        safe_f = tl.where(valid, f_value, 0.0)
        epsilon_mean = 0.0
        for start in tl.range(0, n_cols, BLOCK):
            offsets = start + tl.arange(0, BLOCK)
            mask = offsets < n_cols
            g_value = tl.load(g_prev_ptr + g_offset + offsets, mask=mask, other=0.0)
            cost_value = tl.load(cost_ptr + row_offset + offsets, mask=mask, other=0.0)
            logits = tl.where(
                mask, (g_value - cost_value) / epsilon, -float("inf")
            )
            weights = tl.exp(logits - maximum) * inverse_total
            epsilon_mean += tl.sum(
                weights * (g_value - cost_value) / epsilon, axis=0
            )
            tl.atomic_add(
                grad_g_prev_ptr + g_offset + offsets,
                -upstream * weights,
                mask=mask,
            )
            tl.atomic_add(
                grad_cost_ptr + row_offset + offsets,
                upstream * weights,
                mask=mask,
            )
        tl.atomic_add(
            grad_a_ptr + batch * n_rows + row,
            upstream * epsilon / safe_marginal,
        )
        tl.atomic_add(
            grad_epsilon_ptr + batch,
            upstream * (safe_f / epsilon + epsilon_mean),
        )


def _column_vjp(
    cost: torch.Tensor,
    f: torch.Tensor,
    g: torch.Tensor,
    grad_g: torch.Tensor,
    b: torch.Tensor,
    epsilon: torch.Tensor,
    grad_f: torch.Tensor,
    grad_b: torch.Tensor,
    grad_epsilon: torch.Tensor,
    grad_cost: torch.Tensor,
) -> None:
    if triton is None:
        raise RuntimeError("Triton is required for finite-K backward")
    _, n_rows, n_cols = cost.shape
    _column_vjp_kernel[(cost.shape[0] * n_cols,)](
        cost, f, g, grad_g, b, epsilon, grad_f, grad_b, grad_epsilon, grad_cost,
        n_rows, n_cols, BLOCK=128,
    )


def _row_vjp(
    cost: torch.Tensor,
    g_prev: torch.Tensor,
    f: torch.Tensor,
    grad_f: torch.Tensor,
    a: torch.Tensor,
    epsilon: torch.Tensor,
    grad_g_prev: torch.Tensor,
    grad_a: torch.Tensor,
    grad_epsilon: torch.Tensor,
    grad_cost: torch.Tensor,
) -> None:
    if triton is None:
        raise RuntimeError("Triton is required for finite-K backward")
    _, n_rows, n_cols = cost.shape
    _row_vjp_kernel[(cost.shape[0] * n_rows,)](
        cost, g_prev, f, grad_f, a, epsilon, grad_g_prev, grad_a,
        grad_epsilon, grad_cost, n_rows, n_cols, BLOCK=128,
    )


class _FiniteKSinkhorn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        cost: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        epsilon: torch.Tensor,
        iterations: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        log_a = torch.log(a)
        log_b = torch.log(b)
        f = torch.zeros_like(a)
        g = torch.zeros_like(b)
        active_ids = torch.arange(cost.shape[0], device=cost.device, dtype=torch.long)
        with torch.no_grad():
            for _ in range(iterations):
                f, g = _dense_triton.half_step(
                    cost, g, log_a, log_b, epsilon, active_ids
                )
        ctx.save_for_backward(cost, a, b, epsilon)
        ctx.iterations = int(iterations)
        return f, g

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_f: torch.Tensor | None,
        grad_g: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        cost, a, b, epsilon = ctx.saved_tensors
        f_states, g_states = _forward_states(
            cost, a, b, epsilon, ctx.iterations
        )
        df = torch.zeros_like(f_states[-1])
        if grad_f is not None:
            df.copy_(grad_f)
        dg = torch.zeros_like(g_states[-1])
        if grad_g is not None:
            dg.copy_(grad_g)
        grad_cost = torch.zeros_like(cost)
        grad_a = torch.zeros_like(a)
        grad_b = torch.zeros_like(b)
        grad_epsilon = torch.zeros_like(epsilon)

        for step in range(ctx.iterations, 0, -1):
            f_t = f_states[step]
            g_prev = g_states[step - 1]
            df_next = torch.zeros_like(df)
            _column_vjp(
                cost, f_t, g_states[step], dg, b, epsilon, df_next,
                grad_b, grad_epsilon, grad_cost,
            )
            dg_prev = torch.zeros_like(dg)
            _row_vjp(
                cost, g_prev, f_t, df + df_next, a, epsilon, dg_prev,
                grad_a, grad_epsilon, grad_cost,
            )
            df.zero_()
            dg = dg_prev

        return grad_cost, grad_a, grad_b, grad_epsilon, None


def finite_k_sinkhorn(
    cost: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    epsilon: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run finite-K Triton forward with an explicit finite-K reverse pass."""

    # Prepare once, outside the custom Function, so its flat-indexed VJPs see
    # the same layout as forward. Autograd maps this copy back to input views.
    return _FiniteKSinkhorn.apply(
        cost.contiguous(), a.contiguous(), b.contiguous(), epsilon.contiguous(), int(iterations)
    )


__all__ = ["finite_k_sinkhorn"]
