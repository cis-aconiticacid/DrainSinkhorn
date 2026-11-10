"""Explicit finite scaling-domain transport value and first-order cost VJP.

This numerical mode is distinct from log-domain Sinkhorn: its exponent clamp,
denominator shift and unit initial scalings are part of the finite mapping.
The caller owns cost scaling and marginal normalization.
"""

from __future__ import annotations

import math

import torch
from torch.autograd.function import once_differentiable

from ._dense_triton import triton, tl


if triton is not None:

    @triton.jit
    def _kernel(cost, kernel, SIZE: tl.constexpr, EPS: tl.constexpr,
                LOW: tl.constexpr, HIGH: tl.constexpr, BLOCK: tl.constexpr):
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = -tl.load(cost + index, index < SIZE, other=0.) / EPS
        tl.store(kernel + index, tl.exp(tl.minimum(tl.maximum(x, LOW), HIGH)), index < SIZE)


    @triton.jit
    def _step(kernel, cost, other, mass, state, inverse, result, saved_inverse,
              final_other, weight,
              N: tl.constexpr, M: tl.constexpr, HISTORY: tl.constexpr,
              OTHER_T, STATE_T, OUT_T,
              TRANSPOSE: tl.constexpr, MODE: tl.constexpr, DIRECT: tl.constexpr,
              SHIFT: tl.constexpr, ROWS: tl.constexpr, REDUCE: tl.constexpr):
        # MODE 0: scaling update. MODE 1: initial adjoint. MODE 2: reverse step.
        batch, tile = tl.program_id(0), tl.program_id(1)
        if TRANSPOSE:
            out_size, red_size = M, N
        else:
            out_size, red_size = N, M
        rows = tile * ROWS + tl.arange(0, ROWS)
        total = tl.full((ROWS,), 0., tl.float32)
        direct = tl.full((ROWS,), 0., tl.float32)
        for start in tl.range(0, red_size, REDUCE):
            cols = start + tl.arange(0, REDUCE)
            valid = (rows[:, None] < out_size) & (cols[None, :] < red_size)
            if TRANSPOSE:
                offset = batch * N * M + cols[None, :] * M + rows[:, None]
            else:
                offset = batch * N * M + rows[:, None] * M + cols[None, :]
            k = tl.load(kernel + offset, valid, other=0.)
            v = tl.load(other + (batch * HISTORY + OTHER_T) * red_size + cols,
                        cols < red_size, other=0.)
            if MODE == 1:
                c = tl.load(cost + offset, valid, other=0.)
                total += tl.sum(k * c * v[None, :], 1)
            else:
                total += tl.sum(k * v[None, :], 1)
            if DIRECT:
                c = tl.load(cost + offset, valid, other=0.)
                last = tl.load(final_other + (batch * HISTORY + HISTORY - 1) * red_size + cols,
                               cols < red_size, other=0.)
                direct += tl.sum(k * c * last[None, :], 1)
        output_offset = (batch * HISTORY + OUT_T) * out_size + rows
        if MODE == 0:
            reciprocal = 1. / (total + SHIFT)
            value = tl.load(mass + batch * out_size + rows, rows < out_size, other=0.) * reciprocal
            tl.store(saved_inverse + output_offset, reciprocal, rows < out_size)
        else:
            if MODE == 1:
                total *= tl.load(weight + batch)
            if DIRECT:
                total += direct * tl.load(weight + batch)
            state_offset = (batch * HISTORY + STATE_T) * out_size + rows
            scaling = tl.load(state + state_offset, rows < out_size, other=0.)
            reciprocal = tl.load(inverse + state_offset, rows < out_size, other=0.)
            value = -total * scaling * reciprocal
        tl.store(result + output_offset, value, rows < out_size)


    @triton.jit
    def _value(cost, kernel, u, v, partials, N: tl.constexpr, M: tl.constexpr,
               HISTORY: tl.constexpr, BLOCK: tl.constexpr, TILES: tl.constexpr):
        batch, tile = tl.program_id(0), tl.program_id(1)
        index = tile * BLOCK + tl.arange(0, BLOCK)
        valid = index < N * M
        ui = tl.load(u + (batch * HISTORY + HISTORY - 1) * N + index // M, valid, other=0.)
        vj = tl.load(v + (batch * HISTORY + HISTORY - 1) * M + index % M, valid, other=0.)
        offset = batch * N * M + index
        c = tl.load(cost + offset, valid, other=0.)
        k = tl.load(kernel + offset, valid, other=0.)
        tl.store(partials + batch * TILES + tile, tl.sum(ui * k * vj * c, 0))


    @triton.jit
    def _cost_vjp(cost, kernel, u, v, dk_u, dk_v, weight, out,
                  N: tl.constexpr, M: tl.constexpr, HISTORY: tl.constexpr,
                  EPS: tl.constexpr, LOW: tl.constexpr, HIGH: tl.constexpr,
                  BLOCK: tl.constexpr, HAS_STEPS: tl.constexpr):
        batch, tile = tl.program_id(0), tl.program_id(1)
        index = tile * BLOCK + tl.arange(0, BLOCK)
        valid = index < N * M
        offset = batch * N * M + index
        c = tl.load(cost + offset, valid, other=0.)
        k = tl.load(kernel + offset, valid, other=0.)
        ui = tl.load(u + (batch * HISTORY + HISTORY - 1) * N + index // M, valid, other=0.)
        vj = tl.load(v + (batch * HISTORY + HISTORY - 1) * M + index % M, valid, other=0.)
        direct = ui * vj * tl.load(weight + batch)
        dk = direct * c
        if HAS_STEPS:
            dk += tl.load(dk_u + offset, valid, other=0.) + tl.load(dk_v + offset, valid, other=0.)
        exponent = -c / EPS
        chain = tl.where((exponent >= LOW) & (exponent <= HIGH), -dk * k / EPS, 0.)
        tl.store(out + offset, direct * k + chain, valid)


class _ScalingCost(torch.autograd.Function):
    @staticmethod
    def forward(ctx, cost, a, b, epsilon, iterations, shift, low, high):
        cost, a, b = cost.contiguous(), a.contiguous(), b.contiguous()
        batch, n, m = cost.shape
        needs_grad = ctx.needs_input_grad[0]
        history = iterations + 1 if needs_grad else 1
        kernel = torch.empty_like(cost)
        _kernel[(triton.cdiv(cost.numel(), 256),)](
            cost, kernel, cost.numel(), epsilon, low, high, 256)
        u = torch.empty((batch, history, n), device=cost.device, dtype=cost.dtype)
        v = torch.empty((batch, history, m), device=cost.device, dtype=cost.dtype)
        ru, rv = torch.empty_like(u), torch.empty_like(v)
        u[:, 0].fill_(1.)
        v[:, 0].fill_(1.)
        for step in range(1, iterations + 1):
            t = step if needs_grad else 0
            previous = t - 1 if needs_grad else 0
            _step[(batch, triton.cdiv(n, 16))](
                kernel, cost, v, a, u, ru, u, ru, v, a,
                n, m, history, previous, t, t, False, 0, False, shift, 16, 128)
            _step[(batch, triton.cdiv(m, 16))](
                kernel, cost, u, b, v, rv, v, rv, u, b,
                n, m, history, t, t, t, True, 0, False, shift, 16, 128)
        tiles = triton.cdiv(n * m, 256)
        partials = torch.empty((batch, tiles), device=cost.device, dtype=cost.dtype)
        _value[(batch, tiles)](cost, kernel, u, v, partials, n, m, history, 256, tiles)
        if needs_grad:
            ctx.save_for_backward(cost, kernel, u, v, ru, rv)
        ctx.parameters = epsilon, iterations, shift, low, high
        return partials.sum(1)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        cost, kernel, u, v, ru, rv = ctx.saved_tensors
        epsilon, iterations, shift, low, high = ctx.parameters
        batch, n, m = cost.shape
        history = iterations + 1
        grad = grad.contiguous()
        if iterations:
            qu, qv = torch.empty_like(u), torch.empty_like(v)
            # Start at the final v; u has its own direct value contribution.
            _step[(batch, triton.cdiv(m, 16))](
                kernel, cost, u, grad, v, rv, qv, rv, u, grad,
                n, m, history, iterations, iterations, iterations,
                True, 1, False, shift, 16, 128)
            for t in range(iterations, 0, -1):
                _step[(batch, triton.cdiv(n, 16))](
                    kernel, cost, qv, grad, u, ru, qu, ru, v, grad,
                    n, m, history, t, t, t, False, 2, t == iterations, shift, 16, 128)
                if t > 1:
                    _step[(batch, triton.cdiv(m, 16))](
                        kernel, cost, qu, grad, v, rv, qv, rv, u, grad,
                        n, m, history, t, t - 1, t - 1, True, 2, False, shift, 16, 128)
            # All per-step rank-one kernel derivatives become two batched GEMMs.
            # This avoids reading/writing a dense dK accumulator every iteration.
            with torch.autocast("cuda", enabled=False):
                dk_u = torch.bmm(qu[:, 1:].transpose(1, 2), v[:, :-1])
                dk_v = torch.bmm(u[:, 1:].transpose(1, 2), qv[:, 1:])
        else:
            dk_u = dk_v = kernel  # Unread pointers in the constexpr K=0 branch.
        result = torch.empty_like(cost)
        _cost_vjp[(batch, triton.cdiv(n * m, 256))](
            cost, kernel, u, v, dk_u, dk_v, grad, result,
            n, m, history, epsilon, low, high, 256, bool(iterations))
        return result, None, None, None, None, None, None, None


def transport_cost(cost: torch.Tensor, a: torch.Tensor, b: torch.Tensor, epsilon: float,
                   *, iterations: int = 100, denominator_shift: float = 1e-8,
                   exponent_min: float = -100., exponent_max: float = 50.) -> torch.Tensor:
    """Compute a dense finite-scaling transport value; differentiate cost only.

    Inputs are CUDA FP32 cost [B,N,M] and already normalized a [B,N], b [B,M].
    No normalization or shared cost scaling is implicit. The numerical contract
    is K=exp(clamp(-cost/epsilon)), u=v=1, then exactly ``iterations`` updates
    u=a/(Kv+shift), v=b/(K.T u+shift), returning sum(u*K*v*cost).
    Epsilon and clamp/shift are scalar constants; a/b gradients and higher-order
    gradients are not supported. This mode does not certify convergence.
    """
    if triton is None or cost.device.type != "cuda" or cost.dtype != torch.float32:
        raise ValueError("finite scaling requires CUDA float32 costs and Triton")
    if cost.ndim != 3 or min(cost.shape) < 1:
        raise ValueError("cost must have positive [B,N,M] dimensions")
    if a.shape != cost.shape[:2] or b.shape != (cost.shape[0], cost.shape[2]):
        raise ValueError("a and b must match the batched cost dimensions")
    if any(t.device != cost.device or t.dtype != cost.dtype for t in (a, b)):
        raise ValueError("cost and marginals must share device and float32 dtype")
    if a.requires_grad or b.requires_grad or isinstance(epsilon, torch.Tensor):
        raise ValueError("finite scaling currently differentiates cost only; epsilon must be a scalar")
    if not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    if not math.isfinite(epsilon) or epsilon <= 0 or not math.isfinite(denominator_shift) or denominator_shift <= 0:
        raise ValueError("epsilon and denominator_shift must be finite and positive")
    if not math.isfinite(exponent_min) or not math.isfinite(exponent_max) or exponent_min > exponent_max:
        raise ValueError("finite exponent bounds must be ordered")
    if not bool(torch.isfinite(cost).all() & torch.isfinite(a).all() & torch.isfinite(b).all()
                & (a >= 0).all() & (b >= 0).all()):
        raise ValueError("cost and marginals must be finite and marginals nonnegative")
    return _ScalingCost.apply(cost, a, b, float(epsilon), iterations,
                              float(denominator_shift), float(exponent_min), float(exponent_max))
