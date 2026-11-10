"""Plan marginals and scalar outputs without a dense temporary plan.

Cost stays in original batch order; f/g are compact and ``ids`` maps each
compact lane to its cost. Separate row/column reductions use O(B(N+M))
scratch. Scalar VJPs differentiate the actual supplied potentials, so the
finite-K solver's backward remains part of the chain (no envelope shortcut).
"""

from __future__ import annotations

import torch

from ._dense_triton import available, tl, triton


def supports(cost: torch.Tensor) -> bool:
    return cost.is_cuda and cost.dtype == torch.float32 and available()


if triton is not None:

    @triton.jit
    def _row_statistics(
        C, F, G, E, IDS, OUT, MASS, DE, DC, UPSTREAM,
        N: tl.constexpr, M: tl.constexpr,
        SC0: tl.constexpr, SC1: tl.constexpr, SC2: tl.constexpr,
        MODE: tl.constexpr, BACKWARD: tl.constexpr, WRITE_DC: tl.constexpr,
        WRITE_MASS: tl.constexpr, SKIP_ZERO: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr,
    ):
        lane = tl.program_id(0)
        original = tl.load(IDS + lane)
        rows = tl.program_id(1) * BM + tl.arange(0, BM)
        f = tl.load(F + lane * N + rows, rows < N, other=0)
        epsilon = tl.load(E + lane)
        total = tl.full((BM,), 0, tl.float32)
        if WRITE_MASS:
            mass_total = tl.full((BM,), 0, tl.float32)
        if BACKWARD:
            epsilon_total = tl.full((BM,), 0, tl.float32)
            upstream = tl.load(UPSTREAM + lane)
        # A zero marginal gives a -inf potential and an identically zero
        # plan row. This exact support test is used only by forward callers.
        stop = M
        if SKIP_ZERO:
            occupied = tl.sum(((rows < N) & (f != -float("inf"))).to(tl.int32)) > 0
            stop = tl.where(occupied, M, 0)
        for start in range(0, stop, BN):
            cols = start + tl.arange(0, BN)
            valid = (rows[:, None] < N) & (cols[None, :] < M)
            cost = tl.load(
                C + original * SC0 + rows[:, None] * SC1 + cols[None, :] * SC2,
                valid, other=0,
            )
            g = tl.load(G + lane * M + cols, cols < M, other=0)
            potential_sum = f[:, None] + g[None, :]
            score = (potential_sum - cost) / epsilon
            plan = tl.where(valid, tl.exp(score), 0)
            if WRITE_MASS:
                mass_total += tl.sum(plan, 1)
            if BACKWARD:
                # For <P,C>, q=C. For <P,C>+eps*sum(P(log P-1)),
                # dL/d(log P)=P*(C+eps*log P)=P*(f+g).
                q = cost if MODE == 1 else potential_sum
                weighted = tl.where(plan > 0, plan * q / epsilon, 0)
                total += tl.sum(weighted, 1)
                direct_epsilon = score - 1 if MODE == 2 else tl.full((BM, BN), 0, tl.float32)
                epsilon_term = tl.where(
                    plan > 0, plan * direct_epsilon - weighted * score, 0,
                )
                epsilon_total += tl.sum(epsilon_term, 1)
                if WRITE_DC:
                    tl.store(
                        DC + lane * N * M + rows[:, None] * M + cols[None, :],
                        upstream * (plan - weighted), valid,
                    )
            elif MODE == 0:
                total += tl.sum(plan, 1)
            else:
                # Regularized value uses C+eps*(log P-1)=f+g-eps.
                weight = cost if MODE == 1 else potential_sum - epsilon
                total += tl.sum(tl.where(plan > 0, plan * weight, 0), 1)
        if BACKWARD:
            tl.store(DE + lane * N + rows, upstream * epsilon_total, rows < N)
            total *= upstream
        tl.store(OUT + lane * N + rows, total, rows < N)
        if WRITE_MASS:
            tl.store(MASS + lane * N + rows, mass_total, rows < N)


    @triton.jit
    def _column_statistics(
        C, F, G, E, IDS, OUT, UPSTREAM,
        N: tl.constexpr, M: tl.constexpr,
        SC0: tl.constexpr, SC1: tl.constexpr, SC2: tl.constexpr,
        MODE: tl.constexpr, BACKWARD: tl.constexpr, SKIP_ZERO: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr,
    ):
        lane = tl.program_id(0)
        original = tl.load(IDS + lane)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        g = tl.load(G + lane * M + cols, cols < M, other=0)
        epsilon = tl.load(E + lane)
        total = tl.full((BN,), 0, tl.float32)
        for start in range(0, N, BM):
            rows = start + tl.arange(0, BM)
            valid = (rows[:, None] < N) & (cols[None, :] < M)
            f = tl.load(F + lane * N + rows, rows < N, other=0)
            occupied = True
            if SKIP_ZERO:
                occupied = tl.sum(((rows < N) & (f != -float("inf"))).to(tl.int32)) > 0
            if occupied:
                cost = tl.load(
                    C + original * SC0 + rows[:, None] * SC1 + cols[None, :] * SC2,
                    valid, other=0,
                )
                potential_sum = f[:, None] + g[None, :]
                plan = tl.where(valid, tl.exp((potential_sum - cost) / epsilon), 0)
                if BACKWARD:
                    q = cost if MODE == 1 else potential_sum
                    plan = tl.where(plan > 0, plan * q / epsilon, 0)
                total += tl.sum(plan, 0)
        if BACKWARD:
            total *= tl.load(UPSTREAM + lane)
        tl.store(OUT + lane * M + cols, total, cols < M)


def _row(cost, f, g, epsilon, ids, output, mode, *, mass=None, grad=None, dc=None, de=None,
         skip_zero=False):
    n, m = cost.shape[1:]
    _row_statistics[(f.shape[0], triton.cdiv(n, 16))](
        cost, f, g, epsilon, ids, output, mass, de, dc, grad,
        n, m, *cost.stride(), mode, grad is not None, dc is not None,
        mass is not None, skip_zero, 16, 128,
        num_warps=4,
    )


def _column(cost, f, g, epsilon, ids, output, mode=0, *, grad=None, skip_zero=False):
    n, m = cost.shape[1:]
    _column_statistics[(f.shape[0], triton.cdiv(m, 128))](
        cost, f, g, epsilon, ids, output, grad,
        n, m, *cost.stride(), mode, grad is not None, skip_zero, 16, 128,
        num_warps=4,
    )


def marginals(cost, f, g, epsilon, ids=None):
    """Return compact row/column masses; never gather the full cost stack."""
    f, g, epsilon = (value.contiguous() for value in (f, g, epsilon))
    if ids is None:
        ids = torch.arange(f.shape[0], device=cost.device)
    row, column = torch.empty_like(f), torch.empty_like(g)
    _row(cost, f, g, epsilon, ids, row, 0)
    _column(cost, f, g, epsilon, ids, column)
    return row, column


class _ScalarValue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, cost, f, g, epsilon, regularized, with_marginals):
        f, g, epsilon = (value.contiguous() for value in (f, g, epsilon))
        ids = torch.arange(f.shape[0], device=cost.device)
        rows = torch.empty_like(f)
        mode = 2 if regularized else 1
        row_mass = torch.empty_like(f) if with_marginals else None
        column_mass = torch.empty_like(g) if with_marginals else None
        _row(cost, f, g, epsilon, ids, rows, mode, mass=row_mass)
        if with_marginals:
            _column(cost, f, g, epsilon, ids, column_mass)
            ctx.mark_non_differentiable(row_mass, column_mass)
        ctx.set_materialize_grads(False)  # Audit masses are not gradient outputs.
        ctx.save_for_backward(cost, f, g, epsilon, ids)
        ctx.mode = mode
        return rows.sum(dim=1), row_mass, column_mass

    @staticmethod
    def backward(ctx, grad_output, _grad_row, _grad_column):
        cost, f, g, epsilon, ids = ctx.saved_tensors
        grad = grad_output.contiguous()
        df, dg = torch.empty_like(f), torch.empty_like(g)
        dc = (
            torch.empty(cost.shape, device=cost.device, dtype=cost.dtype)
            if ctx.needs_input_grad[0] else None
        )
        de_rows = torch.empty_like(f)
        _row(cost, f, g, epsilon, ids, df, ctx.mode, grad=grad, dc=dc, de=de_rows)
        _column(cost, f, g, epsilon, ids, dg, ctx.mode, grad=grad)
        return dc, df, dg, de_rows.sum(dim=1), None, None


def scalar_value(cost, f, g, epsilon, *, regularized):
    """Differentiate the finite-state scalar, including f/g dependence."""
    return _ScalarValue.apply(cost, f, g, epsilon, regularized, False)[0]


def scalar_value_and_marginals(cost, f, g, epsilon, *, regularized):
    """Reuse the scalar-output row pass for the final two-sided audit."""
    return _ScalarValue.apply(cost, f, g, epsilon, regularized, True)


def forward_scalar_value_and_marginals(cost, f, g, epsilon, *, regularized):
    """Audit the original-cost log plan, skipping exactly zero row tiles.

    The no-grad shared-kernel caller already supplies contiguous potentials.
    Retain the two passes and O(B(N+M)) scratch; no batch-sized plan or tiled
    partial matrix is stored. In particular, do not replace the original-cost
    exponential by products of a rounded, possibly underflowed Gibbs kernel.
    """
    ids = torch.arange(f.shape[0], device=cost.device)
    rows, row_mass, column_mass = torch.empty_like(f), torch.empty_like(f), torch.empty_like(g)
    _row(cost, f, g, epsilon, ids, rows, 2 if regularized else 1,
         mass=row_mass, skip_zero=True)
    _column(cost, f, g, epsilon, ids, column_mass, skip_zero=True)
    return rows.sum(1), row_mass, column_mass
