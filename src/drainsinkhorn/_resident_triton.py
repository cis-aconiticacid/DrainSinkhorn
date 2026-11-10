"""Single-program-per-problem adaptive and fixed-K Sinkhorn.

Small dense matrices stay in a Triton tile during the iteration loop.
Differentiable calls save only the potential history, not K transport plans;
the reverse loop reconstructs each half-step's normalized weights locally.
"""

from __future__ import annotations

import torch

from ._batch_types import BatchSolveResult
from ._dense_triton import tl, triton


def adaptive_resident(
    cost, a, b, epsilon, *, tolerance, max_iterations, check_every, diagnostics=True,
    _mode="active", _static_steps=None,
):
    """Each program keeps its problem local, without a host iteration queue.

    Active mode returns at its first passing check. Private static modes run K
    updates with the same recurrence; checked mode also records first passage.

    The caller validates nonnegative mass, CUDA float32, and supports <= 64.
    Cost may have a zero batch stride when all problems share one matrix.
    Physical traces contain the single batch-wide launch. Logical widths count
    unfinished problems at the usual step/check boundaries; they are not grids.
    With diagnostics enabled, one final transfer supplies trace bookkeeping.
    """
    if _mode not in ("active", "static_checked", "static_fixed"):
        raise ValueError("resident mode must be active, static_checked, or static_fixed")
    early_exit = _mode == "active"
    if early_exit and _static_steps is not None:
        raise ValueError("active resident mode does not accept static steps")
    if not early_exit and (type(_static_steps) is not int or _static_steps < 1):
        raise ValueError("static resident mode requires positive integer static steps")
    limit = max_iterations if early_exit else _static_steps
    batch, n, m = cost.shape
    a, b, epsilon = a.contiguous(), b.contiguous(), epsilon.contiguous()
    la, lb = a.log(), b.log()
    f, g = torch.empty_like(a), torch.empty_like(b)
    row, col = torch.empty_like(epsilon), torch.empty_like(epsilon)
    steps = torch.empty(batch, device=cost.device, dtype=torch.int64)
    first_passage = None if early_exit else torch.empty_like(steps)
    _adaptive_solve[(batch,)](
        cost,
        a,
        b,
        la,
        lb,
        epsilon,
        f,
        g,
        row,
        col,
        steps,
        n,
        m,
        cost.stride(0),
        cost.stride(1),
        cost.stride(2),
        limit,
        check_every,
        tolerance,
        triton.next_power_of_2(n),
        triton.next_power_of_2(m),
        EARLY_EXIT=early_exit,
        CHECK_INSIDE=_mode != "static_fixed",
        FIRST_PASS=first_passage,
        num_warps=4,
    )
    residual = torch.maximum(row, col)
    converged = residual <= tolerance
    logical_widths = []
    if diagnostics:
        if early_exit:
            summary = torch.stack((steps, converged.to(torch.int64)), dim=1).cpu().tolist()
        else:
            summary = [(step, step >= 0) for step in first_passage.cpu().tolist()]
        retired_by_step = {}
        last_step = 0 if early_exit else limit
        for step, passed in summary:
            last_step = max(last_step, step)
            if passed:
                retired_by_step[step] = retired_by_step.get(step, 0) + 1
        logical_widths = [batch]
        remaining = batch
        for start in range(0, last_step, check_every):
            end = min(start + check_every, limit)
            logical_widths.extend([remaining] * (end - start))
            remaining -= retired_by_step.get(end, 0)
            logical_widths.append(remaining)
    return BatchSolveResult(
        f=f,
        g=g,
        output=(f, g),
        plan=None,
        transport_cost=None,
        regularized_value=None,
        iterations_per_problem=steps,
        converged=converged,
        residual=residual,
        row_residual=row,
        column_residual=col,
        active_width_trace=(batch,) if diagnostics else (),
        logical_active_width_trace=tuple(logical_widths),
        active_ids_trace=(tuple(range(batch)),) if diagnostics else (),
        backend="triton-resident-" + _mode.replace("_", "-"),
        completion="active" if early_exit else "static",
        output_kind="potentials",
        heterogeneous=False,
        host_synchronizations=0,
        execution_details=None if early_exit else {
            "resident_mode": _mode, "static_steps": limit, "first_passage": first_passage,
        },
    )


if triton is not None:

    @triton.jit
    def _adaptive_solve(C, A, B, LA, LB, E, F, G, ROW, COL, STEPS,
                        N: tl.constexpr, M: tl.constexpr, CS: tl.constexpr,
                        CRS: tl.constexpr, CCS: tl.constexpr,
                        CAP: tl.constexpr, CHECK: tl.constexpr, TOL: tl.constexpr,
                        RN: tl.constexpr, CM: tl.constexpr,
                        EARLY_EXIT: tl.constexpr = True,
                        CHECK_INSIDE: tl.constexpr = True, FIRST_PASS=None):
        """Keep a problem's tile and state local through its final check."""
        batch = tl.program_id(0)
        i, j = tl.arange(0, RN), tl.arange(0, CM)
        valid = (i[:, None] < N) & (j[None, :] < M)
        cost = tl.load(C + batch * CS + i[:, None] * CRS + j[None, :] * CCS, valid, other=0.)
        a = tl.load(A + batch * N + i, i < N, other=0.)
        b = tl.load(B + batch * M + j, j < M, other=0.)
        la = tl.load(LA + batch * N + i, i < N, other=0.)
        lb = tl.load(LB + batch * M + j, j < M, other=0.)
        eps = tl.load(E + batch)
        f, g = tl.full((RN,), 0., tl.float32), tl.full((CM,), 0., tl.float32)
        step = 0
        passed = False
        first_pass = -1
        row, col = float('inf'), float('inf')
        while (step < CAP) & (~passed | (not EARLY_EXIT)):
            if CHECK_INSIDE:
                rounds = tl.minimum(CHECK, CAP - step)
            else:
                rounds = CAP - step
            for _ in range(rounds):
                scores = tl.where(valid, (g[None, :] - cost) / eps, -float('inf'))
                maximum = tl.max(scores, 1)
                shift = tl.where(i < N, maximum, 0.)
                f = eps * (la - maximum - tl.log(tl.sum(tl.exp(scores - shift[:, None]), 1)))
                scores = tl.where(valid, (f[:, None] - cost) / eps, -float('inf'))
                maximum = tl.max(scores, 0)
                shift = tl.where(j < M, maximum, 0.)
                g = eps * (lb - maximum - tl.log(tl.sum(tl.exp(scores - shift[None, :]), 0)))
            # Both marginals describe this same iterate; P stays on chip.
            # Without intermediate checks, this interval spans all remaining steps.
            plan = tl.exp(tl.where(valid, (f[:, None] + g[None, :] - cost) / eps, -float('inf')))
            row = tl.sum(tl.abs(tl.sum(plan, 1) - a), 0)
            col = tl.sum(tl.abs(tl.sum(plan, 0) - b), 0)
            step += rounds
            passed = (row <= TOL) & (col <= TOL)
            if not EARLY_EXIT:
                first_pass = tl.where((first_pass < 0) & passed, step, first_pass)
        tl.store(F + batch * N + i, f, i < N)
        tl.store(G + batch * M + j, g, j < M)
        tl.store(ROW + batch, row)
        tl.store(COL + batch, col)
        tl.store(STEPS + batch, step)
        if not EARLY_EXIT:
            tl.store(FIRST_PASS + batch, first_pass)

    @triton.jit
    def _forward(C, A, B, E, F, G, FH, GH, N: tl.constexpr, M: tl.constexpr,
                 BATCH: tl.constexpr, K: tl.constexpr, SAVE: tl.constexpr,
                 RN: tl.constexpr, CM: tl.constexpr):
        batch = tl.program_id(0)
        i, j = tl.arange(0, RN), tl.arange(0, CM)
        valid = (i[:, None] < N) & (j[None, :] < M)
        cost = tl.load(C + batch * N * M + i[:, None] * M + j[None, :], valid, other=0.0)
        a = tl.load(A + batch * N + i, i < N, other=0.0)
        b = tl.load(B + batch * M + j, j < M, other=0.0)
        eps = tl.load(E + batch)
        f, g = tl.full((RN,), 0.0, tl.float32), tl.full((CM,), 0.0, tl.float32)
        if SAVE:
            tl.store(GH + batch * M + j, g, j < M)
        for step in range(K):
            scores = tl.where(valid, (g[None, :] - cost) / eps, -float("inf"))
            maximum = tl.max(scores, 1)
            shift = tl.where(i < N, maximum, 0.0)
            lse = maximum + tl.log(tl.sum(tl.exp(scores - shift[:, None]), 1))
            f = tl.where(a > 0, eps * (tl.log(a) - lse), -float("inf"))
            scores = tl.where(valid, (f[:, None] - cost) / eps, -float("inf"))
            maximum = tl.max(scores, 0)
            shift = tl.where(j < M, maximum, 0.0)
            lse = maximum + tl.log(tl.sum(tl.exp(scores - shift[None, :]), 0))
            g = tl.where(b > 0, eps * (tl.log(b) - lse), -float("inf"))
            if SAVE:
                tl.store(FH + ((step + 1) * BATCH + batch) * N + i, f, i < N)
                tl.store(GH + ((step + 1) * BATCH + batch) * M + j, g, j < M)
        tl.store(F + batch * N + i, f, i < N)
        tl.store(G + batch * M + j, g, j < M)

    @triton.jit
    def _backward(C, A, B, E, FH, GH, DF, DG, DC, DA, DB, DE,
                  N: tl.constexpr, M: tl.constexpr, BATCH: tl.constexpr,
                  K: tl.constexpr, RN: tl.constexpr, CM: tl.constexpr):
        batch = tl.program_id(0)
        i, j = tl.arange(0, RN), tl.arange(0, CM)
        valid = (i[:, None] < N) & (j[None, :] < M)
        cost = tl.load(C + batch * N * M + i[:, None] * M + j[None, :], valid, other=0.0)
        a = tl.load(A + batch * N + i, i < N, other=0.0)
        b = tl.load(B + batch * M + j, j < M, other=0.0)
        eps = tl.load(E + batch)
        df = tl.load(DF + batch * N + i, i < N, other=0.0)
        dg = tl.load(DG + batch * M + j, j < M, other=0.0)
        dc = tl.full((RN, CM), 0.0, tl.float32)
        da, db = tl.full((RN,), 0.0, tl.float32), tl.full((CM,), 0.0, tl.float32)
        de = 0.0
        for reverse in range(K):
            step = K - reverse
            f = tl.load(FH + (step * BATCH + batch) * N + i, i < N, other=0.0)
            g = tl.load(GH + (step * BATCH + batch) * M + j, j < M, other=0.0)
            previous_g = tl.load(GH + ((step - 1) * BATCH + batch) * M + j, j < M, other=0.0)

            # Reverse the column update, including its contribution to f.
            scores = tl.where(valid, (f[:, None] - cost) / eps, -float("inf"))
            maximum = tl.max(scores, 0)
            shift = tl.where(j < M, maximum, 0.0)
            weights = tl.exp(scores - shift[None, :])
            mass = tl.sum(weights, 0)
            weights = weights / tl.where(mass > 0, mass, 1.0)[None, :]
            dg = tl.where(b > 0, dg, 0.0)
            contribution = weights * dg[None, :]
            dc += contribution
            df -= tl.sum(contribution, 1)
            db += dg * eps / tl.where(b > 0, b, 1.0)
            safe_scores = tl.where(valid & (a[:, None] > 0), scores, 0.0)
            de += tl.sum(dg * (tl.where(b > 0, g, 0.0) / eps + tl.sum(weights * safe_scores, 0)), 0)

            # Reverse the row update. Only g from the preceding step carries
            # a dependency into the preceding iteration.
            scores = tl.where(valid, (previous_g[None, :] - cost) / eps, -float("inf"))
            maximum = tl.max(scores, 1)
            shift = tl.where(i < N, maximum, 0.0)
            weights = tl.exp(scores - shift[:, None])
            mass = tl.sum(weights, 1)
            weights = weights / tl.where(mass > 0, mass, 1.0)[:, None]
            df = tl.where(a > 0, df, 0.0)
            contribution = weights * df[:, None]
            dc += contribution
            dg = -tl.sum(contribution, 0)
            da += df * eps / tl.where(a > 0, a, 1.0)
            # At step 1, g0=0 even for zero target mass. Later g is -inf
            # there; its zero softmax weight contributes the zero limit.
            safe_scores = tl.where(valid & ((b[None, :] > 0) | (step == 1)), scores, 0.0)
            de += tl.sum(df * (tl.where(a > 0, f, 0.0) / eps + tl.sum(weights * safe_scores, 1)), 0)
            df = tl.full((RN,), 0.0, tl.float32)
        tl.store(DC + batch * N * M + i[:, None] * M + j[None, :], dc, valid)
        tl.store(DA + batch * N + i, da, i < N)
        tl.store(DB + batch * M + j, db, j < M)
        tl.store(DE + batch, de)


    # Packed variants: one program owns PB small problems. They repeat the
    # per-problem arithmetic of _forward/_backward on a leading instance axis,
    # so tiny matrices (e.g. 4x4) no longer leave most lanes of a program idle.
    @triton.jit
    def _forward_packed(C, A, B, E, F, G, FH, GH, P, ROW, COL, N: tl.constexpr, M: tl.constexpr,
                        BATCH: tl.constexpr, K: tl.constexpr, SAVE: tl.constexpr,
                        RN: tl.constexpr, CM: tl.constexpr, PB: tl.constexpr, PLAN: tl.constexpr):
        # Base-2 arithmetic: u = f*log2(e)/eps, v = g*log2(e)/eps, c = C*log2(e)/eps, so each
        # half-step is exp2/log2 with no division; potentials are scaled back on store.
        p = tl.program_id(0) * PB + tl.arange(0, PB)
        live = p < BATCH
        i, j = tl.arange(0, RN), tl.arange(0, CM)
        row_ok = live[:, None] & (i[None, :] < N)
        col_ok = live[:, None] & (j[None, :] < M)
        valid = row_ok[:, :, None] & col_ok[:, None, :]
        eps = tl.load(E + p, live, other=1.0)
        scale = 1.4426950408889634 / eps
        back = eps * 0.6931471805599453
        cost = tl.load(C + p[:, None, None] * (N * M) + i[None, :, None] * M + j[None, None, :],
                       valid, other=0.0)
        c2 = cost * scale[:, None, None]
        a = tl.load(A + p[:, None] * N + i[None, :], row_ok, other=0.0)
        b = tl.load(B + p[:, None] * M + j[None, :], col_ok, other=0.0)
        la = tl.where(a > 0, tl.log2(a), -float("inf"))
        lb = tl.where(b > 0, tl.log2(b), -float("inf"))
        u = tl.full((PB, RN), 0.0, tl.float32)
        v = tl.full((PB, CM), 0.0, tl.float32)
        if SAVE:
            # Step 0 is the final iterate when K=0; the plan adjoint reads it.
            tl.store(FH + p[:, None] * N + i[None, :], u, row_ok)
            tl.store(GH + p[:, None] * M + j[None, :], v, col_ok)
        for step in range(K):
            scores = tl.where(valid, v[:, None, :] - c2, -float("inf"))
            maximum = tl.max(scores, 2)
            shift = tl.where(row_ok, maximum, 0.0)
            u = la - (maximum + tl.log2(tl.sum(tl.exp2(scores - shift[:, :, None]), 2)))
            scores = tl.where(valid, u[:, :, None] - c2, -float("inf"))
            maximum = tl.max(scores, 1)
            shift = tl.where(col_ok, maximum, 0.0)
            v = lb - (maximum + tl.log2(tl.sum(tl.exp2(scores - shift[:, None, :]), 1)))
            if SAVE:
                tl.store(FH + ((step + 1) * BATCH + p[:, None]) * N + i[None, :], u * back[:, None], row_ok)
                tl.store(GH + ((step + 1) * BATCH + p[:, None]) * M + j[None, :], v * back[:, None], col_ok)
        tl.store(F + p[:, None] * N + i[None, :], u * back[:, None], row_ok)
        tl.store(G + p[:, None] * M + j[None, :], v * back[:, None], col_ok)
        if PLAN:
            # Epilogue: the plan and both marginal residuals from the on-chip tile.
            plan = tl.where(valid, tl.exp2(u[:, :, None] + v[:, None, :] - c2), 0.0)
            tl.store(P + p[:, None, None] * (N * M) + i[None, :, None] * M + j[None, None, :], plan, valid)
            tl.store(ROW + p, tl.sum(tl.abs(tl.sum(plan, 2) - a), 1), live)
            tl.store(COL + p, tl.sum(tl.abs(tl.sum(plan, 1) - b), 1), live)

    @triton.jit
    def _backward_packed(C, A, B, E, FH, GH, DF, DG, DP, DC, DA, DB, DE,
                         N: tl.constexpr, M: tl.constexpr, BATCH: tl.constexpr,
                         K: tl.constexpr, RN: tl.constexpr, CM: tl.constexpr, PB: tl.constexpr,
                         PLAN_GRAD: tl.constexpr):
        p = tl.program_id(0) * PB + tl.arange(0, PB)
        live = p < BATCH
        i, j = tl.arange(0, RN), tl.arange(0, CM)
        row_ok = live[:, None] & (i[None, :] < N)
        col_ok = live[:, None] & (j[None, :] < M)
        valid = row_ok[:, :, None] & col_ok[:, None, :]
        cost = tl.load(C + p[:, None, None] * (N * M) + i[None, :, None] * M + j[None, None, :],
                       valid, other=0.0)
        a = tl.load(A + p[:, None] * N + i[None, :], row_ok, other=0.0)
        b = tl.load(B + p[:, None] * M + j[None, :], col_ok, other=0.0)
        eps = tl.load(E + p, live, other=1.0)
        df = tl.load(DF + p[:, None] * N + i[None, :], row_ok, other=0.0)
        dg = tl.load(DG + p[:, None] * M + j[None, :], col_ok, other=0.0)
        dc = tl.full((PB, RN, CM), 0.0, tl.float32)
        da = tl.full((PB, RN), 0.0, tl.float32)
        db = tl.full((PB, CM), 0.0, tl.float32)
        de = tl.full((PB,), 0.0, tl.float32)
        if PLAN_GRAD:
            # Prologue: the adjoint of P = exp((f + g - C) / eps) at the final iterate.
            f = tl.load(FH + (K * BATCH + p[:, None]) * N + i[None, :], row_ok, other=0.0)
            g = tl.load(GH + (K * BATCH + p[:, None]) * M + j[None, :], col_ok, other=0.0)
            logit = (f[:, :, None] + g[:, None, :] - cost) / eps[:, None, None]
            plan = tl.where(valid, tl.exp(logit), 0.0)
            dp = tl.load(DP + p[:, None, None] * (N * M) + i[None, :, None] * M + j[None, None, :],
                         valid, other=0.0)
            weight = dp * plan / eps[:, None, None]
            dc -= weight
            df += tl.sum(weight, 2)
            dg += tl.sum(weight, 1)
            de -= tl.sum(tl.sum(tl.where(plan > 0, weight * logit, 0.0), 2), 1)
        for reverse in range(K):
            step = K - reverse
            f = tl.load(FH + (step * BATCH + p[:, None]) * N + i[None, :], row_ok, other=0.0)
            g = tl.load(GH + (step * BATCH + p[:, None]) * M + j[None, :], col_ok, other=0.0)
            previous_g = tl.load(GH + ((step - 1) * BATCH + p[:, None]) * M + j[None, :],
                                 col_ok, other=0.0)

            scores = tl.where(valid, (f[:, :, None] - cost) / eps[:, None, None], -float("inf"))
            maximum = tl.max(scores, 1)
            shift = tl.where(col_ok, maximum, 0.0)
            weights = tl.exp(scores - shift[:, None, :])
            mass = tl.sum(weights, 1)
            weights = weights / tl.where(mass > 0, mass, 1.0)[:, None, :]
            dg = tl.where(b > 0, dg, 0.0)
            contribution = weights * dg[:, None, :]
            dc += contribution
            df -= tl.sum(contribution, 2)
            db += dg * eps[:, None] / tl.where(b > 0, b, 1.0)
            safe_scores = tl.where(valid & (a[:, :, None] > 0), scores, 0.0)
            de += tl.sum(dg * (tl.where(b > 0, g, 0.0) / eps[:, None]
                               + tl.sum(weights * safe_scores, 1)), 1)

            scores = tl.where(valid, (previous_g[:, None, :] - cost) / eps[:, None, None],
                              -float("inf"))
            maximum = tl.max(scores, 2)
            shift = tl.where(row_ok, maximum, 0.0)
            weights = tl.exp(scores - shift[:, :, None])
            mass = tl.sum(weights, 2)
            weights = weights / tl.where(mass > 0, mass, 1.0)[:, :, None]
            df = tl.where(a > 0, df, 0.0)
            contribution = weights * df[:, :, None]
            dc += contribution
            dg = -tl.sum(contribution, 1)
            da += df * eps[:, None] / tl.where(a > 0, a, 1.0)
            safe_scores = tl.where(valid & ((b[:, None, :] > 0) | (step == 1)), scores, 0.0)
            de += tl.sum(df * (tl.where(a > 0, f, 0.0) / eps[:, None]
                               + tl.sum(weights * safe_scores, 2)), 1)
            df = tl.full((PB, RN), 0.0, tl.float32)
        tl.store(DC + p[:, None, None] * (N * M) + i[None, :, None] * M + j[None, None, :],
                 dc, valid)
        tl.store(DA + p[:, None] * N + i[None, :], da, row_ok)
        tl.store(DB + p[:, None] * M + j[None, :], db, col_ok)
        tl.store(DE + p, de, live)


    @triton.jit
    def _residual_packed(C, F, G, A, B, E, ROW, COL, N: tl.constexpr, M: tl.constexpr,
                         BATCH: tl.constexpr, RN: tl.constexpr, CM: tl.constexpr,
                         PB: tl.constexpr):
        # Two-sided L1 marginal residuals of P = exp((f + g - C) / eps).
        p = tl.program_id(0) * PB + tl.arange(0, PB)
        live = p < BATCH
        i, j = tl.arange(0, RN), tl.arange(0, CM)
        row_ok = live[:, None] & (i[None, :] < N)
        col_ok = live[:, None] & (j[None, :] < M)
        valid = row_ok[:, :, None] & col_ok[:, None, :]
        cost = tl.load(C + p[:, None, None] * (N * M) + i[None, :, None] * M + j[None, None, :],
                       valid, other=0.0)
        f = tl.load(F + p[:, None] * N + i[None, :], row_ok, other=-float("inf"))
        g = tl.load(G + p[:, None] * M + j[None, :], col_ok, other=-float("inf"))
        a = tl.load(A + p[:, None] * N + i[None, :], row_ok, other=0.0)
        b = tl.load(B + p[:, None] * M + j[None, :], col_ok, other=0.0)
        eps = tl.load(E + p, live, other=1.0)
        plan = tl.where(valid, tl.exp((f[:, :, None] + g[:, None, :] - cost) / eps[:, None, None]),
                        0.0)
        row = tl.sum(tl.abs(tl.sum(plan, 2) - a), 1)
        column = tl.sum(tl.abs(tl.sum(plan, 1) - b), 1)
        tl.store(ROW + p, row, live)
        tl.store(COL + p, column, live)


# Target elements per program for packed launches; problems at or above this
# size keep one program per problem.
_PACK_ELEMENTS = 2048
# Tiles of at most 64 elements (n, m <= 8; the mHC shapes): 32 problems per program
# ran fastest on the A100 for n=4 and n=8 across B = 16K..1M (packed_forward_micro).
_TINY_TILE, _TINY_PACK = 64, 32


def _pack_width(n, m):
    tile = triton.next_power_of_2(n) * triton.next_power_of_2(m)
    if tile <= _TINY_TILE:
        return _TINY_PACK
    return max(1, _PACK_ELEMENTS // tile)


def packed_residuals(cost, f, g, a, b, epsilon):
    """Row and column L1 residuals of small dense problems, several per program."""
    cost, f, g, a, b, epsilon = [t.contiguous() for t in (cost, f, g, a, b, epsilon)]
    batch, n, m = cost.shape
    pack = _pack_width(n, m)
    row = torch.empty((batch,), device=cost.device, dtype=cost.dtype)
    column = torch.empty_like(row)
    _residual_packed[(triton.cdiv(batch, pack),)](
        cost, f, g, a, b, epsilon, row, column, n, m, batch,
        triton.next_power_of_2(n), triton.next_power_of_2(m), pack,
        num_warps=8 if triton.next_power_of_2(n) * triton.next_power_of_2(m) >= 8192 else 4,
    )
    return row, column, torch.maximum(row, column)


class _Resident(torch.autograd.Function):
    @staticmethod
    def forward(ctx, cost, a, b, epsilon, iterations):
        cost, a, b, epsilon = [t.contiguous() for t in (cost, a, b, epsilon)]
        batch, n, m = cost.shape
        save = any(ctx.needs_input_grad[:4])
        history = iterations + 1 if save else 0
        fh = torch.empty((history, batch, n), device=cost.device, dtype=cost.dtype)
        gh = torch.empty((history, batch, m), device=cost.device, dtype=cost.dtype)
        f, g = torch.empty_like(a), torch.empty_like(b)
        pack = _pack_width(n, m)
        if pack > 1:
            _forward_packed[(triton.cdiv(batch, pack),)](
                cost, a, b, epsilon, f, g, fh, gh, f, f, f, n, m, batch, iterations, save,
                triton.next_power_of_2(n), triton.next_power_of_2(m), pack, False, num_warps=4,
            )
        else:
            _forward[(batch,)](
                cost, a, b, epsilon, f, g, fh, gh, n, m, batch, iterations, save,
                triton.next_power_of_2(n), triton.next_power_of_2(m),
                num_warps=8 if triton.next_power_of_2(n) * triton.next_power_of_2(m) >= 8192 else 4,
            )
        ctx.save_for_backward(cost, a, b, epsilon, fh, gh)
        ctx.iterations = iterations
        return f, g

    @staticmethod
    def backward(ctx, df, dg):
        cost, a, b, epsilon, fh, gh = ctx.saved_tensors
        batch, n, m = cost.shape
        df = torch.zeros_like(a) if df is None else df.contiguous()
        dg = torch.zeros_like(b) if dg is None else dg.contiguous()
        dc, da, db, de = [torch.empty_like(t) for t in (cost, a, b, epsilon)]
        pack = _pack_width(n, m)
        if pack > 1:
            _backward_packed[(triton.cdiv(batch, pack),)](
                cost, a, b, epsilon, fh, gh, df, dg, df, dc, da, db, de,
                n, m, batch, ctx.iterations, triton.next_power_of_2(n),
                triton.next_power_of_2(m), pack, False, num_warps=4,
            )
        else:
            _backward[(batch,)](
                cost, a, b, epsilon, fh, gh, df, dg, dc, da, db, de,
                n, m, batch, ctx.iterations, triton.next_power_of_2(n), triton.next_power_of_2(m),
                num_warps=8 if triton.next_power_of_2(n) * triton.next_power_of_2(m) >= 8192 else 4,
            )
        return dc, da, db, de, None


class _ResidentPlan(torch.autograd.Function):
    """Packed fixed-K map whose forward also writes the plan and residuals, and whose
    backward starts from the plan adjoint: one launch each way."""

    @staticmethod
    def forward(ctx, cost, a, b, epsilon, iterations):
        cost, a, b, epsilon = [t.contiguous() for t in (cost, a, b, epsilon)]
        batch, n, m = cost.shape
        save = any(ctx.needs_input_grad[:4])
        history = iterations + 1 if save else 0
        fh = torch.empty((history, batch, n), device=cost.device, dtype=cost.dtype)
        gh = torch.empty((history, batch, m), device=cost.device, dtype=cost.dtype)
        f, g = torch.empty_like(a), torch.empty_like(b)
        plan = torch.empty_like(cost)
        row, column = torch.empty_like(epsilon), torch.empty_like(epsilon)
        pack = _pack_width(n, m)
        _forward_packed[(triton.cdiv(batch, pack),)](
            cost, a, b, epsilon, f, g, fh, gh, plan, row, column, n, m, batch, iterations, save,
            triton.next_power_of_2(n), triton.next_power_of_2(m), pack, True, num_warps=4,
        )
        ctx.save_for_backward(cost, a, b, epsilon, fh, gh)
        ctx.iterations = iterations
        ctx.mark_non_differentiable(row, column)
        return plan, f, g, row, column

    @staticmethod
    def backward(ctx, dplan, df, dg, _row, _column):
        cost, a, b, epsilon, fh, gh = ctx.saved_tensors
        batch, n, m = cost.shape
        df = torch.zeros_like(a) if df is None else df.contiguous()
        dg = torch.zeros_like(b) if dg is None else dg.contiguous()
        plan_grad = dplan is not None
        dplan = dplan.contiguous() if plan_grad else df
        dc, da, db, de = [torch.empty_like(t) for t in (cost, a, b, epsilon)]
        pack = _pack_width(n, m)
        _backward_packed[(triton.cdiv(batch, pack),)](
            cost, a, b, epsilon, fh, gh, df, dg, dplan, dc, da, db, de,
            n, m, batch, ctx.iterations, triton.next_power_of_2(n),
            triton.next_power_of_2(m), pack, plan_grad, num_warps=4,
        )
        return dc, da, db, de, None


def plan_fits(n, m):
    """The fused plan epilogue is available where several problems share a program."""
    return _pack_width(n, m) > 1


def finite_k_resident_plan(cost, a, b, epsilon, iterations):
    """Plan, potentials, and row/column residuals of the fixed-K map (packed shapes only)."""
    return _ResidentPlan.apply(cost, a, b, epsilon, iterations)


def finite_k_resident(cost, a, b, epsilon, iterations):
    """First-order fixed-K map for validated CUDA float32 matrices <=128x128."""
    return _Resident.apply(cost, a, b, epsilon, iterations)
