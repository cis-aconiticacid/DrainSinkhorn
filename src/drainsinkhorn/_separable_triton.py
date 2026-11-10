"""Fused Sinkhorn for small two-dimensional Cartesian supports.

The additive-cost LSE factorization follows LogSinkhornGPU's
``softmin_cuda_image`` (OTGroupGoe/LogSinkhornGPU, commit 58ac43cc).
Here both axis transforms, iterations and same-iterate marginal checks share
one program per problem. There is no full cost/plan buffer or host loop.
"""

from __future__ import annotations

import torch

from ._batch_types import BatchSolveResult
from ._kernel_config import configured_kernel, preset_for_device
from ._dense_triton import tl, triton


def solve_separable(prepared, a, b, epsilon, *, iterations, tolerance,
                    max_iterations, check_every, completion, diagnostics):
    """Execute an explicitly requested, validated Cartesian inference solve."""
    shapes = prepared.grid_shapes
    if shapes is None or max(*shapes[0], *shapes[1]) > 16:
        raise ValueError("separable execution requires grid_shapes with each axis <=16")
    if completion not in ("active", "static"):
        raise ValueError("separable execution supports active or static completion")
    nx, ny = shapes[0]
    mx, my = shapes[1]
    batch = a.shape[0]
    a, b, epsilon = a.contiguous(), b.contiguous(), epsilon.contiguous()
    f, g = torch.empty_like(a), torch.empty_like(b)
    row, col = torch.empty_like(epsilon), torch.empty_like(epsilon)
    steps = torch.empty(batch, device=a.device, dtype=torch.int64)
    cap = max_iterations if iterations is None else iterations
    early_exit = iterations is None and completion == "active"
    kernel, launch_kwargs = configured_kernel(
        _solve, prepared.autotune,
        num_warps=preset_for_device(a.device).separable_warps)
    kernel[(batch,)](
        prepared.x, prepared.y, a, b, epsilon, f, g, row, col, steps,
        *prepared.x.stride(), *prepared.y.stride(),
        nx, ny, mx, my, *(triton.next_power_of_2(n) for n in (nx, ny, mx, my)),
        cap, check_every, tolerance, early_exit, batch,
        torch.cuda.get_device_name(a.device),
        **launch_kwargs,
    )
    residual = torch.maximum(row, col)
    converged = residual <= tolerance
    logical = []
    if diagnostics:
        # This final transfer is for requested telemetry only, not loop control.
        summary = torch.stack((steps, converged.long()), dim=1).cpu().tolist()
        retired = {}
        for depth, passed in summary:
            if passed and early_exit:
                retired[depth] = retired.get(depth, 0) + 1
        remaining = batch
        logical = [batch]
        for start in range(0, max(depth for depth, _ in summary), check_every):
            end = min(start + check_every, cap)
            logical.extend([remaining] * (end - start))
            remaining -= retired.get(end, 0)
            logical.append(remaining)
    return BatchSolveResult(
        f=f, g=g, output=(f, g), plan=None, transport_cost=None, regularized_value=None,
        iterations_per_problem=steps, converged=converged, residual=residual,
        row_residual=row, column_residual=col,
        active_width_trace=(batch,) if diagnostics else (),
        logical_active_width_trace=tuple(logical),
        active_ids_trace=(tuple(range(batch)),) if diagnostics else (),
        backend="triton-separable-resident", completion=completion,
        output_kind="potentials", heterogeneous=False, host_synchronizations=0,
    )


if triton is not None:

    @triton.jit
    def _lse(values, AXIS: tl.constexpr):
        maximum = tl.max(values, AXIS)
        # A whole axis slice can have zero mass. Its LSE must stay -inf,
        # rather than producing NaN from -inf - -inf.
        shift = tl.where(maximum == -float("inf"), 0., maximum)
        total = tl.sum(tl.exp(values - tl.expand_dims(shift, AXIS)), AXIS)
        return maximum + tl.log(total)

    @triton.jit
    def _transform(h, c0, c1):
        # h[N0,N1] -> intermediate[N0,M1] -> result[M0,M1].
        # Costs are already divided by epsilon. Only small axis-product
        # scratch tiles exist: never an (M0*M1) x (N0*N1) matrix.
        intermediate = _lse(h[:, None, :] - c1[None, :, :], 2)
        return _lse(intermediate[None, :, :] - c0[:, :, None], 1)

    @triton.autotune(
        configs=[triton.Config({}, num_warps=w) for w in (4, 8)],
        key=["X0", "X1", "Y0", "Y1", "BATCH", "DEVICE", "CAP", "CHECK", "EARLY_EXIT"],
    )
    @triton.jit
    def _solve(X, Y, A, B, E, F, G, ROW, COL, STEPS,
               XB: tl.constexpr, XP: tl.constexpr, XD: tl.constexpr,
               YB: tl.constexpr, YP: tl.constexpr, YD: tl.constexpr,
               X0: tl.constexpr, X1: tl.constexpr, Y0: tl.constexpr, Y1: tl.constexpr,
               RX0: tl.constexpr, RX1: tl.constexpr, RY0: tl.constexpr, RY1: tl.constexpr,
               CAP: tl.constexpr, CHECK: tl.constexpr, TOL: tl.constexpr,
               EARLY_EXIT: tl.constexpr, BATCH: tl.constexpr, DEVICE: tl.constexpr):
        pid = tl.program_id(0)
        i0, i1 = tl.arange(0, RX0), tl.arange(0, RX1)
        j0, j1 = tl.arange(0, RY0), tl.arange(0, RY1)
        x0 = tl.load(X + pid * XB + i0 * X1 * XP, i0 < X0, 0.)
        x1 = tl.load(X + pid * XB + i1 * XP + XD, i1 < X1, 0.)
        y0 = tl.load(Y + pid * YB + j0 * Y1 * YP, j0 < Y0, 0.)
        y1 = tl.load(Y + pid * YB + j1 * YP + YD, j1 < Y1, 0.)
        eps = tl.load(E + pid)
        d0 = x0[:, None] - y0[None, :]
        d1 = x1[:, None] - y1[None, :]
        c0 = tl.where((i0[:, None] < X0) & (j0[None, :] < Y0),
                      d0 * d0 / eps, float("inf"))
        c1 = tl.where((i1[:, None] < X1) & (j1[None, :] < Y1),
                      d1 * d1 / eps, float("inf"))
        ai = i0[:, None] * X1 + i1[None, :]
        bj = j0[:, None] * Y1 + j1[None, :]
        av = (i0[:, None] < X0) & (i1[None, :] < X1)
        bv = (j0[:, None] < Y0) & (j1[None, :] < Y1)
        a = tl.load(A + pid * X0 * X1 + ai, av, 0.)
        b = tl.load(B + pid * Y0 * Y1 + bj, bv, 0.)
        la, lb = tl.log(a), tl.log(b)
        # Store dimensionless potentials locally; physical f/g are written once.
        f = tl.full((RX0, RX1), 0., tl.float32)
        g = tl.where(bv, 0., -float("inf"))
        g_lse = tl.full((RY0, RY1), 0., tl.float32)
        step = 0
        passed = False
        row, col = float("inf"), float("inf")
        if CAP == 0:
            rows = tl.where(av, tl.exp(_transform(g, c0, c1)), 0.)
            cols = tl.where(bv, tl.exp(_transform(f, tl.trans(c0), tl.trans(c1))), 0.)
            row = tl.sum(tl.sum(tl.abs(rows - a), 1), 0)
            col = tl.sum(tl.sum(tl.abs(cols - b), 1), 0)
        while (step < CAP) & (~passed | (not EARLY_EXIT)):
            rounds = tl.minimum(CHECK, CAP - step)
            for _ in range(rounds):
                f = tl.where(a > 0., la - _transform(g, c0, c1), -float("inf"))
                g_lse = _transform(f, tl.trans(c0), tl.trans(c1))
                g = tl.where(b > 0., lb - g_lse, -float("inf"))
            # g_lse used the final f and remains valid for the final (f,g).
            # Reuse it for column verification; never replace the error by zero.
            rows = tl.where(a > 0., tl.exp(f + _transform(g, c0, c1)), 0.)
            cols = tl.where(b > 0., tl.exp(g + g_lse), 0.)
            row = tl.sum(tl.sum(tl.abs(rows - a), 1), 0)
            col = tl.sum(tl.sum(tl.abs(cols - b), 1), 0)
            step += rounds
            passed = (row <= TOL) & (col <= TOL)
        tl.store(F + pid * X0 * X1 + ai, f * eps, av)
        tl.store(G + pid * Y0 * Y1 + bj, g * eps, bv)
        tl.store(ROW + pid, row)
        tl.store(COL + pid, col)
        tl.store(STEPS + pid, step)
