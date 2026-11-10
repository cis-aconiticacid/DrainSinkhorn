"""First-order, matrix-free VJPs for the executed geometry Sinkhorn map.

Checkpoints hold only potentials. Reverse tiles contract cost adjoints into
coordinates immediately; no full cost, plan, or cost-gradient scratch exists.
Discrete stopping decisions are fixed to the forward path, not differentiated.
"""

import math
from dataclasses import replace

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from ._geometry_triton import PreparedGeometry, _tiled_dot, geometry_lse_update_prepared


@triton.jit
def _distance_tile(
    X,
    Y,
    XX,
    YY,
    batch,
    i,
    j,
    N: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    XS: tl.constexpr,
    YS: tl.constexpr,
    XNS: tl.constexpr,
    YNS: tl.constexpr,
):
    dot = _tiled_dot(
        X + batch * XS, Y + batch * YS, i, j, D, 1, D, 1, D,
        i < N, j < M, 16, 32, 32, False,
    )
    xx = tl.load(XX + batch * XNS + i, i < N, 0)
    yy = tl.load(YY + batch * YNS + j, j < M, 0)
    return xx[:, None] + yy[None, :] - 2.0 * dot


@triton.jit
def _coordinate_vjp(
    X,
    Y,
    DX,
    DY,
    h,
    batch,
    i,
    j,
    N: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    XS: tl.constexpr,
    YS: tl.constexpr,
    WANT_X: tl.constexpr,
    WANT_Y: tl.constexpr,
):
    """Contract the cost adjoint only into requested coordinate gradients."""
    row = tl.sum(h, 1)
    col = tl.sum(h, 0)
    for start in range(0, D, 32):
        k = start + tl.arange(0, 32)
        xm = (i[:, None] < N) & (k[None, :] < D)
        ym = (j[:, None] < M) & (k[None, :] < D)
        x = tl.load(X + batch * XS + i[:, None] * D + k[None, :], xm, 0)
        y = tl.load(Y + batch * YS + j[:, None] * D + k[None, :], ym, 0)
        if WANT_X:
            dx = 2.0 * (row[:, None] * x - tl.dot(h, y, input_precision="ieee"))
            tl.atomic_add(DX + (batch * N + i[:, None]) * D + k[None, :], dx, xm)
        if WANT_Y:
            dy = 2.0 * (col[:, None] * y - tl.dot(tl.trans(h), x, input_precision="ieee"))
            tl.atomic_add(DY + (batch * M + j[:, None]) * D + k[None, :], dy, ym)


@triton.jit(do_not_specialize=["step", "other_step", "out_step"])
def _update_vjp(
    X,
    Y,
    XX,
    YY,
    OTHER,
    OUT,
    A,
    E,
    UP,
    IDS,
    DX,
    DY,
    DOTHER,
    DA,
    DE,
    FINAL_UP,
    DEPTHS,
    NEXT_ADJOINT,
    step,
    OTHER_OFFSETS,
    OUT_OFFSETS,
    other_step,
    out_step,
    PACKED_HISTORY: tl.constexpr,
    N: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    XS: tl.constexpr,
    YS: tl.constexpr,
    XNS: tl.constexpr,
    YNS: tl.constexpr,
    WANT_X: tl.constexpr,
    WANT_Y: tl.constexpr,
    WANT_A: tl.constexpr,
    WANT_E: tl.constexpr,
    ADD_FINAL: tl.constexpr,
    RESET_NEXT: tl.constexpr,
):
    batch = tl.load(IDS + tl.program_id(0))
    i = tl.program_id(1) * 16 + tl.arange(0, 16)
    j = tl.program_id(2) * 32 + tl.arange(0, 32)
    if RESET_NEXT and tl.program_id(2) == 0:
        # The g VJP clears the *other* dg buffer while reading the current dg.
        # Its launch completes before the following f VJP accumulates there.
        tl.store(NEXT_ADJOINT + batch * N + i, 0.0, i < N)
    c = _distance_tile(X, Y, XX, YY, batch, i, j, N, M, D, XS, YS, XNS, YNS)
    a = tl.load(A + batch * N + i, i < N, 1)
    out_base = batch * N
    other_base = batch * M
    if PACKED_HISTORY:
        out_base = tl.load(OUT_OFFSETS + batch) + out_step * N
        other_base = tl.load(OTHER_OFFSETS + batch) + other_step * M
    out = tl.load(OUT + out_base + i, i < N, 0)
    other = tl.load(OTHER + other_base + j, j < M, 0)
    eps = tl.load(E + batch)
    up = tl.load(UP + batch * N + i, i < N, 0)
    if ADD_FINAL:
        # Add the returned f's adjoint exactly at this lane's forward depth.
        # This fuses the per-step eq/where/add with the reverse row update.
        terminal = tl.load(FINAL_UP + batch * N + i, i < N, 0)
        up += tl.where(tl.load(DEPTHS + batch) == step, terminal, 0.0)
    w = tl.exp((out[:, None] + other[None, :] - c) / eps - tl.log(a[:, None]))
    h = tl.where((i[:, None] < N) & (j[None, :] < M), up[:, None] * w, 0.0)
    if WANT_X or WANT_Y:
        _coordinate_vjp(X, Y, DX, DY, h, batch, i, j, N, M, D, XS, YS, WANT_X, WANT_Y)
    tl.atomic_add(DOTHER + batch * M + j, -tl.sum(h, 0), j < M)
    if WANT_A and tl.program_id(2) == 0:
        tl.store(DA + batch * N + i, tl.load(DA + batch * N + i, i < N, 0) + up * eps / a, i < N)
    if WANT_E:
        de = tl.sum(tl.sum(h * (other[None, :] - c) / eps, 1), 0)
        if tl.program_id(2) == 0:
            de += tl.sum(up * out / eps, 0)
        tl.atomic_add(DE + batch, de)


@triton.jit
def _consumer_vjp(
    X,
    Y,
    XX,
    YY,
    F,
    G,
    E,
    V,
    Z,
    LSE,
    UP,
    DX,
    DY,
    DF,
    DG,
    DE,
    DV,
    N: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    XS: tl.constexpr,
    YS: tl.constexpr,
    XNS: tl.constexpr,
    YNS: tl.constexpr,
    MODE: tl.constexpr,
    WANT_X: tl.constexpr,
    WANT_Y: tl.constexpr,
    WANT_F: tl.constexpr,
    WANT_G: tl.constexpr,
    WANT_E: tl.constexpr,
    WANT_V: tl.constexpr,
):
    """MODE: plan=0, transport=1, regularized=2, apply=3, row-normalized=4."""
    batch = tl.program_id(0)
    i = tl.program_id(1) * 16 + tl.arange(0, 16)
    j = tl.program_id(2) * 32 + tl.arange(0, 32)
    valid = (i[:, None] < N) & (j[None, :] < M)
    c = _distance_tile(X, Y, XX, YY, batch, i, j, N, M, D, XS, YS, XNS, YNS)
    eps = tl.load(E + batch)
    f = tl.load(F + batch * N + i, i < N, 0)
    g = tl.load(G + batch * M + j, j < M, 0)
    logp = (f[:, None] + g[None, :] - c) / eps
    if MODE == 4:
        lse = tl.load(LSE + batch * N + i, i < N, 0)
        logp -= lse[:, None]
    p = tl.exp(tl.where(valid, logp, -float("inf")))
    # Zero-mass forward consumers may still differentiate values. Avoid
    # producing 0 * -inf in unused coordinate/epsilon adjoints.
    logp = tl.where(p > 0, logp, 0.0)
    direct_c = tl.full((16, 32), 0.0, tl.float32)
    direct_e = tl.full((16, 32), 0.0, tl.float32)
    # Values-only differentiation needs P.T @ upstream, but no dP or
    # coordinate/dual contractions. Compile those operations out completely.
    WANT_STATE: tl.constexpr = WANT_X or WANT_Y or (WANT_F and MODE != 4) or WANT_G or WANT_E
    if MODE == 0:
        dp = tl.load(UP + (batch * N + i[:, None]) * M + j[None, :], valid, 0)
    elif MODE <= 2:
        u = tl.load(UP + batch)
        dp = c * u
        direct_c = p * u
        if MODE == 2:
            dp += eps * logp * u
            direct_e = p * (logp - 1.0) * u
    else:
        dp = tl.full((16, 32), 0.0, tl.float32)
        for start in range(0, C, 32):
            k = start + tl.arange(0, 32)
            u = tl.load(
                UP + (batch * N + i[:, None]) * C + k[None, :],
                (i[:, None] < N) & (k[None, :] < C),
                0,
            )
            if WANT_STATE:
                v = tl.load(
                    V + (batch * M + j[:, None]) * C + k[None, :],
                    (j[:, None] < M) & (k[None, :] < C),
                    0,
                )
                dp += tl.dot(u, tl.trans(v), input_precision="ieee")
                if MODE == 4:
                    z = tl.load(
                        Z + (batch * N + i[:, None]) * C + k[None, :],
                        (i[:, None] < N) & (k[None, :] < C),
                        0,
                    )
                    dp -= tl.sum(u * z, 1)[:, None]
            if WANT_V:
                dv = tl.dot(tl.trans(p), u, input_precision="ieee")
                tl.atomic_add(
                    DV + (batch * M + j[:, None]) * C + k[None, :],
                    dv,
                    (j[:, None] < M) & (k[None, :] < C),
                )
    h = tl.where(valid, p * dp / eps, 0.0)
    if WANT_X or WANT_Y:
        _coordinate_vjp(
            X, Y, DX, DY, direct_c - h, batch, i, j, N, M, D, XS, YS, WANT_X, WANT_Y
        )
    if WANT_F and MODE != 4:
        tl.atomic_add(DF + batch * N + i, tl.sum(h, 1), i < N)
    if WANT_G:
        tl.atomic_add(DG + batch * M + j, tl.sum(h, 0), j < M)
    if WANT_E:
        tl.atomic_add(DE + batch, tl.sum(tl.sum(tl.where(valid, direct_e - h * logp, 0), 1), 0))


def _layout(p):
    return (
        p.n,
        p.m,
        p.dimension,
        p.x.stride(0),
        p.y.stride(0),
        p.x_squared.stride(0),
        p.y_squared.stride(0),
    )


def _half_vjp(
    p, other, out, a, eps, up, ids, dx, dy, da, de,
    *, final_up=None, depths=None, step=0, dother=None, next_adjoint=None,
    history_offsets=None, history_steps=(0, 0),
):
    if dother is None:
        dother = (other.new_zeros((p.batch, p.m)) if history_offsets is not None
                  else torch.zeros_like(other))
    _update_vjp[(ids.numel(), triton.cdiv(p.n, 16), triton.cdiv(p.m, 32))](
        p.x,
        p.y,
        p.x_squared,
        p.y_squared,
        other,
        out,
        a,
        eps,
        up.contiguous(),
        ids,
        dx,
        dy,
        dother,
        da,
        de,
        final_up,
        depths,
        next_adjoint,
        step,
        *(history_offsets if history_offsets is not None else (None, None)),
        *history_steps,
        history_offsets is not None,
        *_layout(p),
        WANT_X=dx is not None,
        WANT_Y=dy is not None,
        WANT_A=da is not None,
        WANT_E=de is not None,
        ADD_FINAL=final_up is not None,
        RESET_NEXT=next_adjoint is not None,
        num_warps=4,
    )
    return dother


class _GeometrySolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, a, b, eps, options, holder, prepared):
        from .batch import _solve_prepared_geometry

        p = prepared
        ctx.autotune = p.autotune
        options = dict(options)
        ctx.full_history = options.pop("_full_history", False)
        ctx.compact_history = options.pop("_compact_history", False)
        if ctx.compact_history and (not ctx.full_history or options["iterations"] is not None):
            raise ValueError("compact history requires adaptive full history")
        ctx.reuse_adjoint = options.pop("_reuse_adjoint", True)
        ctx.backward_steps = options.pop("_backward_steps", None)
        ctx.reverse_plan = options.pop("_reverse_plan", None)
        if ctx.backward_steps is not None and (
            options["iterations"] is None or options["completion"] != "static"
            or not 1 <= ctx.backward_steps <= options["iterations"]
        ):
            raise ValueError("truncated reverse requires fixed K and 1<=backward_steps<=K")
        checkpoints = {0: torch.zeros_like(b)} if not ctx.full_history else {}
        stride = options.pop("_checkpoint_stride", None) or max(
            1, math.isqrt(options["iterations"] or options["max_iterations"]))
        replay = {"stride": stride, "checkpoints": checkpoints}
        if ctx.full_history:
            steps = options["iterations"] if options["iterations"] is not None else options["max_iterations"]
            if ctx.backward_steps is not None:
                replay["history_start"] = steps - ctx.backward_steps
                steps = ctx.backward_steps
            # Each LSE update writes directly into its history slice. No
            # per-step copy and no pairwise cost/transport matrix is saved.
            replay["history"] = (
                a.new_empty((steps, *a.shape)),
                b.new_empty((steps + 1, *b.shape)),
            )
            replay["history"][1][0].zero_()
        result = _solve_prepared_geometry(p, a, b, eps, **options, _replay=replay)
        holder.append(result)
        keys = sorted(checkpoints)
        ctx.depths = ([options["iterations"]] * p.batch if options["iterations"] is not None
                      else replay["depths"].cpu().tolist())
        states = replay["history"] if ctx.full_history else [checkpoints[k] for k in keys]
        if ctx.compact_history:
            states = _pack_geometry_history(*states, ctx.depths)
        # Norms are immutable prepared data, not separate differentiation
        # inputs: _coordinate_vjp already differentiates the whole distance.
        ctx.save_for_backward(
            x, y, p.x_squared, p.y_squared, a, b, eps,
            *states
        )
        ctx.keys = keys
        # Fixed work already has a host-known depth. Only adaptive stopping
        # needs to transfer the actual per-problem decisions for reverse replay.
        ctx.stride = stride
        return result.f, result.g

    @staticmethod
    @once_differentiable
    def backward(ctx, df, dg):
        reverse = geometry_solve_vjp if ctx.reverse_plan is None else ctx.reverse_plan.run
        return reverse(
            ctx.saved_tensors, df, dg, needs_input_grad=ctx.needs_input_grad[:5],
            depths=ctx.depths, full_history=ctx.full_history,
            reuse_adjoint=ctx.reuse_adjoint, keys=ctx.keys, stride=ctx.stride,
            backward_steps=ctx.backward_steps,
            compact_history=ctx.compact_history, autotune=ctx.autotune,
        ) + (None, None, None)


def _pack_geometry_history(f, g, depths):
    """Retain committed lane histories; reverse loads offsets directly.

    This first prototype compacts after forward. It reduces retained state, not
    the peak allocation of forward's fixed-capacity history.
    """
    packed, offsets = [], []
    for state, extra in ((f, 0), (g, 1)):
        lengths = torch.tensor([d + extra for d in depths], device=state.device)
        offsets.append(torch.cat((lengths.new_zeros(1), lengths.cumsum(0)[:-1])) * state.shape[-1])
        valid = torch.arange(state.shape[0], device=state.device)[None, :] < lengths[:, None]
        packed.append(state.transpose(0, 1)[valid].contiguous())
    return (*packed, *offsets)


def geometry_solve_vjp(saved_tensors, df, dg, *, needs_input_grad, depths,
                       full_history, reuse_adjoint=True, keys=(), stride=1,
                       device_schedule=None, backward_steps=None, compact_history=False, autotune=True):
    """Shared reverse schedule for eager autograd and captured fixed-K training."""
    x, y, xx, yy, a, b, eps, *states = saved_tensors
    p = PreparedGeometry(x, y, xx, yy, autotune=autotune)
    dx, dy, da, db, de = (
        torch.zeros_like(t) if needed else None
        for t, needed in zip((x, y, a, b, eps), needs_input_grad)
    )
    df = torch.zeros_like(a) if df is None else df.contiguous()
    dg = torch.zeros_like(b) if dg is None else dg.contiguous()
    end = max(depths)
    first_reverse = 1 if backward_steps is None else end - backward_steps + 1
    # A single reverse step has no later step to reuse these buffers.
    # Keep its original execution instead of paying two setup copies.
    reuse_adjoint = reuse_adjoint and end > 1
    if reuse_adjoint:
        # Own both buffers: caller cotangents may be shared by other edges.
        # Short-depth lanes retain their terminal dg until they join reverse.
        dg, next_dg = dg.clone(), dg.clone()
    depth_values = depths
    if device_schedule is None:
        depths = torch.tensor(depth_values, device=x.device)
        schedules = {
            depth: torch.tensor(
                [i for i, k in enumerate(depth_values) if k >= depth],
                device=x.device, dtype=torch.long,
            ) for depth in sorted(set(depth_values))
        }
    else:
        depths, schedules = device_schedule
    boundaries = sorted(schedules)
    loga, logb = (None, None) if full_history else (a.log(), b.log())
    segments = [(first_reverse - 1, None)] if full_history else list(zip(keys, states))
    saved_g = dict(segments) if not full_history else {}
    for start, checkpoint in reversed(segments):
        if start >= end:
            continue
        stop = end if full_history else min(start + stride, end)
        if stop < first_reverse:
            continue
        g = checkpoint
        segment = []
        for step in range(start + 1, stop + 1):
            ids = schedules[next(k for k in boundaries if k >= step)]
            if full_history:
                f_history, g_history = states[:2]
                if compact_history:
                    segment.append((g_history, f_history, g_history, ids))
                else:
                    segment.append((g_history[step - first_reverse], f_history[step - first_reverse],
                                    g_history[step - first_reverse + 1], ids))
                continue
            # Replay only reads the current active IDs, which shrink with
            # depth. Inactive slots never become inputs to a later tile.
            f = torch.empty_like(a)
            geometry_lse_update_prepared(p, g, loga, eps, f, ids)
            # A saved segment boundary is the actual forward g. Reusing it
            # avoids reconstructing a state that is already retained.
            ng = saved_g.get(step)
            if ng is None:
                ng = torch.empty_like(g)
                geometry_lse_update_prepared(p.swapped(), f, logb, eps, ng, ids)
            segment.append((g, f, ng, ids))
            g = ng
        for offset in range(len(segment) - 1, -1, -1):
            step = start + offset + 1
            if step < first_reverse:
                break
            previous, f, g, ids = segment[offset]
            from_g = _half_vjp(
                p.swapped(), f, g, b, eps, dg, ids, dy, dx, db, de,
                next_adjoint=next_dg if reuse_adjoint else None,
                history_offsets=(states[2], states[3]) if compact_history else None,
                history_steps=(step - 1, step),
            )
            previous_dg = _half_vjp(
                p, previous, f, a, eps, from_g, ids, dx, dy, da, de,
                final_up=df, depths=depths, step=step,
                dother=next_dg if reuse_adjoint else None,
                history_offsets=(states[3], states[2]) if compact_history else None,
                history_steps=(step - 1, step - 1),
            )
            if reuse_adjoint:
                dg, next_dg = previous_dg, dg
            else:
                dg = torch.where((depths >= step)[:, None], previous_dg, dg)
    return dx, dy, da, db, de


def differentiable_geometry_solve(p, a, b, eps, *, _full_history=False, _reuse_adjoint=True,
                                  _checkpoint_stride=None, _backward_steps=None,
                                  _reverse_plan=None, _compact_history=False, **options):
    if bool((a <= 0).any()) or bool((b <= 0).any()):
        raise ValueError("geometry unroll requires strictly positive marginals")
    holder = []
    # Shared by public history policies and private development comparisons.
    options["_full_history"] = _full_history
    options["_compact_history"] = _compact_history
    options["_reuse_adjoint"] = _reuse_adjoint
    options["_checkpoint_stride"] = _checkpoint_stride
    options["_backward_steps"] = _backward_steps
    options["_reverse_plan"] = _reverse_plan
    f, g = _GeometrySolve.apply(p.x, p.y, a, b, eps, options, holder, p)
    return replace(holder[0], f=f, g=g, output=(f, g), backend="triton-geometry-unroll")


class _GeometryConsumer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, f, g, eps, values, mode, prepared):
        from ._geometry_consumer_triton import _apply_prepared_transport, geometry_output

        p = prepared
        ctx.autotune = p.autotune
        lse = torch.empty_like(f) if mode == 4 else None
        if mode >= 3:
            out = _apply_prepared_transport(
                p,
                f,
                g,
                eps,
                values,
                normalization="row" if mode == 4 else None,
                _normalization_lse=lse,
            )
        else:
            out = geometry_output(
                p, f, g, eps, ("plan", "transport_cost", "regularized_value")[mode]
            )
        ctx.save_for_backward(x, y, p.x_squared, p.y_squared, f, g, eps, values, out, lse)
        ctx.mode = mode
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        x, y, xx, yy, f, g, eps, v, out, lse = ctx.saved_tensors
        p = PreparedGeometry(x, y, xx, yy, autotune=ctx.autotune)
        dx, dy, df, dg, de, dv = (
            torch.zeros_like(t) if needed else None
            for t, needed in zip((x, y, f, g, eps, v), ctx.needs_input_grad[:6])
        )
        _consumer_vjp[(p.batch, triton.cdiv(p.n, 16), triton.cdiv(p.m, 32))](
            x,
            y,
            p.x_squared,
            p.y_squared,
            f,
            g,
            eps,
            v,
            out,
            lse,
            upstream.contiguous(),
            dx,
            dy,
            df,
            dg,
            de,
            dv,
            p.n,
            p.m,
            p.dimension,
            v.shape[-1],
            x.stride(0),
            y.stride(0),
            p.x_squared.stride(0),
            p.y_squared.stride(0),
            ctx.mode,
            WANT_X=dx is not None,
            WANT_Y=dy is not None,
            WANT_F=df is not None,
            WANT_G=dg is not None,
            WANT_E=de is not None,
            WANT_V=dv is not None,
            num_warps=4,
        )
        return dx, dy, df, dg, de, dv, None, None


def geometry_consumer(p, f, g, eps, mode, values=None):
    if values is None:
        values = torch.empty(0, device=f.device)
    return _GeometryConsumer.apply(
        p.x,
        p.y,
        f.contiguous(),
        g.contiguous(),
        eps.contiguous(),
        values.contiguous(),
        mode,
        p,
    )
