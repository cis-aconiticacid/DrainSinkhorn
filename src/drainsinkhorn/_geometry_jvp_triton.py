"""Fused finite-step directional derivatives for low-dimensional geometry.

This is a separate forward-mode contract: directions are explicit, and no
primal iteration history or pairwise cost matrix is retained.
"""

import torch
import triton
import triton.language as tl

from ._geometry_triton import _tiled_dot, prepare_geometry
from ._kernel_config import configured_kernel, preset_for_device


@triton.autotune(configs=[triton.Config({"BM": bm, "BN": bn}, num_warps=4)
                         for bm, bn in ((16, 32), (16, 64), (32, 32))],
                 key=["DEVICE", "WIDTH", "N", "M", "D", "P"])
@triton.jit
def _jvp_update(X, Y, XX, YY, TX, TY, OTHER, TOTHER, A, TA, E, TE, OUT, TOUT,
                N: tl.constexpr, M: tl.constexpr, D: tl.constexpr, P: tl.constexpr,
                BP: tl.constexpr, DEVICE: tl.constexpr, WIDTH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    batch = tl.program_id(0)
    i = tl.program_id(1) * BM + tl.arange(0, BM)
    q = tl.arange(0, BP)
    eps = tl.load(E + batch)
    de = tl.load(TE + batch * P + q, q < P, 0.)
    a = tl.load(A + batch * N + i, i < N, 1.)
    da = tl.load(TA + (batch * N + i[:, None]) * P + q[None, :],
                 (i[:, None] < N) & (q[None, :] < P), 0.)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    mass = tl.full((BM,), 0., tl.float32)
    tangent = tl.full((BM, BP), 0., tl.float32)
    epsilon_sum = tl.full((BM,), 0., tl.float32)
    xx = tl.load(XX + batch * N + i, i < N, 0.)
    for start in range(0, M, BN):
        j = start + tl.arange(0, BN)
        dot = _tiled_dot(X + batch * N * D, Y + batch * M * D, i, j,
                         D, 1, D, 1, D, i < N, j < M, BM, BN, 32, False)
        yy = tl.load(YY + batch * M + j, j < M, 0.)
        c = xx[:, None] + yy[None, :] - 2. * dot
        other = tl.load(OTHER + batch * M + j, j < M, 0.)
        z = (other[None, :] - c) / eps
        z = tl.where(j[None, :] < M, z, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(z, 1))
        alpha = tl.exp(maximum - new_max)
        weight = tl.exp(z - new_max[:, None])
        dc = tl.full((BM, BN, BP), 0., tl.float32)
        for dim in tl.static_range(D):
            x = tl.load(X + (batch * N + i) * D + dim, i < N, 0.)
            y = tl.load(Y + (batch * M + j) * D + dim, j < M, 0.)
            tx = tl.load(TX + ((batch * N + i[:, None]) * D + dim) * P + q[None, :],
                         (i[:, None] < N) & (q[None, :] < P), 0.)
            ty = tl.load(TY + ((batch * M + j[:, None]) * D + dim) * P + q[None, :],
                         (j[:, None] < M) & (q[None, :] < P), 0.)
            dc += 2. * (x[:, None, None] - y[None, :, None]) * (tx[:, None, :] - ty[None, :, :])
        tother = tl.load(TOTHER + (batch * M + j[:, None]) * P + q[None, :],
                        (j[:, None] < M) & (q[None, :] < P), 0.)
        tangent = tangent * alpha[:, None] + tl.sum(weight[:, :, None] * (dc - tother[None, :, :]), 1)
        epsilon_sum = epsilon_sum * alpha + tl.sum(weight * tl.where(j[None, :] < M, z, 0.), 1)
        mass = mass * alpha + tl.sum(weight, 1)
        maximum = new_max
    f = eps * (tl.log(a) - maximum - tl.log(mass))
    tf = eps * da / a[:, None] + tangent / mass[:, None]
    tf += (f / eps + epsilon_sum / mass)[:, None] * de[None, :]
    tl.store(OUT + batch * N + i, f, i < N)
    tl.store(TOUT + (batch * N + i[:, None]) * P + q[None, :], tf,
             (i[:, None] < N) & (q[None, :] < P))


@triton.autotune(configs=[triton.Config({"BM": bm, "BN": bn}, num_warps=4)
                         for bm, bn in ((16, 32), (16, 64), (32, 32))],
                 key=["DEVICE", "WIDTH", "N", "M", "D", "P"])
@triton.jit
def _jvp_transport(X, Y, XX, YY, TX, TY, F, G, TF, TG, E, TE, VALUE, TANGENT,
                   N: tl.constexpr, M: tl.constexpr, D: tl.constexpr, P: tl.constexpr,
                   BP: tl.constexpr, DEVICE: tl.constexpr, WIDTH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    batch = tl.program_id(0)
    tile = tl.program_id(1)
    i = tile * BM + tl.arange(0, BM)
    q = tl.arange(0, BP)
    eps = tl.load(E + batch)
    de = tl.load(TE + batch * P + q, q < P, 0.)
    xx = tl.load(XX + batch * N + i, i < N, 0.)
    f = tl.load(F + batch * N + i, i < N, 0.)
    tf = tl.load(TF + (batch * N + i[:, None]) * P + q[None, :],
                 (i[:, None] < N) & (q[None, :] < P), 0.)
    value = tl.full((BM,), 0., tl.float32)
    deriv = tl.full((BM, BP), 0., tl.float32)
    for start in range(0, M, BN):
        j = start + tl.arange(0, BN)
        dot = _tiled_dot(X + batch * N * D, Y + batch * M * D, i, j,
                         D, 1, D, 1, D, i < N, j < M, BM, BN, 32, False)
        yy = tl.load(YY + batch * M + j, j < M, 0.)
        c = xx[:, None] + yy[None, :] - 2. * dot
        g = tl.load(G + batch * M + j, j < M, 0.)
        logp = (f[:, None] + g[None, :] - c) / eps
        valid = (i[:, None] < N) & (j[None, :] < M)
        weight = tl.exp(tl.where(valid, logp, -float("inf")))
        dc = tl.full((BM, BN, BP), 0., tl.float32)
        for dim in tl.static_range(D):
            x = tl.load(X + (batch * N + i) * D + dim, i < N, 0.)
            y = tl.load(Y + (batch * M + j) * D + dim, j < M, 0.)
            tx = tl.load(TX + ((batch * N + i[:, None]) * D + dim) * P + q[None, :],
                         (i[:, None] < N) & (q[None, :] < P), 0.)
            ty = tl.load(TY + ((batch * M + j[:, None]) * D + dim) * P + q[None, :],
                         (j[:, None] < M) & (q[None, :] < P), 0.)
            dc += 2. * (x[:, None, None] - y[None, :, None]) * (tx[:, None, :] - ty[None, :, :])
        tg = tl.load(TG + (batch * M + j[:, None]) * P + q[None, :],
                     (j[:, None] < M) & (q[None, :] < P), 0.)
        dp = (tf[:, None, :] + tg[None, :, :] - dc - logp[:, :, None] * de[None, None, :]) / eps
        deriv += tl.sum(weight[:, :, None] * (dc + c[:, :, None] * dp), 1)
        value += tl.sum(weight * c, 1)
    tl.store(VALUE + batch * N + i, value, i < N)
    tl.store(TANGENT + (batch * N + i[:, None]) * P + q[None, :], deriv,
             (i[:, None] < N) & (q[None, :] < P))


@torch.no_grad()
def geometry_transport_jvp(x, y, a, b, epsilon, tx, ty, *, ta=None, tb=None,
                           te=None, iterations=16, autotune=None):
    """Fixed-K scalar transport cost and P explicit parameter directions.

    x/y: [B,N/M,D], tx/ty: [B,N/M,D,P]. Marginal/epsilon directions
    use an appended P axis. Supports 1..7 directions and D<=3. This
    computes a finite map derivative, not an implicit derivative.
    """
    if not isinstance(iterations, int) or iterations < 1 or x.shape[-1] > 3 or not 1 <= tx.shape[-1] <= 7:
        raise ValueError("JVP requires iterations>=1, D<=3, and 1..7 directions")
    p = prepare_geometry(x, y, autotune=autotune)
    count = tx.shape[-1]
    if tx.shape != (*x.shape, count) or ty.shape != (*y.shape, count):
        raise ValueError("coordinate tangents must append the same direction axis")
    if a.shape != x.shape[:2] or b.shape != y.shape[:2] or epsilon.shape != (x.shape[0],):
        raise ValueError("marginals/epsilon must have the batched primal shapes")
    a, b, epsilon, tx, ty = (t.float().contiguous() for t in (a, b, epsilon, tx, ty))
    if not bool(torch.isfinite(a).all() & torch.isfinite(b).all() & torch.isfinite(epsilon).all()):
        raise ValueError("JVP marginals and epsilon must be finite")
    if not bool((a > 0).all() & (b > 0).all() & (epsilon > 0).all()):
        raise ValueError("JVP requires positive marginals and epsilon")
    if not torch.allclose(a.sum(-1), b.sum(-1), rtol=1e-5, atol=1e-7):
        raise ValueError("balanced JVP requires equal source and target mass")
    ta = a.new_zeros((*a.shape, count)) if ta is None else ta.float().contiguous()
    tb = b.new_zeros((*b.shape, count)) if tb is None else tb.float().contiguous()
    te = epsilon.new_zeros((*epsilon.shape, count)) if te is None else te.float().contiguous()
    if ta.shape != (*a.shape, count) or tb.shape != (*b.shape, count) or te.shape != (*epsilon.shape, count):
        raise ValueError("marginal/epsilon tangents must append the direction axis")
    if any(t.device != x.device for t in (a, b, epsilon, tx, ty, ta, tb, te)):
        raise ValueError("JVP inputs must share one CUDA device")
    f, g = torch.empty_like(a), torch.zeros_like(b)
    tf, tg = torch.empty_like(ta), torch.zeros_like(tb)
    bn = min(64, preset_for_device(x.device).ragged_bn)
    update_kernel, launch_kwargs = configured_kernel(
        _jvp_update, p.autotune, BM=16, BN=bn, num_warps=4)
    transport_kernel, _ = configured_kernel(
        _jvp_transport, p.autotune, **launch_kwargs)
    with torch.cuda.device(x.device):
        for _ in range(iterations):
            update_kernel[lambda meta: (p.batch, triton.cdiv(p.n, meta["BM"]))](
                p.x, p.y, p.x_squared, p.y_squared, tx, ty, g, tg, a, ta, epsilon, te, f, tf,
                p.n, p.m, p.dimension, count, triton.next_power_of_2(count), p.x.device.index, p.batch, **launch_kwargs)
            update_kernel[lambda meta: (p.batch, triton.cdiv(p.m, meta["BM"]))](
                p.y, p.x, p.y_squared, p.x_squared, ty, tx, f, tf, b, tb, epsilon, te, g, tg,
                p.m, p.n, p.dimension, count, triton.next_power_of_2(count), p.x.device.index, p.batch, **launch_kwargs)
        values = a.new_empty((p.batch, p.n))
        tangents = a.new_empty((*values.shape, count))
        transport_kernel[lambda meta: (p.batch, triton.cdiv(p.n, meta["BM"]))](
            p.x, p.y, p.x_squared, p.y_squared, tx, ty, f, g, tf, tg, epsilon, te, values, tangents,
            p.n, p.m, p.dimension, count, triton.next_power_of_2(count), p.x.device.index, p.batch, **launch_kwargs)
    return values.sum(1), tangents.sum(1)
