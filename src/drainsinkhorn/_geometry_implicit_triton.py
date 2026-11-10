"""Experimental first-order derivative of a converged geometry OT solution.

This is a separate derivative contract from finite/adaptive unroll. Consumers
must depend on the transport, not on the arbitrary additive dual gauge. The
Schur solve uses matrix-free P@v operations and keeps only vector workspace.
"""

from dataclasses import replace

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from ._geometry_autograd_triton import _coordinate_vjp, _distance_tile, _layout
from ._geometry_consumer_triton import _apply_prepared_transport
from ._geometry_triton import PreparedGeometry, geometry_marginal_prepared


@triton.jit
def _implicit_cost_vjp(
    X,
    Y,
    XX,
    YY,
    F,
    G,
    E,
    LF,
    LG,
    DX,
    DY,
    DE,
    N: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    XS: tl.constexpr,
    YS: tl.constexpr,
    XNS: tl.constexpr,
    YNS: tl.constexpr,
):
    batch = tl.program_id(0)
    i = tl.program_id(1) * 16 + tl.arange(0, 16)
    j = tl.program_id(2) * 32 + tl.arange(0, 32)
    cost = _distance_tile(X, Y, XX, YY, batch, i, j, N, M, D, XS, YS, XNS, YNS)
    f, g = tl.load(F + batch * N + i, i < N, 0.0), tl.load(G + batch * M + j, j < M, 0.0)
    eps = tl.load(E + batch)
    logp = (f[:, None] + g[None, :] - cost) / eps
    valid = (i[:, None] < N) & (j[None, :] < M)
    weight = tl.exp(tl.where(valid, logp, -float("inf")))
    lf = tl.load(LF + batch * N + i, i < N, 0.0)
    lg = tl.load(LG + batch * M + j, j < M, 0.0)
    h = weight * (lf[:, None] + lg[None, :]) / eps
    _coordinate_vjp(X, Y, DX, DY, h, batch, i, j, N, M, D, XS, YS, True, True)
    tl.atomic_add(DE + batch, tl.sum(tl.sum(tl.where(valid, h * logp, 0.0), 1), 0))


def _project(value):
    return value - value.mean(-1, keepdim=True)


def implicit_geometry_vjp(p, f, g, eps, df, dg, *, tolerance=1e-5, max_iterations=100):
    """Solve the gauge-projected Schur system, then contract cost adjoints.

    Actual returned marginals, rather than requested a/b, preserve the null
    vector of the finite-precision transport Hessian. This does not turn an
    unconverged forward state into a correct implicit derivative.
    """
    gauge_error = (df.sum(-1) - dg.sum(-1)).abs()
    gauge_scale = df.abs().sum(-1) + dg.abs().sum(-1)
    if bool((gauge_error > 2e-4 * gauge_scale + 1e-7).any()):
        raise ValueError(
            "implicit gradients require a gauge-invariant transport loss, not raw dual losses"
        )
    row, col = torch.empty_like(f), torch.empty_like(g)
    geometry_marginal_prepared(p, f, g, eps, row)
    geometry_marginal_prepared(p.swapped(), g, f, eps, col)

    def apply(value, transpose=False):
        geometry, left, right = (p.swapped(), g, f) if transpose else (p, f, g)
        return _apply_prepared_transport(geometry, left, right, eps, value[..., None])[..., 0]

    def schur(value):
        return _project(col * value - apply(apply(value) / row, True))

    rhs = _project(eps[:, None] * dg - apply(eps[:, None] * df / row, True))
    solution = torch.zeros_like(rhs)
    residual = rhs.clone()
    z = _project(residual / col)
    direction = z.clone()
    rz = (residual * z).sum(-1, keepdim=True)
    threshold = tolerance**2 * rhs.square().sum(-1, keepdim=True) + 1e-18
    iterations_done = 0
    for step in range(max_iterations):
        active = residual.square().sum(-1, keepdim=True) > threshold
        if step % 5 == 0 and not bool(active.any()):
            break
        product = schur(direction)
        denominator = (direction * product).sum(-1, keepdim=True)
        alpha = torch.where(active, rz / torch.where(active, denominator, 1.0), 0.0)
        solution = _project(solution + alpha * direction)
        residual = _project(residual - alpha * product)
        z = _project(residual / col)
        next_rz = (residual * z).sum(-1, keepdim=True)
        beta = torch.where(active, next_rz / torch.where(active, rz, 1.0), 0.0)
        direction = z + beta * direction
        rz = next_rz
        iterations_done = step + 1
    true_residual = schur(solution) - rhs
    relative = true_residual.norm(dim=-1) / rhs.norm(dim=-1).clamp_min(1e-12)
    if not bool(torch.isfinite(relative).all()) or bool(
        (relative > max(5 * tolerance, 1e-4)).any()
    ):
        raise RuntimeError(
            f"implicit Schur solve did not converge: relative residual {relative.tolist()}"
        )
    lg = solution
    lf = (eps[:, None] * df - apply(lg)) / row
    dx, dy, de = torch.zeros_like(p.x), torch.zeros_like(p.y), torch.zeros_like(eps)
    _implicit_cost_vjp[(p.batch, triton.cdiv(p.n, 16), triton.cdiv(p.m, 32))](
        p.x,
        p.y,
        p.x_squared,
        p.y_squared,
        f,
        g,
        eps,
        lf,
        lg,
        dx,
        dy,
        de,
        *_layout(p),
        num_warps=4,
    )
    return (dx, dy, lf, lg, de), {
        "cg_iterations": iterations_done,
        "relative_residual": relative.detach(),
    }


class _GeometryImplicit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, a, b, eps, p, options, holder):
        from .batch import _solve_prepared_geometry

        ctx.autotune = p.autotune
        result = _solve_prepared_geometry(p, a, b, eps, **options)
        if not bool(result.converged.all()):
            raise RuntimeError("implicit differentiation requires a converged forward solve")
        ctx.save_for_backward(x, y, p.x_squared, p.y_squared, result.f, result.g, eps)
        holder.append(result)
        ctx.info = {}
        holder.append(ctx.info)
        return result.f, result.g

    @staticmethod
    @once_differentiable
    def backward(ctx, df, dg):
        x, y, xx, yy, f, g, eps = ctx.saved_tensors
        gradients, info = implicit_geometry_vjp(
            PreparedGeometry(x, y, xx, yy, autotune=ctx.autotune),
            f,
            g,
            eps,
            torch.zeros_like(f) if df is None else df,
            torch.zeros_like(g) if dg is None else dg,
        )
        ctx.info.update(info)
        return (*gradients, None, None, None)


def differentiable_implicit_geometry_solve(
    p, a, b, eps, *, tolerance=1e-6, max_iterations=1000, check_every=10
):
    """Converged-transport derivative; no finite-K or gauge-loss claim."""
    if not bool((a > 0).all() & (b > 0).all()):
        raise ValueError("implicit geometry requires strictly positive marginals")
    holder = []
    options = dict(
        iterations=None,
        tolerance=tolerance,
        max_iterations=max_iterations,
        check_every=check_every,
        output="potentials",
        completion="active",
        diagnostics=False,
    )
    f, g = _GeometryImplicit.apply(p.x, p.y, a, b, eps, p, options, holder)
    return replace(
        holder[0],
        f=f,
        g=g,
        output=(f, g),
        _cost=p,
        _epsilon=eps,
        backend="triton-geometry-implicit",
        execution_details={"trace": [holder[1]]},
    )
