"""Batched squared-Euclidean LSE updates derived from FlashSinkhorn.

The public primitive in this module evaluates the standard (unshifted) dual
update

``out[b, i] = epsilon[b] * (log_marginal[b, i] -
logsumexp((other[b, j] - ||x[b, i] - y[b, j]||^2) / epsilon[b]))``.

The candidate axis is native to one Triton launch.  ``active_ids`` changes
the first grid dimension and indexes the original batch slots; untouched
slots in ``out`` are never written.  The minimal dot-product and online-LSE
helper bodies below are derived from FlashSinkhorn upstream commit
`82a6d32f43f136c5db195b27be474c477a28f37f`, file
`flash_sinkhorn/kernels/_triton_helpers.py`, under its MIT license. They are
kept local so this geometry primitive does not require a runtime import of
private upstream modules.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ._kernel_config import configured_kernel, preset_for_device, resolve_autotune

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_BLOCK_M = 128
_BLOCK_N = 128
_BLOCK_K = 32
_NUM_WARPS = 4
_NUM_STAGES = 2
_MARGINAL_BLOCK_M = 64
_MARGINAL_BLOCK_N = 128
_MARGINAL_BLOCK_K = 32
_MARGINAL_NUM_WARPS = 4
_MARGINAL_NUM_STAGES = 2


def _geometry_autotune_configs() -> list[triton.Config]:
    """Bounded configs for the native-B geometry half-step."""

    return [
        triton.Config(
            {"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 16},
            num_warps=4, num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 16},
            num_warps=4, num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": _BLOCK_M, "BLOCK_N": _BLOCK_N, "BLOCK_K": _BLOCK_K},
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 16},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 16},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32},
            num_warps=4,
            num_stages=3,
        ),
    ]


def _size_cache_key(size: int) -> int:
    """Bucket support sizes without making the exact size an autotune key."""

    return triton.next_power_of_2(size) if size < 32 else (32 + size // 32)


def _width_cache_key(width: int) -> int:
    """Bucket launch width by the largest power of two no larger than width."""

    return max(1, 1 << (width.bit_length() - 1))


@triton.jit
def _tiled_dot(
    x_ptr,
    y_ptr,
    offs_m,
    offs_n,
    stride_x0,
    stride_x1,
    stride_y0,
    stride_y1,
    D: tl.constexpr,
    mask_m,
    mask_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    DOT_TILE=None,
    DOT_ROW: tl.constexpr = 0,
    DOT_COL: tl.constexpr = 0,
):
    if DOT_TILE is not None:
        return tl.load(DOT_TILE + offs_m[:, None] * DOT_ROW + offs_n[None, :] * DOT_COL,
                       mask_m[:, None] & mask_n[None, :], other=0.)
    # Preserve the original reduction order, including low-dimensional inputs.
    # This helper also constructs resident costs: scalar reassociation may change
    # those costs and can change per-problem stopping depths near tolerance.
    dot = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    for k0 in range(0, D, BLOCK_K):
        k0 = tl.multiple_of(k0, BLOCK_K)
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < D
        x_block = tl.load(
            x_ptr + offs_m[:, None] * stride_x0 + offs_k[None, :] * stride_x1,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        y_block = tl.load(
            y_ptr + offs_n[None, :] * stride_y0 + offs_k[:, None] * stride_y1,
            mask=mask_n[None, :] & mask_k[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        dot += tl.dot(x_block, y_block, allow_tf32=ALLOW_TF32)
    return dot


@triton.jit
def _online_softmax_rescale(scores, running_max, use_exp2: tl.constexpr):
    block_max = tl.max(scores, axis=1)
    new_max = tl.maximum(running_max, block_max)
    shift = tl.where(new_max == -float("inf"), 0.0, new_max)
    if use_exp2:
        rescale = tl.exp2(running_max - shift)
        weights = tl.exp2(scores - shift[:, None])
    else:
        rescale = tl.exp(running_max - shift)
        weights = tl.exp(scores - shift[:, None])
    return new_max, rescale, weights


@triton.jit
def _final_lse(running_max, running_sum, use_exp2: tl.constexpr):
    running_sum = tl.maximum(running_sum, 1e-40)
    if use_exp2:
        ln2: tl.constexpr = 0.6931471805599453
        return (running_max + tl.log2(running_sum)) * ln2
    return running_max + tl.log(running_sum)


@dataclass(frozen=True)
class PreparedGeometry:
    """One-time float32/centered point-cloud storage for repeated half-steps."""

    x: torch.Tensor
    y: torch.Tensor
    x_squared: torch.Tensor
    y_squared: torch.Tensor
    grid_shapes: tuple[tuple[int, int], tuple[int, int]] | None = None
    autotune: bool = True
    dot_products: torch.Tensor | None = None

    @property
    def batch(self) -> int:
        return int(self.x.shape[0])

    @property
    def n(self) -> int:
        return int(self.x.shape[1])

    @property
    def m(self) -> int:
        return int(self.y.shape[1])

    @property
    def dimension(self) -> int:
        return int(self.x.shape[2])

    def swapped(self) -> PreparedGeometry:
        """Return the transposed geometry while reusing cached norm storage."""

        shapes = None if self.grid_shapes is None else self.grid_shapes[::-1]
        return replace(self, x=self.y, y=self.x, x_squared=self.y_squared,
                       y_squared=self.x_squared, grid_shapes=shapes,
                       dot_products=None if self.dot_products is None
                       else self.dot_products.transpose(1, 2))


def dot_cache_arguments(prepared: PreparedGeometry) -> dict:
    """Pass one shared cache to updates, verification, and result operations."""
    dot = prepared.dot_products
    return dict(DOT_CACHE=dot, DOT_BATCH=0 if dot is None else dot.stride(0),
                DOT_ROW=0 if dot is None else dot.stride(1),
                DOT_COL=0 if dot is None else dot.stride(2))


@triton.jit
def _prepare_dot_kernel(X, Y, DOT, N: tl.constexpr, M: tl.constexpr, D: tl.constexpr,
                        XB: tl.constexpr, YB: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    b = tl.program_id(0)
    i = tl.program_id(1) * BM + tl.arange(0, BM)
    j = tl.program_id(2) * BN + tl.arange(0, BN)
    dot = _tiled_dot(X + b * XB, Y + b * YB, i, j, D, 1, D, 1,
                     D, i < N, j < M, BM, BN, BK, False)
    tl.store(DOT + b * N * M + i[:, None] * M + j[None, :], dot,
             (i[:, None] < N) & (j[None, :] < M))


def cache_geometry_dot_products(prepared: PreparedGeometry, *, budget_bytes: int) -> PreparedGeometry:
    """Admit a dot cache under an explicit, deterministic byte budget.

    Keep norms separate so updates retain their original arithmetic. The
    transposed solve uses a view, and shared X/Y store only one matrix. Explicit
    streaming and differentiable solves do not call this inference selector.
    """
    p = prepared
    if p.dot_products is not None or max(p.n, p.m) <= 64:
        return p
    shared = p.x.stride(0) == 0 and p.y.stride(0) == 0
    width = 1 if shared else p.batch
    required = width * p.n * p.m * 4
    # Capacity admission is not a performance prediction. The caller sets this
    # budget from its paired benchmark; unrelated live allocations never route.
    if required > budget_bytes:
        return p
    x, y = (p.x[:1], p.y[:1]) if shared else (p.x, p.y)
    if not torch.backends.cuda.matmul.allow_tf32:
        # Use the vendor SGEMM when the caller's precision policy is strict.
        dot = torch.bmm(x, y.transpose(1, 2))
    else:
        # Do not mutate the process-global matmul policy to obtain IEEE FP32.
        dot = torch.empty((width, p.n, p.m), device=x.device, dtype=torch.float32)
        _prepare_dot_kernel[(width, triton.cdiv(p.n, 32), triton.cdiv(p.m, 64))](
            x, y, dot, p.n, p.m, p.dimension, x.stride(0), y.stride(0),
            32, 64, 32, num_warps=4)
    return replace(p, dot_products=dot.expand(p.batch, -1, -1) if shared else dot)


@triton.jit
def _store_geometry_update(next_value, out_base, rows, mask_rows, stride_out0,
                           candidate, launch_candidate, n, epsilon,
                           screen_f_ptr, screen_a_ptr, screen_error_ptr,
                           SCREEN: tl.constexpr):
    tl.store(out_base + rows * stride_out0, next_value, mask_rows)
    if SCREEN:
        old_f = tl.load(screen_f_ptr + candidate * n + rows, mask_rows, other=0.)
        mass = tl.load(screen_a_ptr + candidate * n + rows, mask_rows, other=0.)
        delta = tl.where(mass > 0, (old_f - next_value) / epsilon, 0.0)
        error = mass * tl.abs(libdevice.expm1(delta))
        tl.store(screen_error_ptr + launch_candidate * n + rows, error, mask_rows)


@triton.jit
def _geometry_lse_update_kernel(
    x_ptr,
    y_ptr,
    x_squared_ptr,
    y_squared_ptr,
    other_ptr,
    log_marginal_ptr,
    epsilon_ptr,
    out_ptr,
    active_ids_ptr,
    n,
    m,
    stride_xb,
    stride_x0,
    stride_x1,
    stride_yb,
    stride_y0,
    stride_y1,
    stride_x_squared_b,
    stride_x_squared_0,
    stride_y_squared_b,
    stride_y_squared_0,
    stride_ob,
    stride_o0,
    stride_lmb,
    stride_lm0,
    stride_outb,
    stride_out0,
    stride_eps,
    CACHE_KEY_N,
    CACHE_KEY_M,
    CACHE_KEY_WIDTH,
    DEVICE_INDEX: tl.constexpr,
    DTYPE_ID: tl.constexpr,
    INDEXED: tl.constexpr,
    SHARED_X: tl.constexpr,
    SHARED_Y: tl.constexpr,
    D: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    USE_EXP2: tl.constexpr,
    screen_f_ptr,
    screen_a_ptr,
    screen_error_ptr,
    SCREEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    partial_ptr,
    SPLIT_PARTS: tl.constexpr,
    DOT_CACHE=None,
    DOT_BATCH: tl.constexpr = 0,
    DOT_ROW: tl.constexpr = 0,
    DOT_COL: tl.constexpr = 0,
):
    launch_candidate = tl.program_id(0)
    candidate = launch_candidate
    if INDEXED:
        candidate = tl.load(active_ids_ptr + launch_candidate)

    pid_n = tl.program_id(1)
    rows = pid_n * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_rows = rows < n

    x_base = x_ptr if SHARED_X else x_ptr + candidate * stride_xb
    y_base = y_ptr if SHARED_Y else y_ptr + candidate * stride_yb
    x_squared_base = x_squared_ptr + candidate * stride_x_squared_b
    y_squared_base = y_squared_ptr + candidate * stride_y_squared_b
    other_base = other_ptr + candidate * stride_ob
    log_marginal_base = log_marginal_ptr + candidate * stride_lmb
    out_base = out_ptr + candidate * stride_outb

    x_squared = tl.load(
        x_squared_base + rows * stride_x_squared_0,
        mask=mask_rows,
        other=0.0,
    ).to(tl.float32)

    epsilon = tl.load(epsilon_ptr + candidate * stride_eps).to(tl.float32)
    inverse_epsilon = 1.0 / epsilon
    running_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    running_sum = tl.zeros([BLOCK_M], tl.float32)

    if SPLIT_PARTS > 1:
        tiles_per_part = tl.cdiv(tl.cdiv(m, BLOCK_N), SPLIT_PARTS)
        part = tl.program_id(2)
        begin = part * tiles_per_part * BLOCK_N
        end = tl.minimum(m, begin + tiles_per_part * BLOCK_N)
    else:
        begin, end = 0, m
    for start_m in range(begin, end, BLOCK_N):
        start_m = tl.multiple_of(start_m, BLOCK_N)
        cols = start_m + tl.arange(0, BLOCK_N)
        mask_cols = cols < m
        y_squared = tl.load(
            y_squared_base + cols * stride_y_squared_0,
            mask=mask_cols,
            other=0.0,
        ).to(tl.float32)
        dot = _tiled_dot(
            x_base,
            y_base,
            rows,
            cols,
            stride_x0,
            stride_x1,
            stride_y0,
            stride_y1,
            D,
            mask_rows,
            mask_cols,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            ALLOW_TF32,
            None if DOT_CACHE is None else DOT_CACHE + candidate * DOT_BATCH,
            DOT_ROW, DOT_COL,
        )
        scores = (
            tl.load(
                other_base + cols * stride_o0,
                mask=mask_cols,
                other=0.0,
            ).to(tl.float32)[None, :]
            - y_squared[None, :]
            + 2.0 * dot
        ) * inverse_epsilon
        scores = tl.where(mask_cols[None, :], scores, -float("inf"))
        new_max, rescale, weights = _online_softmax_rescale(
            scores, running_max, USE_EXP2
        )
        running_sum = running_sum * rescale + tl.sum(weights, axis=1)
        running_max = new_max

    lse = _final_lse(running_max, running_sum, USE_EXP2)
    if SPLIT_PARTS > 1:
        # Compact scratch belongs to launch lanes, not original problem IDs.
        # Every valid element is overwritten before the same-stream merge.
        tl.store(partial_ptr + (launch_candidate * SPLIT_PARTS + part) * n + rows,
                 lse, mask_rows)
    else:
        log_marginal = tl.load(log_marginal_base + rows * stride_lm0,
                               mask_rows, other=0.).to(tl.float32)
        next_value = epsilon * (log_marginal + x_squared * inverse_epsilon - lse)
        _store_geometry_update(next_value, out_base, rows, mask_rows, stride_out0,
                               candidate, launch_candidate, n, epsilon,
                               screen_f_ptr, screen_a_ptr, screen_error_ptr, SCREEN)


@triton.jit
def _geometry_lse_merge_kernel(partial_ptr, xx_ptr, log_mass_ptr, eps_ptr,
                               out_ptr, ids_ptr, n,
                               XXB, XX0, LB, L0, EB, OB, O0,
                               screen_f_ptr, screen_a_ptr, screen_error_ptr,
                               PARTS: tl.constexpr, BLOCK_PARTS: tl.constexpr,
                               INDEXED: tl.constexpr, SCREEN: tl.constexpr,
                               BLOCK_M: tl.constexpr):
    lane = tl.program_id(0)
    candidate = tl.load(ids_ptr + lane) if INDEXED else lane
    rows = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    parts = tl.arange(0, BLOCK_PARTS)
    values = tl.load(partial_ptr + (lane * PARTS + parts[:, None]) * n + rows[None, :],
                     (parts[:, None] < PARTS) & (rows[None, :] < n), other=-float("inf"))
    maximum = tl.max(values, axis=0)
    shift = tl.where(maximum == -float("inf"), 0., maximum)
    lse = maximum + tl.log(tl.sum(tl.exp(values - shift[None, :]), axis=0))
    xx = tl.load(xx_ptr + candidate * XXB + rows * XX0, rows < n, other=0.)
    log_mass = tl.load(log_mass_ptr + candidate * LB + rows * L0, rows < n, other=0.)
    epsilon = tl.load(eps_ptr + candidate * EB)
    next_value = epsilon * (log_mass + xx / epsilon - lse)
    _store_geometry_update(next_value, out_ptr + candidate * OB, rows, rows < n, O0,
                           candidate, lane, n, epsilon,
                           screen_f_ptr, screen_a_ptr, screen_error_ptr, SCREEN)


_geometry_lse_update_kernel_autotune = triton.autotune(
    configs=_geometry_autotune_configs(),
    key=[
        "CACHE_KEY_N",
        "CACHE_KEY_M",
        "CACHE_KEY_WIDTH",
        "DEVICE_INDEX",
        "D",
        "DTYPE_ID",
        "INDEXED",
        "SHARED_X",
        "SHARED_Y",
        "ALLOW_TF32",
        "USE_EXP2",
        "SCREEN",
    ],
)(_geometry_lse_update_kernel)


@triton.jit
def _materialize_small_cost(X, Y, XX, YY, C,
                            N: tl.constexpr, M: tl.constexpr, D: tl.constexpr,
                            XS: tl.constexpr, YS: tl.constexpr,
                            XNS: tl.constexpr, YNS: tl.constexpr):
    """Form a small cost once with the same IEEE dot as streaming updates."""
    batch = tl.program_id(0)
    i = tl.program_id(1) * 32 + tl.arange(0, 32)
    j = tl.program_id(2) * 32 + tl.arange(0, 32)
    dot = _tiled_dot(X + batch * XS, Y + batch * YS, i, j,
                     D, 1, D, 1, D, i < N, j < M, 32, 32, 16, False)
    xx = tl.load(XX + batch * XNS + i, i < N, other=0.)
    yy = tl.load(YY + batch * YNS + j, j < M, other=0.)
    tl.store(C + batch * N * M + i[:, None] * M + j[None, :],
             xx[:, None] + yy[None, :] - 2. * dot,
             (i[:, None] < N) & (j[None, :] < M))


def materialize_small_cost(prepared):
    """Retain one C for shared supports; otherwise one C per small problem."""
    batch, n, dimension = prepared.x.shape
    m = prepared.m
    shared = prepared.x.stride(0) == 0 and prepared.y.stride(0) == 0
    stored = 1 if shared else batch
    cost = torch.empty((stored, n, m), device=prepared.x.device, dtype=torch.float32)
    _materialize_small_cost[(stored, triton.cdiv(n, 32), triton.cdiv(m, 32))](
        prepared.x, prepared.y, prepared.x_squared, prepared.y_squared, cost,
        n, m, dimension, prepared.x.stride(0), prepared.y.stride(0),
        prepared.x_squared.stride(0), prepared.y_squared.stride(0), num_warps=4,
    )
    return cost.expand(batch, -1, -1) if shared else cost


@triton.jit
def _geometry_marginal_kernel(
    x_ptr,
    y_ptr,
    x_squared_ptr,
    y_squared_ptr,
    f_ptr,
    g_ptr,
    epsilon_ptr,
    out_ptr,
    active_ids_ptr,
    n,
    m,
    stride_xb,
    stride_x0,
    stride_x1,
    stride_yb,
    stride_y0,
    stride_y1,
    stride_x_squared_b,
    stride_x_squared_0,
    stride_y_squared_b,
    stride_y_squared_0,
    stride_fb,
    stride_f0,
    stride_gb,
    stride_g0,
    stride_eps,
    stride_outb,
    stride_out0,
    INDEXED: tl.constexpr,
    D: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DOT_CACHE=None,
    DOT_BATCH: tl.constexpr = 0,
    DOT_ROW: tl.constexpr = 0,
    DOT_COL: tl.constexpr = 0,
):
    launch_candidate = tl.program_id(0)
    candidate = launch_candidate
    if INDEXED:
        candidate = tl.load(active_ids_ptr + launch_candidate)

    pid_n = tl.program_id(1)
    rows = pid_n * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_rows = rows < n

    x_base = x_ptr + candidate * stride_xb
    y_base = y_ptr + candidate * stride_yb
    x_squared_base = x_squared_ptr + candidate * stride_x_squared_b
    y_squared_base = y_squared_ptr + candidate * stride_y_squared_b
    f_base = f_ptr + candidate * stride_fb
    g_base = g_ptr + candidate * stride_gb
    out_base = out_ptr + candidate * stride_outb

    x_squared = tl.load(
        x_squared_base + rows * stride_x_squared_0,
        mask=mask_rows,
        other=0.0,
    ).to(tl.float32)
    f_values = tl.load(
        f_base + rows * stride_f0,
        mask=mask_rows,
        other=0.0,
    ).to(tl.float32)
    epsilon = tl.load(epsilon_ptr + candidate * stride_eps).to(tl.float32)
    inverse_epsilon = 1.0 / epsilon
    running_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    running_sum = tl.zeros([BLOCK_M], tl.float32)

    for start_m in range(0, m, BLOCK_N):
        start_m = tl.multiple_of(start_m, BLOCK_N)
        cols = start_m + tl.arange(0, BLOCK_N)
        mask_cols = cols < m
        y_squared = tl.load(
            y_squared_base + cols * stride_y_squared_0,
            mask=mask_cols,
            other=0.0,
        ).to(tl.float32)
        dot = _tiled_dot(
            x_base,
            y_base,
            rows,
            cols,
            stride_x0,
            stride_x1,
            stride_y0,
            stride_y1,
            D,
            mask_rows,
            mask_cols,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            ALLOW_TF32,
            None if DOT_CACHE is None else DOT_CACHE + candidate * DOT_BATCH,
            DOT_ROW, DOT_COL,
        )
        g_values = tl.load(
            g_base + cols * stride_g0,
            mask=mask_cols,
            other=0.0,
        ).to(tl.float32)
        squared_distance = x_squared[:, None] + y_squared[None, :] - 2.0 * dot
        scores = (
            f_values[:, None] + g_values[None, :] - squared_distance
        ) * inverse_epsilon
        scores = tl.where(mask_cols[None, :], scores, -float("inf"))
        new_max, rescale, weights = _online_softmax_rescale(
            scores, running_max, False
        )
        running_sum = running_sum * rescale + tl.sum(weights, axis=1)
        running_max = new_max

    tl.store(
        out_base + rows * stride_out0,
        tl.exp(running_max) * running_sum,
        mask=mask_rows,
    )


def geometry_marginal_prepared(
    prepared: PreparedGeometry,
    f: torch.Tensor,
    g: torch.Tensor,
    epsilon: torch.Tensor,
    out: torch.Tensor,
    active_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Write one scalar plan marginal using cached prepared geometry.

    ``f`` is indexed over the prepared row support and ``g`` over its column
    support.  The launch axis is the candidate batch (or ``active_ids``), and
    only those original slots are written to ``out``.
    """

    batch, n, dimension = _validate_geometry_inputs(
        prepared.x, prepared.y, g, f, epsilon, out, active_ids
    )
    launch_width = batch if active_ids is None else int(active_ids.numel())
    if launch_width == 0:
        return out

    f_work = f.float().contiguous()
    g_work = g.float().contiguous()
    epsilon_work = epsilon.float().contiguous()
    _geometry_marginal_kernel[(launch_width, triton.cdiv(n, _MARGINAL_BLOCK_M))](
        prepared.x,
        prepared.y,
        prepared.x_squared,
        prepared.y_squared,
        f_work,
        g_work,
        epsilon_work,
        out,
        active_ids,
        n,
        prepared.m,
        prepared.x.stride(0),
        prepared.x.stride(1),
        prepared.x.stride(2),
        prepared.y.stride(0),
        prepared.y.stride(1),
        prepared.y.stride(2),
        prepared.x_squared.stride(0),
        prepared.x_squared.stride(1),
        prepared.y_squared.stride(0),
        prepared.y_squared.stride(1),
        f_work.stride(0),
        f_work.stride(1),
        g_work.stride(0),
        g_work.stride(1),
        epsilon_work.stride(0),
        out.stride(0),
        out.stride(1),
        INDEXED=active_ids is not None,
        D=dimension,
        ALLOW_TF32=False,
        BLOCK_M=_MARGINAL_BLOCK_M,
        BLOCK_N=_MARGINAL_BLOCK_N,
        BLOCK_K=_MARGINAL_BLOCK_K,
        num_warps=_MARGINAL_NUM_WARPS,
        num_stages=_MARGINAL_NUM_STAGES,
        **dot_cache_arguments(prepared),
    )
    return out


def _validate_geometry_inputs(
    x: torch.Tensor,
    y: torch.Tensor,
    other: torch.Tensor,
    log_marginal: torch.Tensor,
    epsilon: torch.Tensor,
    out: torch.Tensor,
    active_ids: torch.Tensor | None,
) -> tuple[int, int, int]:
    if x.ndim != 3 or y.ndim != 3:
        raise ValueError("x and y must have shape [B,N,D] and [B,M,D]")
    batch, n, dimension = map(int, x.shape)
    y_batch, m, y_dimension = map(int, y.shape)
    if batch < 1 or n < 1 or m < 1 or dimension < 1:
        raise ValueError("batch, support sizes, and dimension must be positive")
    if (y_batch, y_dimension) != (batch, dimension):
        raise ValueError("x and y batch or dimension sizes disagree")
    if other.shape != (batch, m):
        raise ValueError("other must have shape [B,M]")
    if log_marginal.shape != (batch, n):
        raise ValueError("log_marginal must have shape [B,N]")
    if epsilon.ndim != 1 or epsilon.shape != (batch,):
        raise ValueError("epsilon must have shape [B]")
    if out.shape != (batch, n):
        raise ValueError("out must have shape [B,N]")
    tensors = (x, y, other, log_marginal, epsilon, out)
    if any(not tensor.is_cuda for tensor in tensors):
        raise ValueError("geometry_lse_update requires CUDA tensors")
    if any(tensor.device != x.device for tensor in tensors[1:]):
        raise ValueError("geometry tensors must share one CUDA device")
    if not out.is_contiguous() or out.dtype != torch.float32:
        raise ValueError("out must be contiguous torch.float32 storage")
    if not epsilon.is_floating_point():
        raise TypeError("epsilon must be floating point")
    if active_ids is not None:
        if (
            active_ids.device != x.device
            or active_ids.dtype != torch.int64
            or active_ids.ndim != 1
            or not active_ids.is_contiguous()
        ):
            raise ValueError("active_ids must be a contiguous CUDA int64 vector")
        # Values and uniqueness are validated once by the solver/controller.
        # Rechecking them here would synchronize every half-step.
    if any(torch._C._overlaps(out, tensor) for tensor in tensors[:-1]):
        raise ValueError("out must not overlap a geometry input")
    return batch, n, dimension


def prepare_geometry(
    x: torch.Tensor, y: torch.Tensor, *, shared_source: bool = False,
    grid_shapes=None, autotune=None,
) -> PreparedGeometry:
    """Prepare centered float32 point clouds once for repeated updates.

    ``shared_source=True`` accepts a source broadcast across the batch
    (``source[None].expand(B, -1, -1)``).  Coordinates and cached norms then
    retain zero batch strides, so all active lanes read the same storage.
    Both supports use the source mean as their common translation; the
    default path keeps its per-problem midpoint centering.
    """

    if x.ndim != 3 or y.ndim != 3:
        raise ValueError("x and y must have shape [B,N,D] and [B,M,D]")
    batch, n, dimension = map(int, x.shape)
    y_batch, m, y_dimension = map(int, y.shape)
    if batch < 1 or n < 1 or m < 1 or dimension < 1:
        raise ValueError("batch, support sizes, and dimension must be positive")
    if (y_batch, y_dimension) != (batch, dimension):
        raise ValueError("x and y batch or dimension sizes disagree")
    if not x.is_cuda or not y.is_cuda or x.device != y.device:
        raise ValueError("x and y must be CUDA tensors on one device")

    if shared_source and batch > 1 and x.stride(0) != 0:
        raise ValueError("shared_source requires a source broadcast across the batch")
    x_work = (x[:1] if shared_source else x).float().contiguous()
    shared_target = shared_source and batch > 1 and y.stride(0) == 0
    y_work = (y[:1] if shared_target else y).float().contiguous()
    if not bool(torch.isfinite(x_work).all()) or not bool(torch.isfinite(y_work).all()):
        raise ValueError("x and y must remain finite after float32 preparation")
    if grid_shapes is not None:
        if dimension != 2 or len(grid_shapes) != 2:
            raise ValueError("grid_shapes requires two 2D Cartesian supports")
        grid_shapes = tuple(tuple(shape) for shape in grid_shapes)
        for points, shape in zip((x_work, y_work), grid_shapes):
            if (len(shape) != 2 or any(type(size) is not int or size < 1 for size in shape)
                    or shape[0] * shape[1] != points.shape[1]):
                raise ValueError("grid_shapes must contain positive axis sizes matching each support")
            grid = points.reshape(points.shape[0], *shape, 2)
            if (not torch.equal(grid[..., 0], grid[:, :, :1, 0].expand_as(grid[..., 0]))
                    or not torch.equal(grid[..., 1], grid[:, :1, :, 1].expand_as(grid[..., 1]))):
                raise ValueError("grid coordinates must form a Cartesian product, axis1 varying fastest")
    # Squared Euclidean distance is translation invariant.  Center once at
    # preparation time so repeated half-steps do not redo O(B(N+M)D) work.
    center = x_work.mean(dim=1)
    if not shared_source:
        center = (center + y_work.mean(dim=1)) * 0.5
    x_prepared = (x_work - center[:, None, :]).contiguous()
    y_prepared = (y_work - center[:, None, :]).contiguous()
    x_squared = (x_prepared * x_prepared).sum(dim=2).contiguous()
    y_squared = (y_prepared * y_prepared).sum(dim=2).contiguous()
    if shared_source:
        x_prepared = x_prepared.expand(batch, -1, -1)
        x_squared = x_squared.expand(batch, -1)
    if shared_target:
        y_prepared = y_prepared.expand(batch, -1, -1)
        y_squared = y_squared.expand(batch, -1)
    return PreparedGeometry(
        x=x_prepared,
        y=y_prepared,
        x_squared=x_squared,
        y_squared=y_squared,
        grid_shapes=grid_shapes, autotune=resolve_autotune(autotune),
    )


@triton.autotune(
    configs=[triton.Config({"BM": bm, "BN": bn}, num_warps=4)
             for bm, bn in ((16, 32), (16, 64), (32, 32))],
    key=["DEVICE", "B", "N", "M", "D", "R", "SCREEN"],
)
@triton.jit
def _geometry_shared_rhs_kernel(X, Y, XX, YY, OTHER, LOGA, E, OUT, IDS,
                                 SCREEN_F, SCREEN_A, SCREEN_ERROR,
                                 B: tl.constexpr, N: tl.constexpr, M: tl.constexpr,
                                 D: tl.constexpr, R: tl.constexpr,
                                 INDEXED: tl.constexpr, SCREEN: tl.constexpr, DEVICE: tl.constexpr,
                                 BM: tl.constexpr, BN: tl.constexpr):
    """Reuse one real shared distance tile across independent RHS lanes."""
    lane = tl.program_id(0) * R + tl.arange(0, R)
    batch = tl.load(IDS + lane, lane < B, 0) if INDEXED else lane
    i = tl.program_id(1) * BM + tl.arange(0, BM)
    eps = tl.load(E + batch, lane < B, 1.)
    xx = tl.load(XX + i, i < N, 0.)
    maximum = tl.full((R, BM), -float("inf"), tl.float32)
    total = tl.full((R, BM), 0., tl.float32)
    for start in range(0, M, BN):
        j = start + tl.arange(0, BN)
        dot = _tiled_dot(X, Y, i, j, D, 1, D, 1, D, i < N, j < M, BM, BN, 32, False)
        yy = tl.load(YY + j, j < M, 0.)
        other = tl.load(OTHER + batch[:, None] * M + j[None, :],
                        (lane[:, None] < B) & (j[None, :] < M), 0.)
        score = (other[:, None, :] - yy[None, None, :] + 2. * dot[None, :, :]) / eps[:, None, None]
        score = tl.where(j[None, None, :] < M, score, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(score, 2))
        shift = tl.where(new_max == -float("inf"), 0., new_max)
        total = total * tl.exp(maximum - shift) + tl.sum(tl.exp(score - shift[:, :, None]), 2)
        maximum = new_max
    mask = (lane[:, None] < B) & (i[None, :] < N)
    mass = tl.load(LOGA + batch[:, None] * N + i[None, :], mask, 0.)
    value = eps[:, None] * (mass + xx[None, :] / eps[:, None] - maximum - tl.log(tl.maximum(total, 1e-40)))
    tl.store(OUT + batch[:, None] * N + i[None, :], value, mask)
    if SCREEN:
        f = tl.load(SCREEN_F + batch[:, None] * N + i[None, :], mask, 0.)
        a = tl.load(SCREEN_A + batch[:, None] * N + i[None, :], mask, 0.)
        difference = tl.where(a > 0, (f - value) / eps[:, None], 0.)
        error = a * tl.abs(libdevice.expm1(difference))
        tl.store(SCREEN_ERROR + lane[:, None] * N + i[None, :], error, mask)


def geometry_lse_update_prepared(
    prepared: PreparedGeometry,
    other: torch.Tensor,
    log_marginal: torch.Tensor,
    epsilon: torch.Tensor,
    out: torch.Tensor,
    active_ids: torch.Tensor | None = None,
    *,
    _use_autotune: bool = True,
    _screen: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    _split_parts: int = 1,
    _split_workspace: torch.Tensor | None = None,
    _shared_rhs: int = 1,
) -> torch.Tensor:
    """Write one half-step using point clouds prepared outside the hot path.

    ``prepared`` owns centered float32 ``x[B,N,D]`` and ``y[B,M,D]``;
    a shared support has a zero batch stride. Only the changing
    ``other[B,M]``, ``log_marginal[B,N]``,
    and ``epsilon[B]`` are read for this invocation.  This is an in-place,
    non-autograd CUDA update.  Epsilon positivity, finiteness, and active-id
    range / uniqueness are solver-boundary preconditions rather than
    per-iteration checks.  The internal ``_use_autotune=False`` option selects
    the existing fixed-control specialization for bounded comparison runs.
    """

    if prepared.x_squared.shape != prepared.x.shape[:2] or prepared.y_squared.shape != prepared.y.shape[:2]:
        raise ValueError("cached squared norms must match prepared supports")
    batch, n, dimension = _validate_geometry_inputs(
        prepared.x, prepared.y, other, log_marginal, epsilon, out, active_ids
    )
    launch_width = batch if active_ids is None else int(active_ids.numel())
    if launch_width == 0:
        return out
    other_work = other.float().contiguous()
    log_marginal_work = log_marginal.float().contiguous()
    epsilon_work = epsilon.float().contiguous()
    rhs = _shared_rhs
    if (rhs > 1 and prepared.x.stride(0) == 0 and prepared.y.stride(0) == 0
            and out.is_contiguous()):
        shared_kernel, shared_kwargs = configured_kernel(
            _geometry_shared_rhs_kernel, prepared.autotune and _use_autotune,
            BM=16, BN=32, num_warps=4)
        shared_kernel[lambda meta: (triton.cdiv(launch_width, rhs), triton.cdiv(n, meta["BM"]))](
            prepared.x, prepared.y, prepared.x_squared, prepared.y_squared,
            other_work, log_marginal_work, epsilon_work, out, active_ids,
            None if _screen is None else _screen[0],
            None if _screen is None else _screen[1],
            None if _screen is None else _screen[2],
            launch_width, n, prepared.m, dimension, rhs,
            INDEXED=active_ids is not None, SCREEN=_screen is not None, DEVICE=prepared.x.device.index,
            **shared_kwargs,
        )
        return out
    if _split_parts < 1:
        raise ValueError("split parts must be positive")
    partial = None
    if _split_parts > 1:
        required = launch_width * _split_parts * n
        partial = _split_workspace
        if partial is None:
            partial = torch.empty(required, dtype=torch.float32, device=out.device)
        elif (partial.numel() < required or not partial.is_contiguous()
              or partial.dtype != torch.float32 or partial.device != out.device):
            raise ValueError("split workspace needs contiguous float32 capacity for active lanes")

    cache_key_n = _size_cache_key(n)
    cache_key_m = _size_cache_key(prepared.m)
    cache_key_width = _width_cache_key(launch_width)
    if _split_parts > 1:
        grid = (launch_width, triton.cdiv(n, 32), _split_parts)
        kernel = _geometry_lse_update_kernel
        launch_kwargs = {"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 16,
                         "num_warps": 4, "num_stages": 2}
    elif _use_autotune and prepared.autotune:
        def grid(meta: dict[str, int]) -> tuple[int, int]:
            return (launch_width, triton.cdiv(n, meta["BLOCK_M"]))

        kernel = _geometry_lse_update_kernel_autotune
        launch_kwargs: dict[str, int] = {}
    elif not prepared.autotune:
        launch_kwargs = preset_for_device(prepared.x.device).lse_kwargs(
            n, prepared.m, dimension, launch_width, cached_dot=prepared.dot_products is not None)
        grid = (launch_width, triton.cdiv(n, launch_kwargs["BLOCK_M"]))
        kernel = _geometry_lse_update_kernel
    else:
        grid = (launch_width, triton.cdiv(n, _BLOCK_M))
        kernel = _geometry_lse_update_kernel
        launch_kwargs = {
            "BLOCK_M": _BLOCK_M,
            "BLOCK_N": _BLOCK_N,
            "BLOCK_K": _BLOCK_K,
            "num_warps": _NUM_WARPS,
            "num_stages": _NUM_STAGES,
        }
    kernel[grid](
        prepared.x,
        prepared.y,
        prepared.x_squared,
        prepared.y_squared,
        other_work,
        log_marginal_work,
        epsilon_work,
        out,
        active_ids,
        n,
        prepared.m,
        prepared.x.stride(0),
        prepared.x.stride(1),
        prepared.x.stride(2),
        prepared.y.stride(0),
        prepared.y.stride(1),
        prepared.y.stride(2),
        prepared.x_squared.stride(0),
        prepared.x_squared.stride(1),
        prepared.y_squared.stride(0),
        prepared.y_squared.stride(1),
        other_work.stride(0),
        other_work.stride(1),
        log_marginal_work.stride(0),
        log_marginal_work.stride(1),
        out.stride(0),
        out.stride(1),
        epsilon_work.stride(0),
        cache_key_n,
        cache_key_m,
        cache_key_width,
        DEVICE_INDEX=prepared.x.device.index,
        DTYPE_ID=2,
        INDEXED=active_ids is not None,
        SHARED_X=prepared.x.stride(0) == 0,
        SHARED_Y=prepared.y.stride(0) == 0,
        D=dimension,
        ALLOW_TF32=False,
        USE_EXP2=False,
        screen_f_ptr=None if _screen is None else _screen[0].contiguous(),
        screen_a_ptr=None if _screen is None else _screen[1].contiguous(),
        screen_error_ptr=None if _screen is None else _screen[2],
        SCREEN=_screen is not None and _split_parts == 1,
        partial_ptr=partial,
        SPLIT_PARTS=_split_parts,
        **dot_cache_arguments(prepared),
        **launch_kwargs,
    )
    if _split_parts > 1:
        _geometry_lse_merge_kernel[(launch_width, triton.cdiv(n, 32))](
            partial, prepared.x_squared, log_marginal_work, epsilon_work, out, active_ids, n,
            prepared.x_squared.stride(0), prepared.x_squared.stride(1),
            log_marginal_work.stride(0), log_marginal_work.stride(1), epsilon_work.stride(0),
            out.stride(0), out.stride(1),
            None if _screen is None else _screen[0].contiguous(),
            None if _screen is None else _screen[1].contiguous(),
            None if _screen is None else _screen[2],
            PARTS=_split_parts, BLOCK_PARTS=triton.next_power_of_2(_split_parts),
            INDEXED=active_ids is not None, SCREEN=_screen is not None,
            BLOCK_M=32, num_warps=4,
        )
    return out


def geometry_lse_update(
    x: torch.Tensor,
    y: torch.Tensor,
    other: torch.Tensor,
    log_marginal: torch.Tensor,
    epsilon: torch.Tensor,
    out: torch.Tensor,
    active_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convenience one-shot form: prepare point clouds, then run one half-step."""

    return geometry_lse_update_prepared(
        prepare_geometry(x, y),
        other,
        log_marginal,
        epsilon,
        out,
        active_ids=active_ids,
    )


@triton.jit
def _resident_geometry_lse(x0, x1, x2, x3, xx, y0, y1, y2, y3, yy, other, log_mass,
                            epsilon, M: tl.constexpr, ROWS: tl.constexpr,
                            TILE: tl.constexpr, D: tl.constexpr):
    """Stream distance tiles from resident coordinate/state vectors."""
    maximum = tl.full([ROWS], -float("inf"), tl.float32)
    total = tl.zeros([ROWS], tl.float32)
    for start in range(0, M, TILE):
        columns = start + tl.arange(0, TILE)
        take = tl.minimum(columns, M - 1)
        y0_tile = tl.gather(y0, take, axis=0)
        y1_tile = tl.gather(y1, take, axis=0)
        y2_tile = tl.gather(y2, take, axis=0)
        yn_tile = tl.gather(yy, take, axis=0)
        other_tile = tl.gather(other, take, axis=0)
        dot = x0[:, None] * y0_tile[None, :]
        if D >= 2:
            dot = dot + x1[:, None] * y1_tile[None, :]
        if D >= 3:
            dot = dot + x2[:, None] * y2_tile[None, :]
        if D == 4:
            y3_tile = tl.gather(y3, take, axis=0)
            dot = dot + x3[:, None] * y3_tile[None, :]
        scores = (other_tile[None, :] - yn_tile[None, :] + 2. * dot) / epsilon
        scores = tl.where(columns[None, :] < M, scores, -float("inf"))
        new_max, rescale, weights = _online_softmax_rescale(scores, maximum, False)
        total = total * rescale + tl.sum(weights, axis=1)
        maximum = new_max
    # Match the FP32 store boundary of each ordinary half-step even though
    # this fused interval keeps the result on chip between iterations.
    return (epsilon * (log_mass + xx / epsilon - _final_lse(maximum, total, False))).to(tl.float32)


@triton.jit
def _geometry_resident_steps_kernel(X, Y, XX, YY, F, G, LA, LB, E, IDS,
                                    steps, N: tl.constexpr, M: tl.constexpr,
                                    XSB, XS0, XS1, YSB, YS0, YS1,
                                    XXB, XX0, YYB, YY0, FB, F0, GB, G0,
                                    LAB, LA0, LBB, LB0, EB,
                                    RN: tl.constexpr, RM: tl.constexpr,
                                    TILE: tl.constexpr, INDEXED: tl.constexpr,
                                    FIRST_F_READY: tl.constexpr, D: tl.constexpr):
    """One CTA per problem; only final potentials are written to global memory."""
    lane = tl.program_id(0)
    job = tl.load(IDS + lane) if INDEXED else lane
    i = tl.arange(0, RN)
    j = tl.arange(0, RM)
    x0 = tl.load(X + job * XSB + i * XS0, i < N, other=0.)
    x1 = tl.load(X + job * XSB + i * XS0 + XS1, (i < N) & (D > 1), other=0.)
    x2 = tl.load(X + job * XSB + i * XS0 + 2 * XS1, (i < N) & (D > 2), other=0.)
    x3 = tl.load(X + job * XSB + i * XS0 + 3 * XS1, (i < N) & (D > 3), other=0.)
    y0 = tl.load(Y + job * YSB + j * YS0, j < M, other=0.)
    y1 = tl.load(Y + job * YSB + j * YS0 + YS1, (j < M) & (D > 1), other=0.)
    y2 = tl.load(Y + job * YSB + j * YS0 + 2 * YS1, (j < M) & (D > 2), other=0.)
    y3 = tl.load(Y + job * YSB + j * YS0 + 3 * YS1, (j < M) & (D > 3), other=0.)
    xx = tl.load(XX + job * XXB + i * XX0, i < N, other=0.)
    yy = tl.load(YY + job * YYB + j * YY0, j < M, other=0.)
    la = tl.load(LA + job * LAB + i * LA0, i < N, other=0.).to(tl.float32)
    lb = tl.load(LB + job * LBB + j * LB0, j < M, other=0.).to(tl.float32)
    epsilon = tl.load(E + job * EB).to(tl.float32)
    f = tl.load(F + job * FB + i * F0, i < N, other=0.)
    g = tl.load(G + job * GB + j * G0, j < M, other=0.)
    for step in range(steps):
        if not FIRST_F_READY or step > 0:
            f = _resident_geometry_lse(x0, x1, x2, x3, xx, y0, y1, y2, y3, yy, g, la,
                                        epsilon, M, RN, TILE, D)
        g = _resident_geometry_lse(y0, y1, y2, y3, yy, x0, x1, x2, x3, xx, f, lb,
                                    epsilon, N, RM, TILE, D)
    tl.store(F + job * FB + i * F0, f, i < N)
    tl.store(G + job * GB + j * G0, g, j < M)


@triton.jit
def _resident_geometry_mass(x0, x1, x2, x3, xx, y0, y1, y2, y3, yy, own, other,
                             epsilon, M: tl.constexpr, ROWS: tl.constexpr,
                             TILE: tl.constexpr, D: tl.constexpr):
    """Independent marginal of frozen potentials, without a rounded update."""
    total = tl.zeros([ROWS], tl.float32)
    for start in range(0, M, TILE):
        columns = start + tl.arange(0, TILE)
        take = tl.minimum(columns, M - 1)
        y0_tile = tl.gather(y0, take, axis=0)
        y1_tile = tl.gather(y1, take, axis=0)
        y2_tile = tl.gather(y2, take, axis=0)
        yn = tl.gather(yy, take, axis=0)
        dual = tl.gather(other, take, axis=0)
        dot = x0[:, None] * y0_tile[None, :]
        if D >= 2:
            dot = dot + x1[:, None] * y1_tile[None, :]
        if D >= 3:
            dot = dot + x2[:, None] * y2_tile[None, :]
        if D == 4:
            y3_tile = tl.gather(y3, take, axis=0)
            dot = dot + x3[:, None] * y3_tile[None, :]
        cost = xx[:, None] + yn[None, :] - 2. * dot
        score = (own[:, None] + dual[None, :] - cost) / epsilon
        total += tl.sum(tl.exp(tl.where(columns[None, :] < M, score, -float("inf"))), 1)
    return total


@triton.jit
def _geometry_adaptive_resident_kernel(
    X, Y, XX, YY, A, B, LA, LB, E, F, G, ROW, COL, DEPTH, NEXT,
    N: tl.constexpr, M: tl.constexpr, BATCH: tl.constexpr,
    XS: tl.constexpr, YS: tl.constexpr, XNS: tl.constexpr, YNS: tl.constexpr,
    CAP: tl.constexpr, CHECK: tl.constexpr, TOL: tl.constexpr,
    RN: tl.constexpr, RM: tl.constexpr, TILE: tl.constexpr,
    WORKERS: tl.constexpr, REFILL: tl.constexpr,
    D: tl.constexpr, WARM: tl.constexpr = False, RELAX: tl.constexpr = 1.0,
):
    """Independent per-job phases; optional finite-backlog worker queue.

    Coordinates and duals stay in this CTA. Distances remain tiled. Accepted
    outputs go to immutable job-indexed storage before this CTA claims a new
    job, so a consumer cannot observe a reused slot under an old job identity.
    """
    job = tl.program_id(0)
    i, j = tl.arange(0, RN), tl.arange(0, RM)
    while job < BATCH:
        x0 = tl.load(X + job * XS + i * D, i < N, 0.)
        x1 = tl.load(X + job * XS + i * D + 1, (i < N) & (D > 1), 0.)
        x2 = tl.load(X + job * XS + i * D + 2, (i < N) & (D > 2), 0.)
        x3 = tl.load(X + job * XS + i * D + 3, (i < N) & (D > 3), 0.)
        y0 = tl.load(Y + job * YS + j * D, j < M, 0.)
        y1 = tl.load(Y + job * YS + j * D + 1, (j < M) & (D > 1), 0.)
        y2 = tl.load(Y + job * YS + j * D + 2, (j < M) & (D > 2), 0.)
        y3 = tl.load(Y + job * YS + j * D + 3, (j < M) & (D > 3), 0.)
        xx = tl.load(XX + job * XNS + i, i < N, 0.)
        yy = tl.load(YY + job * YNS + j, j < M, 0.)
        a, b = tl.load(A + job * N + i, i < N, 0.), tl.load(B + job * M + j, j < M, 0.)
        la, lb = tl.load(LA + job * N + i, i < N, 0.), tl.load(LB + job * M + j, j < M, 0.)
        eps = tl.load(E + job)
        if WARM:
            f = tl.load(F + job * N + i, i < N, 0.)
            g = tl.load(G + job * M + j, j < M, 0.)
        else:
            f, g = tl.full((RN,), 0., tl.float32), tl.full((RM,), 0., tl.float32)
        step = 0
        passed = False
        row, col = float("inf"), float("inf")
        while (step < CAP) & ~passed:
            rounds = tl.minimum(CHECK, CAP - step)
            for _ in range(rounds):
                nf = _resident_geometry_lse(x0, x1, x2, x3, xx, y0, y1, y2, y3, yy,
                                            g, la, eps, M, RN, TILE, D)
                if RELAX != 1.0:
                    nf = tl.where(a > 0, f + RELAX * (nf - f), -float("inf"))
                f = nf
                ng = _resident_geometry_lse(y0, y1, y2, y3, yy, x0, x1, x2, x3, xx,
                                            f, lb, eps, N, RM, TILE, D)
                if RELAX != 1.0:
                    ng = tl.where(b > 0, g + RELAX * (ng - g), -float("inf"))
                g = ng
            # Both reductions read the same frozen returned f/g; no update
            # residual or screen is used as the release certificate.
            row_mass = _resident_geometry_mass(x0, x1, x2, x3, xx, y0, y1, y2, y3, yy,
                                               f, g, eps, M, RN, TILE, D)
            col_mass = _resident_geometry_mass(y0, y1, y2, y3, yy, x0, x1, x2, x3, xx,
                                               g, f, eps, N, RM, TILE, D)
            row = tl.sum(tl.where(i < N, tl.abs(row_mass - a), 0.), 0)
            col = tl.sum(tl.where(j < M, tl.abs(col_mass - b), 0.), 0)
            step += rounds
            passed = (row <= TOL) & (col <= TOL)
        tl.store(F + job * N + i, f, i < N)
        tl.store(G + job * M + j, g, j < M)
        tl.store(ROW + job, row)
        tl.store(COL + job, col)
        tl.store(DEPTH + job, step)
        if REFILL:
            job = WORKERS + tl.atomic_add(NEXT, 1)
        else:
            job = BATCH


def geometry_resident_steps_prepared(p, f, g, loga, logb, eps, steps, active_ids=None,
                                     *, _tile=None, _num_warps=8, _first_f_ready=False):
    """D<=4 inference interval: fuse fixed rounds, without storing C/P.

    The caller owns convergence checks and can switch execution at the next
    interval. No history is saved for autograd. Returns compiled kernel metadata
    so local probes can report registers, spills and shared memory.
    """
    if not 1 <= p.dimension <= 4 or max(p.n, p.m) > 512:
        raise ValueError("resident geometry probe requires 1<=D<=4 and N,M <= 512")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (p.x, p.y, f, g, loga, logb, eps)):
        raise ValueError("resident geometry interval is non-autograd")
    _validate_geometry_inputs(p.x, p.y, g, loga, eps, f, active_ids)
    _validate_geometry_inputs(p.y, p.x, f, logb, eps, g, active_ids)
    width = p.batch if active_ids is None else active_ids.numel()
    if width == 0 or steps == 0:
        return None
    tile = (8 if max(p.n, p.m) > 256 else 16) if _tile is None else _tile
    return _geometry_resident_steps_kernel[(width,)](
        p.x, p.y, p.x_squared, p.y_squared, f, g, loga, logb, eps, active_ids,
        steps, p.n, p.m, *p.x.stride(), *p.y.stride(),
        *p.x_squared.stride(), *p.y_squared.stride(),
        *f.stride(), *g.stride(), *loga.stride(), *logb.stride(), eps.stride(0),
        RN=triton.next_power_of_2(p.n), RM=triton.next_power_of_2(p.m), TILE=tile,
        INDEXED=active_ids is not None, FIRST_F_READY=_first_f_ready, D=p.dimension,
        num_warps=_num_warps, enable_fp_fusion=False,
    )


__all__ = [
    "PreparedGeometry",
    "geometry_lse_update",
    "geometry_lse_update_prepared",
    "prepare_geometry",
]
