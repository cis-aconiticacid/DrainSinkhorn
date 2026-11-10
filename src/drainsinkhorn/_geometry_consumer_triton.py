"""Matrix-free transport consumers for prepared squared-Euclidean geometry.

The channel-tiled accumulator follows the organization of FlashSinkhorn's
upstream ``apply_flash.py`` ``_apply_plan_axis1_mat_flashstyle_kernel``.  The
geometry adapter keeps squared-distance evaluation local and uses no runtime
import of that private upstream module.
"""

from __future__ import annotations

import statistics
import time

import torch
import triton
import triton.language as tl

from ._batch_types import SquaredEuclideanGeometry
from ._geometry_triton import PreparedGeometry, _tiled_dot, dot_cache_arguments, prepare_geometry

_BLOCK_M = 64
_BLOCK_N = 128
_BLOCK_K = 32
_BLOCK_D = 16
_CHANNEL_CHOICES = {}


@triton.jit
def _output_kernel(
    X,
    Y,
    XX,
    YY,
    F,
    G,
    E,
    OUT,
    N: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    XS: tl.constexpr,
    YS: tl.constexpr,
    XNS: tl.constexpr,
    YNS: tl.constexpr,
    ROW_TILES: tl.constexpr,
    MODE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    ROW_MASS=None,
    COL_MASS=None,
    VERIFY: tl.constexpr = False,
    DOT_CACHE=None,
    DOT_BATCH: tl.constexpr = 0,
    DOT_ROW: tl.constexpr = 0,
    DOT_COL: tl.constexpr = 0,
):
    """Stream the same distance tiles into a plan or one scalar per row tile."""
    batch = tl.program_id(0)
    tile = tl.program_id(1)
    i = tile * BM + tl.arange(0, BM)
    xx = tl.load(XX + batch * XNS + i, i < N, other=0.0)
    f = tl.load(F + batch * N + i, i < N, other=0.0)
    eps = tl.load(E + batch)
    total = tl.full((BM,), 0.0, tl.float32)
    row_mass = tl.full((BM,), 0.0, tl.float32)
    for start in range(0, M, BN):
        j = start + tl.arange(0, BN)
        dot = _tiled_dot(
            X + batch * XS, Y + batch * YS, i, j, D, 1, D, 1, D, i < N, j < M, BM, BN, 32, False,
            None if DOT_CACHE is None else DOT_CACHE + batch * DOT_BATCH, DOT_ROW, DOT_COL,
        )
        yy = tl.load(YY + batch * YNS + j, j < M, other=0.0)
        g = tl.load(G + batch * M + j, j < M, other=0.0)
        c = xx[:, None] + yy[None, :] - 2.0 * dot
        valid = (i[:, None] < N) & (j[None, :] < M)
        logp = (f[:, None] + g[None, :] - c) / eps
        p = tl.exp(tl.where(valid, logp, -float("inf")))
        if VERIFY:
            row_mass += tl.sum(p, 1)
            tl.atomic_add(COL_MASS + batch * M + j, tl.sum(p, 0), j < M)
        if MODE == 0:
            tl.store(OUT + batch * N * M + i[:, None] * M + j[None, :], p, valid)
        else:
            value = p * c
            if MODE == 2:
                # Exact zero support contributes zero entropy, not 0 * -inf.
                value += eps * p * tl.where(p > 0.0, logp - 1.0, 0.0)
            total += tl.sum(value, 1)
    if MODE != 0:
        tl.store(OUT + batch * ROW_TILES + tile, tl.sum(total, 0))
    if VERIFY:
        tl.store(ROW_MASS + batch * N + i, row_mass, i < N)


def geometry_verify_transport(prepared, f, g, a, b, epsilon):
    """Experimental frozen-state bilateral verifier plus transport cost.

    Row mass and the scalar share one traversal; columns accumulate across row
    tiles before residual reduction. This function never changes solver state.
    """
    p = prepared
    row, col = torch.empty_like(a), torch.zeros_like(b)
    tiles = triton.cdiv(p.n, 32)
    partial = torch.empty((p.batch, tiles), device=f.device, dtype=torch.float32)
    _output_kernel[(p.batch, tiles)](
        p.x, p.y, p.x_squared, p.y_squared, f, g, epsilon, partial,
        p.n, p.m, p.dimension, p.x.stride(0), p.y.stride(0),
        p.x_squared.stride(0), p.y_squared.stride(0), tiles, 1, 32, 64,
        ROW_MASS=row, COL_MASS=col, VERIFY=True, num_warps=4,
        **dot_cache_arguments(p),
    )
    return (row - a).abs().sum(1), (col - b).abs().sum(1), partial.sum(1)


def geometry_output(prepared, f, g, epsilon, output):
    """Materialize only the requested output; scalar scratch is O(B*N/BM)."""
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (prepared.x, prepared.y, f, g, epsilon)
    ):
        from ._geometry_autograd_triton import geometry_consumer

        return geometry_consumer(
            prepared, f, g, epsilon,
            {"plan": 0, "transport_cost": 1, "regularized_value": 2}[output],
        )
    batch, n, d = prepared.x.shape
    m = prepared.m
    mode = {"plan": 0, "transport_cost": 1, "regularized_value": 2}[output]
    row_tiles = triton.cdiv(n, 32)
    shape = (batch, n, m) if mode == 0 else (batch, row_tiles)
    out = torch.empty(shape, device=f.device, dtype=torch.float32)
    _output_kernel[(batch, row_tiles)](
        prepared.x,
        prepared.y,
        prepared.x_squared,
        prepared.y_squared,
        f.contiguous(),
        g.contiguous(),
        epsilon.contiguous(),
        out,
        n,
        m,
        d,
        prepared.x.stride(0),
        prepared.y.stride(0),
        prepared.x_squared.stride(0),
        prepared.y_squared.stride(0),
        row_tiles,
        mode,
        32,
        64,
        num_warps=4,
        **dot_cache_arguments(prepared),
    )
    return out if mode == 0 else out.sum(1)


@triton.jit
def _apply_kernel(
    x_ptr,
    y_ptr,
    xx_ptr,
    yy_ptr,
    f_ptr,
    g_ptr,
    values_ptr,
    epsilon_ptr,
    out_ptr,
    active_ids_ptr,
    n,
    m,
    d: tl.constexpr,
    channels,
    row_tiles,
    stride_xb,
    stride_x0,
    stride_x1,
    stride_yb,
    stride_y0,
    stride_y1,
    stride_xxb,
    stride_yyb,
    stride_fb,
    stride_f0,
    stride_gb,
    stride_g0,
    stride_vb,
    stride_v0,
    stride_v1,
    stride_ob,
    stride_o0,
    stride_o1,
    indexed: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    row_lse_ptr,
    NORMALIZE: tl.constexpr,
    DOT_CACHE=None,
    DOT_BATCH: tl.constexpr = 0,
    DOT_ROW: tl.constexpr = 0,
    DOT_COL: tl.constexpr = 0,
):
    pid_rows = tl.program_id(0)
    pid_d = tl.program_id(1)
    candidate = pid_rows // row_tiles
    row_tile = pid_rows - candidate * row_tiles
    original = candidate
    if indexed:
        original = tl.load(active_ids_ptr + candidate)

    rows = row_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_rows = rows < n
    channels_offsets = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_channels = channels_offsets < channels
    x_base = x_ptr + original * stride_xb
    y_base = y_ptr + original * stride_yb
    f_base = f_ptr + original * stride_fb
    g_base = g_ptr + original * stride_gb
    values_base = values_ptr + original * stride_vb
    out_base = out_ptr + original * stride_ob
    epsilon = tl.load(epsilon_ptr + original).to(tl.float32)
    inverse_epsilon = 1.0 / epsilon

    # Preparation owns the norms. Reuse them across channel tiles as well as
    # across solve, consumer, and backward; shared supports retain stride zero.
    x_squared = tl.load(xx_ptr + original * stride_xxb + rows, mask_rows, 0.0)
    f_values = tl.load(f_base + rows * stride_f0, mask_rows, 0.0).to(tl.float32)

    accumulator = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)
    running_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    running_sum = tl.zeros([BLOCK_M], tl.float32)
    for start_m in range(0, m, BLOCK_N):
        start_m = tl.multiple_of(start_m, BLOCK_N)
        cols = start_m + tl.arange(0, BLOCK_N)
        mask_cols = cols < m
        y_squared = tl.load(yy_ptr + original * stride_yyb + cols, mask_cols, 0.0)
        dot = _tiled_dot(
            x_base, y_base, rows, cols, stride_x0, stride_x1, stride_y0, stride_y1,
            d, mask_rows, mask_cols, BLOCK_M, BLOCK_N, BLOCK_K, False,
            None if DOT_CACHE is None else DOT_CACHE + original * DOT_BATCH, DOT_ROW, DOT_COL,
        )

        g_values = tl.load(
            g_base + cols * stride_g0,
            mask=mask_cols,
            other=0.0,
        ).to(tl.float32)
        squared_distance = x_squared[:, None] + y_squared[None, :] - 2.0 * dot
        scores = (f_values[:, None] + g_values[None, :] - squared_distance) * inverse_epsilon
        scores = tl.where(mask_cols[None, :], scores, -float("inf"))
        block_max = tl.max(scores, axis=1)
        new_max = tl.maximum(running_max, block_max)
        shift = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp(running_max - shift)
        weights = tl.exp(scores - shift[:, None])
        if NORMALIZE:
            running_sum = alpha * running_sum + tl.sum(weights, 1)
        values = tl.load(
            values_base
            + cols[:, None] * stride_v0
            + channels_offsets[None, :] * stride_v1,
            mask=mask_cols[:, None] & mask_channels[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        accumulator = alpha[:, None] * accumulator + tl.dot(
            weights, values, allow_tf32=False
        )
        running_max = new_max

    if NORMALIZE:
        output = accumulator / running_sum[:, None]
        if row_lse_ptr is not None and pid_d == 0:
            tl.store(row_lse_ptr + original * n + rows,
                     running_max + tl.log(running_sum), mask_rows)
    else:
        output = tl.exp(running_max)[:, None] * accumulator
    tl.store(
        out_base
        + rows[:, None] * stride_o0
        + channels_offsets[None, :] * stride_o1,
        output,
        mask=mask_rows[:, None] & mask_channels[None, :],
    )


def _coerce_prepared(
    geometry: SquaredEuclideanGeometry | PreparedGeometry,
) -> PreparedGeometry:
    if isinstance(geometry, PreparedGeometry):
        return geometry
    if isinstance(geometry, SquaredEuclideanGeometry):
        return prepare_geometry(geometry.x, geometry.y)
    raise TypeError("geometry must be SquaredEuclideanGeometry or PreparedGeometry")


def apply_geometry_transport(
    geometry: SquaredEuclideanGeometry | PreparedGeometry,
    f: torch.Tensor,
    g: torch.Tensor,
    epsilon: torch.Tensor,
    target_values: torch.Tensor,
    *,
    active_ids: torch.Tensor | None = None,
    normalization: str | None = None,
    _normalization_lse: torch.Tensor | None = None,
    _autotune: bool = False,
) -> torch.Tensor:
    """Compute ``P @ target_values`` without materializing cost or plan.

    The second launch axis tiles value channels.  Each program computes the
    squared-distance/weight tiles once and accumulates ``BLOCK_D`` channels,
    so channel count K changes the grid by ``ceil(K / BLOCK_D)`` rather than
    repeating the geometry work once per channel.
    """

    prepared = _coerce_prepared(geometry)
    if normalization not in (None, "row"):
        raise ValueError("normalization must be None or 'row'")
    batch, n, dimension = prepared.x.shape
    if f.shape != (batch, n) or g.shape != (batch, prepared.m):
        raise ValueError("f/g shapes do not match prepared geometry")
    if epsilon.shape != (batch,):
        raise ValueError("epsilon must have shape [B]")
    if target_values.ndim == 2:
        values = target_values.unsqueeze(-1)
        squeeze = True
    elif target_values.ndim == 3:
        values = target_values
        squeeze = False
    else:
        raise ValueError("target_values must have shape [B,M] or [B,M,K]")
    if values.shape[:2] != (batch, prepared.m):
        raise ValueError("target_values shape does not match target support")
    tensors = (prepared.x, prepared.y, f, g, epsilon, values)
    if any(not value.is_cuda for value in tensors):
        raise ValueError("geometry transport requires CUDA tensors")
    if any(value.device != prepared.x.device for value in tensors):
        raise ValueError("geometry transport tensors must share one device")
    values = values.float().contiguous()
    f = f.float().contiguous()
    g = g.float().contiguous()
    epsilon = epsilon.float().contiguous()
    if normalization == "row" and not bool(torch.isfinite(f).all()):
        raise ValueError("row normalization requires positive row mass")
    if torch.is_grad_enabled() and any(value.requires_grad for value in tensors):
        if active_ids is not None:
            raise ValueError(
                "differentiable transport consumes final outputs in original batch order"
            )
        from ._geometry_autograd_triton import geometry_consumer

        answer = geometry_consumer(
            prepared, f, g, epsilon, 4 if normalization == "row" else 3, values,
        )
        return answer[..., 0] if squeeze else answer
    answer = _apply_prepared_transport(
        prepared, f, g, epsilon, values, active_ids=active_ids,
        normalization=normalization, _normalization_lse=_normalization_lse,
        _autotune=_autotune,
    )
    return answer[..., 0] if squeeze else answer


def _select_channel_tile(prepared, f, g, epsilon, values, active_ids, normalization):
    """Measure consumer candidates on this device; cache no live tensors."""
    from ._kernel_config import preset_for_device
    device = prepared.x.device
    props = torch.cuda.get_device_properties(device)
    width = prepared.batch if active_ids is None else active_ids.numel()
    key = (device.index, props.name, props.major, props.minor,
           preset_for_device(device).shared_per_block, prepared.n, prepared.m,
           prepared.dimension, prepared.x.stride(0), prepared.y.stride(0),
           prepared.batch, width, values.shape[2], active_ids is not None, normalization)
    cached = _CHANNEL_CHOICES.get(key)
    if cached is not None:
        return cached
    candidates = [16] + [size for size in (32, 64, 128) if size <= values.shape[2]]
    if len(candidates) == 1:
        _CHANNEL_CHOICES[key] = 16
        return 16
    with torch.cuda.device(device):
        def run(size):
            return _apply_prepared_transport(prepared, f, g, epsilon, values,
                active_ids=active_ids, normalization=normalization, _block_d=size)
        reference = run(16)
        eligible = [16]
        for size in candidates[1:]:
            # Candidate layouts cap accumulator area. A target with less
            # shared memory can still reject a compiled candidate explicitly.
            try:
                candidate = run(size)
            except triton.runtime.errors.OutOfResources:
                continue
            if torch.allclose(candidate, reference, rtol=2e-5, atol=2e-5):
                eligible.append(size)
        samples = {size: [] for size in eligible}
        for repeat in range(5):
            for size in (eligible if repeat % 2 == 0 else eligible[::-1]):
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                run(size)
                torch.cuda.synchronize(device)
                samples[size].append((time.perf_counter() - start) * 1000.)
        winner = min(eligible, key=lambda size: statistics.median(samples[size]))
        _CHANNEL_CHOICES[key] = winner
    return winner


def _apply_prepared_transport(
    prepared, f, g, epsilon, values, *, active_ids=None,
    normalization=None, _normalization_lse=None, _block_d=None, _autotune=False,
):
    """Launch on validated contiguous inputs, shared by both autograd modes.

    Values are always [B,M,K] here. A full launch overwrites every output;
    indexed launches keep the public contract of zero inactive slots.
    """
    batch, n, dimension = prepared.x.shape
    if not prepared.autotune:
        from ._kernel_config import preset_for_device
        _autotune = False
        if _block_d is None:
            _block_d = preset_for_device(prepared.x.device).channel_tile
    if _block_d is None:
        _block_d = (_select_channel_tile(prepared, f, g, epsilon, values,
                                        active_ids, normalization) if _autotune else 16)
    allocate = torch.empty if active_ids is None else torch.zeros
    out = allocate(
        (batch, n, values.shape[2]), device=prepared.x.device, dtype=torch.float32
    )
    launch_width = batch if active_ids is None else int(active_ids.numel())
    # Bound accumulator area while scanning larger channel tiles. Actual
    # device timing, rather than channel width alone, decides the winner.
    block_m = _BLOCK_M if _block_d <= 32 else 32
    block_n = _BLOCK_N if _block_d <= 32 else 64
    row_tiles = triton.cdiv(n, block_m)
    channel_tiles = triton.cdiv(values.shape[2], _block_d)
    if launch_width:
        _apply_kernel[(launch_width * row_tiles, channel_tiles)](
            prepared.x,
            prepared.y,
            prepared.x_squared,
            prepared.y_squared,
            f,
            g,
            values,
            epsilon,
            out,
            active_ids,
            n,
            prepared.m,
            dimension,
            values.shape[2],
            row_tiles,
            prepared.x.stride(0),
            prepared.x.stride(1),
            prepared.x.stride(2),
            prepared.y.stride(0),
            prepared.y.stride(1),
            prepared.y.stride(2),
            prepared.x_squared.stride(0),
            prepared.y_squared.stride(0),
            f.stride(0),
            f.stride(1),
            g.stride(0),
            g.stride(1),
            values.stride(0),
            values.stride(1),
            values.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            indexed=active_ids is not None,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=_BLOCK_K,
            BLOCK_D=_block_d,
            row_lse_ptr=_normalization_lse,
            NORMALIZE=normalization == "row",
            **dot_cache_arguments(prepared),
            num_warps=4,
            num_stages=2,
        )
    return out


__all__ = ["apply_geometry_transport"]
