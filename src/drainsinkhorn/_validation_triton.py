"""Existing dense input checks with one scalar device-to-host result.

The public caller checks shapes and dtypes. Two GPU passes check cost tiles
and problem marginals, then merge their error bits into one integer. Shared
cost storage is visited once. No full-sized finite-mask tensor is allocated.
"""

from __future__ import annotations

import torch

from ._dense_triton import tl, triton


if triton is not None:

    @triton.jit
    def _cost_flags(C, FLAGS, SIZE: tl.constexpr, N: tl.constexpr,
                    M: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr,
                    S2: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(
            C + offsets // (N * M) * S0 + offsets // M % N * S1 + offsets % M * S2,
            offsets < SIZE, other=0.0,
        )
        bad = tl.sum((~(tl.abs(values) < float("inf"))).to(tl.int32), 0) > 0
        tl.atomic_or(FLAGS, 1, mask=bad, sem="relaxed")

    @triton.jit
    def _marginal_flags(A, B, E, FLAGS, N: tl.constexpr, M: tl.constexpr,
                        A0: tl.constexpr, A1: tl.constexpr,
                        B0: tl.constexpr, B1: tl.constexpr,
                        E0: tl.constexpr, SHARED_EPSILON: tl.constexpr,
                        BLOCK: tl.constexpr):
        lane = tl.program_id(0).to(tl.int64)
        index = tl.arange(0, BLOCK)
        source = tl.full((BLOCK,), 0.0, tl.float32)
        target = tl.full((BLOCK,), 0.0, tl.float32)
        bad_a = tl.full((BLOCK,), False, tl.int1)
        bad_b = tl.full((BLOCK,), False, tl.int1)
        negative = tl.full((BLOCK,), False, tl.int1)
        for start in tl.range(0, N, BLOCK):
            values = tl.load(A + lane * A0 + (start + index) * A1,
                             start + index < N, other=0.0)
            source += values
            bad_a |= ~(tl.abs(values) < float("inf"))
            negative |= values < 0
        for start in tl.range(0, M, BLOCK):
            values = tl.load(B + lane * B0 + (start + index) * B1,
                             start + index < M, other=0.0)
            target += values
            bad_b |= ~(tl.abs(values) < float("inf"))
            negative |= values < 0
        source_mass, target_mass = tl.sum(source, 0), tl.sum(target, 0)
        epsilon = tl.load(E + lane * E0)
        equal_mass = (source_mass == target_mass) | (
            tl.abs(source_mass - target_mass) <= 1e-7 + 1e-5 * tl.abs(target_mass)
        )
        # Error order matches _validate_group_inputs; one bit per existing check.
        flags = (tl.sum(bad_a.to(tl.int32), 0) > 0).to(tl.int32) * 2
        flags |= (tl.sum(bad_b.to(tl.int32), 0) > 0).to(tl.int32) * 4
        flags |= (~(tl.abs(epsilon) < float("inf"))).to(tl.int32) * 8
        flags |= (tl.sum(negative.to(tl.int32), 0) > 0).to(tl.int32) * 16
        flags |= ((source_mass <= 0) | (target_mass <= 0)).to(tl.int32) * 32
        flags |= (~equal_mass).to(tl.int32) * 64
        flags |= (epsilon <= 0).to(tl.int32) * 128
        if SHARED_EPSILON:
            flags |= (epsilon != tl.load(E)).to(tl.int32) * 256
        tl.atomic_or(FLAGS, flags, mask=flags != 0, sem="relaxed")


    @triton.jit
    def _marginal_flags_packed(A, B, E, FLAGS, BATCH, N: tl.constexpr, M: tl.constexpr,
                               A0: tl.constexpr, A1: tl.constexpr,
                               B0: tl.constexpr, B1: tl.constexpr,
                               E0: tl.constexpr, SHARED_EPSILON: tl.constexpr,
                               BLOCK: tl.constexpr, PB: tl.constexpr):
        # Same checks as _marginal_flags for problems whose sides fit in BLOCK,
        # with PB problems per program.
        lane = tl.program_id(0).to(tl.int64) * PB + tl.arange(0, PB)
        live = lane < BATCH
        index = tl.arange(0, BLOCK)
        a_ok = live[:, None] & (index[None, :] < N)
        b_ok = live[:, None] & (index[None, :] < M)
        values_a = tl.load(A + lane[:, None] * A0 + index[None, :] * A1, a_ok, other=0.0)
        values_b = tl.load(B + lane[:, None] * B0 + index[None, :] * B1, b_ok, other=0.0)
        source_mass, target_mass = tl.sum(values_a, 1), tl.sum(values_b, 1)
        bad_a = tl.sum((~(tl.abs(values_a) < float("inf"))).to(tl.int32), 1) > 0
        bad_b = tl.sum((~(tl.abs(values_b) < float("inf"))).to(tl.int32), 1) > 0
        negative = (tl.sum((values_a < 0).to(tl.int32), 1) + tl.sum((values_b < 0).to(tl.int32), 1)) > 0
        epsilon = tl.load(E + lane * E0, live, other=1.0)
        equal_mass = (source_mass == target_mass) | (
            tl.abs(source_mass - target_mass) <= 1e-7 + 1e-5 * tl.abs(target_mass)
        )
        flags = bad_a.to(tl.int32) * 2
        flags |= bad_b.to(tl.int32) * 4
        flags |= (~(tl.abs(epsilon) < float("inf"))).to(tl.int32) * 8
        flags |= negative.to(tl.int32) * 16
        flags |= ((source_mass <= 0) | (target_mass <= 0)).to(tl.int32) * 32
        flags |= (~equal_mass).to(tl.int32) * 64
        flags |= (epsilon <= 0).to(tl.int32) * 128
        if SHARED_EPSILON:
            flags |= (epsilon != tl.load(E)).to(tl.int32) * 256
        flags = tl.where(live, flags, 0)
        tl.atomic_or(FLAGS + tl.zeros((PB,), tl.int32), flags, mask=flags != 0, sem="relaxed")


_ERRORS = (
    "cost must contain only finite values",
    "a must contain only finite values",
    "b must contain only finite values",
    "epsilon must contain only finite values",
    "marginals must be nonnegative",
    "each marginal must have positive total mass",
    "balanced OT requires equal source and target mass per problem",
    "epsilon must be finite and positive",
)


def validate_values(cost, a, b, epsilon, *, shared_epsilon=False):
    """Validate CUDA FP32 tensor values after public shape/device checks."""
    batch, n, m = cost.shape
    size = (1 if cost.stride(0) == 0 else batch) * n * m
    flags = torch.zeros((), device=cost.device, dtype=torch.int32)
    _cost_flags[(triton.cdiv(size, 2048),)](
        cost, flags, size, n, m, *cost.stride(), BLOCK=2048,
    )
    side = triton.next_power_of_2(max(n, m))
    if side <= 64:
        pack = 2048 // side
        _marginal_flags_packed[(triton.cdiv(batch, pack),)](
            a, b, epsilon, flags, batch, n, m, *a.stride(), *b.stride(), epsilon.stride(0),
            SHARED_EPSILON=shared_epsilon, BLOCK=side, PB=pack,
        )
    else:
        _marginal_flags[(batch,)](
            a, b, epsilon, flags, n, m, *a.stride(), *b.stride(), epsilon.stride(0),
            SHARED_EPSILON=shared_epsilon, BLOCK=256,
        )
    errors = int(flags.item())
    # The shared-epsilon contract was checked before the general value checks.
    if errors & 256:
        raise ValueError("shared_kernel requires fixed iterations and one shared epsilon")
    if errors:
        first = (errors & -errors).bit_length() - 1
        raise ValueError(_ERRORS[first])
