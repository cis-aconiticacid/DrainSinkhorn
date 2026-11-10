"""Fixed-work standard-domain Sinkhorn with one K and matrix multi-RHS.

cuBLAS performs the matrix products; ATen dispatches pointwise division and
Triton fuses cost-to-K preparation and final potential conversion. This mode does
not clamp K, add a denominator shift, or switch to log-domain mid-solve.
"""

from __future__ import annotations

import torch

from ._dense_triton import triton, tl


if triton is not None:

    @triton.jit
    def _make_kernel(cost, epsilon, kernel, N: tl.constexpr, M: tl.constexpr,
                     SN: tl.constexpr, SM: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(cost + offsets // M * SN + offsets % M * SM,
                         offsets < N * M, other=0.0)
        eps = tl.load(epsilon)
        tl.store(kernel + offsets, tl.exp(-values / eps), offsets < N * M)

    @triton.jit
    def _to_potential(factor, epsilon, out, flags, N: tl.constexpr, B: tl.constexpr,
                      BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = offsets < N * B
        scale = tl.load(factor + offsets % N * B + offsets // N, valid, other=1.0)
        tl.store(out + offsets, tl.load(epsilon) * tl.log(scale), valid)
        bad = tl.sum((~(tl.abs(scale) < float("inf"))).to(tl.int32), 0) > 0
        tl.atomic_or(flags, 1, mask=bad, sem="relaxed")


def finite_k_shared_kernel(cost, a, b, epsilon, iterations):
    """Return log potentials after exactly K row-then-column scaling rounds.

    The caller validates CUDA FP32, shared cost/epsilon and no gradients.
    K and contiguous [support, batch] marginals are prepared once per call;
    neither the cost nor the kernel acquires a batch dimension in storage.
    The caller's TF32 setting is honored; autocast is disabled for this FP32
    API. Final outputs and fresh residuals use the common dense statistics.
    """
    batch, n, m = cost.shape
    if iterations == 0:
        return torch.zeros_like(a), torch.zeros_like(b)
    kernel = torch.empty((n, m), device=cost.device, dtype=cost.dtype)
    _make_kernel[(triton.cdiv(n * m, 256),)](
        cost, epsilon, kernel, n, m, cost.stride(1), cost.stride(2), BLOCK=256,
    )
    source = a.T.contiguous()
    target = b.T.contiguous()
    v = torch.ones((m, batch), device=cost.device, dtype=cost.dtype)
    transposed_kernel = kernel.T
    with torch.autocast(device_type="cuda", enabled=False):
        for _ in range(iterations):
            # Keep this hot loop in ATen, avoiding a Triton Python dispatch
            # and a marginal layout conversion for each pointwise update.
            u = source / torch.mm(kernel, v)
            v = target / torch.mm(transposed_kernel, u)
    f, g = torch.empty_like(a), torch.empty_like(b)
    flags = torch.zeros((), device=cost.device, dtype=torch.int32)
    _to_potential[(triton.cdiv(n * batch, 256),)](u, epsilon, f, flags, n, batch, BLOCK=256)
    _to_potential[(triton.cdiv(m * batch, 256),)](v, epsilon, g, flags, m, batch, BLOCK=256)
    # Fuse the existing finite-factor check with conversion, then report once.
    # A zero factor is valid: its potential is -inf, as required for zero mass.
    if int(flags.item()):
        raise FloatingPointError("shared_kernel scaling became non-finite; use shared_cost for stable log-domain execution")
    return f, g
