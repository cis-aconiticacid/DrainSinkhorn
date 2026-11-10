"""Matrix-free geometry over immutable job/offset and compact tile descriptors.

Each launch is one mathematical half-step. Completed jobs lose their tile
descriptors; coordinates and potentials stay in their original packed slots.
No slot refill or cross-phase overlap occurs, so no generation counter is needed.
"""

from dataclasses import replace
from itertools import accumulate

import torch
import triton
import triton.language as tl

from ._batch_types import BatchSolveResult
from ._kernel_config import configured_kernel, preset_for_device
from ._geometry_triton import _tiled_dot, _online_softmax_rescale, _final_lse, prepare_geometry


@triton.autotune(
    configs=[triton.Config({"BN": bn}, num_warps=w) for bn, w in ((32, 4), (64, 4), (128, 4))],
    key=["D", "MAX_N", "MAX_M", "DEVICE", "VERIFY"],
)
@triton.jit
def _ragged_geometry_half(
    X,
    Y,
    XX,
    YY,
    OTHER,
    OUT,
    LOGA,
    A,
    E,
    OFFX,
    OFFY,
    SIZEX,
    SIZEY,
    JOBS,
    TILES,
    ERROR,
    D: tl.constexpr,
    MAX_N: tl.constexpr,
    MAX_M: tl.constexpr,
    DEVICE: tl.constexpr,
    VERIFY: tl.constexpr,
    BN: tl.constexpr,
):
    tile = tl.program_id(0)
    job = tl.load(JOBS + tile)
    row = tl.load(TILES + tile) * 16 + tl.arange(0, 16)
    n, m = tl.load(SIZEX + job), tl.load(SIZEY + job)
    ox, oy = tl.load(OFFX + job), tl.load(OFFY + job)
    eps = tl.load(E + job)
    xx = tl.load(XX + ox + row, row < n, 0.0)
    maximum = tl.full((16,), -float("inf"), tl.float32)
    total = tl.zeros((16,), tl.float32)
    if VERIFY:
        frozen = tl.load(OUT + ox + row, row < n, 0.0)
    for start in range(0, m, BN):
        col = start + tl.arange(0, BN)
        yy = tl.load(YY + oy + col, col < m, 0.0)
        dot = _tiled_dot(
            X + ox * D, Y + oy * D, row, col, D, 1, D, 1, D, row < n, col < m, 16, BN, 32, False
        )
        other = tl.load(OTHER + oy + col, col < m, 0.0)
        if VERIFY:
            # Audit actual frozen P in each direction before retirement.
            cost = xx[:, None] + yy[None, :] - 2.0 * dot
            logp = (frozen[:, None] + other[None, :] - cost) / eps
            weights = tl.exp(tl.where((row[:, None] < n) & (col[None, :] < m), logp, -float("inf")))
            total += tl.sum(weights, 1)
        else:
            score = tl.where(
                col[None, :] < m, (other[None, :] - yy[None, :] + 2.0 * dot) / eps, -float("inf")
            )
            new_max, rescale, weights = _online_softmax_rescale(score, maximum, False)
            total = total * rescale + tl.sum(weights, 1)
            maximum = new_max
    if VERIFY:
        mass = tl.load(A + ox + row, row < n, 0.0)
        tl.store(ERROR + ox + row, tl.abs(total - mass), row < n)
    else:
        loga = tl.load(LOGA + ox + row, row < n, 0.0)
        next_value = eps * (loga + xx / eps - _final_lse(maximum, total, False))
        tl.store(OUT + ox + row, next_value, row < n)


@triton.jit
def _ragged_error_sum(ERROR, OFF, SIZE, OUT, BLOCK: tl.constexpr):
    job = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    values = tl.load(ERROR + tl.load(OFF + job) + i, i < tl.load(SIZE + job), 0.0)
    tl.store(OUT + job, tl.sum(values, 0))


def solve_ragged_geometry(costs, av, bv, ev, *, output, **options):
    """Explicit inference route; pack once, preserve original result consumers."""
    from .batch import _prepare_group_marginal, _prepare_group_epsilon, _validate_solver_controls

    controls = options
    iterations = controls["iterations"]
    tolerance = _validate_solver_controls(
        iterations,
        controls["tolerance"],
        controls["max_iterations"],
        controls["check_every"],
        controls["completion"],
    )
    if (
        controls["geometry_gradient"] != "unroll"
        or controls["backward_steps"] is not None
        or controls["relaxation"] != 1
        or controls["geometry_execution"] != "streaming"
    ):
        raise ValueError("ragged geometry supports ordinary streaming inference")
    if controls["completion"] not in ("active", "static"):
        raise ValueError("ragged geometry supports active or static completion")
    tensors = [t for c in costs for t in (c.x, c.y)] + av + bv + ev
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in tensors
    ):
        raise ValueError("ragged geometry supports inference only")
    count = len(costs)
    prepared = [prepare_geometry(c.x[None], c.y[None], autotune=options.get("autotune")) for c in costs]
    device = prepared[0].x.device
    ns, ms = [p.n for p in prepared], [p.m for p in prepared]
    ox, oy = list(accumulate([0] + ns))[:-1], list(accumulate([0] + ms))[:-1]
    args = []
    for sizes, offsets, side in ((ns, ox, "x"), (ms, oy, "y")):
        coords = torch.cat([getattr(p, side)[0] for p in prepared])
        norms = torch.cat([getattr(p, side + "_squared")[0] for p in prepared])
        mass = torch.cat(
            [
                _prepare_group_marginal(av if side == "x" else bv, [i], n, device, torch.float32)[0]
                for i, n in enumerate(sizes)
            ]
        )
        jobs = [i for i, n in enumerate(sizes) for _ in range(triton.cdiv(n, 16))]
        tiles = [j for n in sizes for j in range(triton.cdiv(n, 16))]
        args.append(
            dict(
                coords=coords,
                norms=norms,
                mass=mass,
                log=mass.log(),
                state=torch.zeros_like(mass),
                error=torch.zeros_like(mass),
                residual=torch.empty(count, device=device),
                offsets=torch.tensor(offsets, device=device),
                sizes=torch.tensor(sizes, device=device),
                jobs=torch.tensor(jobs, device=device),
                tiles=torch.tensor(tiles, device=device),
                max=max(sizes),
            )
        )
    epsilon = _prepare_group_epsilon(ev, list(range(count)), device, torch.float32)
    # Preserve the ordinary solver's input contract on packed storage.
    valid = torch.isfinite(epsilon).all() & (epsilon > 0).all()
    for side in args:
        mass = side["mass"]
        valid = valid & torch.isfinite(mass).all() & (mass >= 0).all()
        _ragged_error_sum[(count,)](
            mass,
            side["offsets"],
            side["sizes"],
            side["residual"],
            triton.next_power_of_2(side["max"]),
        )
        valid = valid & (side["residual"] > 0).all()
    valid = (
        valid & torch.isclose(args[0]["residual"], args[1]["residual"], rtol=1e-5, atol=1e-7).all()
    )
    if not bool(valid):
        raise ValueError(
            "ragged geometry requires finite positive epsilon and finite nonnegative balanced marginals"
        )
    depths = torch.full((count,), -1, device=device, dtype=torch.long)
    alive = torch.ones(count, device=device, dtype=torch.bool)
    traces = []

    kernel, launch_kwargs = configured_kernel(
        _ragged_geometry_half, prepared[0].autotune,
        BN=preset_for_device(device).ragged_bn, num_warps=4)

    def half(left, right, verify=False):
        kernel[(left["jobs"].numel(),)](
            left["coords"],
            right["coords"],
            left["norms"],
            right["norms"],
            right["state"],
            left["state"],
            left["log"],
            left["mass"],
            epsilon,
            left["offsets"],
            right["offsets"],
            left["sizes"],
            right["sizes"],
            left["jobs"],
            left["tiles"],
            left["error"],
            prepared[0].dimension,
            left["max"],
            right["max"],
            device.index,
            verify,
            **launch_kwargs,
        )

    def verify():
        for left, right in (args, args[::-1]):
            half(left, right, True)
            _ragged_error_sum[(count,)](
                left["error"],
                left["offsets"],
                left["sizes"],
                left["residual"],
                triton.next_power_of_2(left["max"]),
            )
        return torch.maximum(args[0]["residual"], args[1]["residual"])

    cap = iterations if iterations is not None else controls["max_iterations"]
    checks = 0
    residual = None
    for step in range(1, cap + 1):
        half(*args)
        half(*args[::-1])
        if controls["diagnostics"]:
            traces.append(args[0]["jobs"].numel())
        if iterations is None and (step % controls["check_every"] == 0 or step == cap):
            residual = verify()
            checks += 1
            passed = residual <= tolerance
            depths = torch.where((depths < 0) & passed, step, depths)
            alive = ~passed
            if controls["completion"] == "active":
                for side in args:
                    keep = alive[side["jobs"]]
                    side["jobs"], side["tiles"] = side["jobs"][keep], side["tiles"][keep]
                if not args[0]["jobs"].numel():
                    break
            elif bool(passed.all()):
                break
    if iterations is not None or cap == 0:
        residual = verify()
    depths = (
        torch.full_like(depths, cap)
        if iterations is not None
        else torch.where(depths < 0, cap, depths)
    )
    f = tuple(args[0]["state"].split(ns))
    g = tuple(args[1]["state"].split(ms))
    result = BatchSolveResult(
        f=f,
        g=g,
        output=tuple(zip(f, g)),
        plan=None,
        transport_cost=None,
        regularized_value=None,
        iterations_per_problem=depths,
        converged=residual <= tolerance,
        residual=residual,
        row_residual=args[0]["residual"],
        column_residual=args[1]["residual"],
        active_width_trace=(),
        logical_active_width_trace=(),
        active_ids_trace=(),
        backend="triton-geometry-ragged",
        completion=controls["completion"],
        output_kind=output,
        heterogeneous=True,
        host_synchronizations=checks,
        _cost=tuple(prepared),
        _epsilon=epsilon,
        execution_details={"row_tile_trace": traces, "state_layout": "immutable job offsets"},
    )
    if output != "potentials":
        value = {
            "transport_cost": result.compute_transport_cost,
            "regularized_value": result.compute_regularized_value,
            "plan": result.materialize_plan,
        }[output]()
        result = replace(result, output=value, **{output: value})
    return result
