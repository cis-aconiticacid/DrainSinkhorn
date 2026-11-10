"""Offset-based dense Sinkhorn updates for heterogeneous fixed-work batches.

Costs and potentials have packed storage without matrix padding. Tile tables
map each program to one problem and an output-row range; every half-step
launch covers all problems, regardless of their shapes.
"""

from __future__ import annotations

import torch

from ._dense_triton import triton, tl


if triton is not None:

    @triton.jit
    def _update(
        cost_ptr, other_ptr, log_mass_ptr, eps_ptr, descriptors, tiles, out_ptr, partial_ptr,
        TRANSPOSE: tl.constexpr, ROWS: tl.constexpr, REDUCE: tl.constexpr, SPLIT: tl.constexpr,
    ):
        tile = tl.program_id(0)
        # problem, output start, reduction start/end, partial offset (-1: direct)
        entry = tiles + 6 * tile
        problem = tl.load(entry)
        start = tl.load(entry + 1)
        desc = descriptors + 5 * problem
        cost_offset = tl.load(desc)
        n = tl.load(desc + 1)
        m = tl.load(desc + 2)
        f_offset = tl.load(desc + 3)
        g_offset = tl.load(desc + 4)
        if TRANSPOSE:
            out_offset, other_offset = g_offset, f_offset
            output_size, reduction_size = m, n
        else:
            out_offset, other_offset = f_offset, g_offset
            output_size, reduction_size = n, m
        reduction_start, reduction_end = 0, reduction_size
        partial_offset, partial_stride = -1, 1
        if SPLIT:
            reduction_start = tl.load(entry + 2)
            reduction_end = tl.load(entry + 3)
            partial_offset = tl.load(entry + 4)
            partial_stride = tl.load(entry + 5)
        rows = start + tl.arange(0, ROWS)
        valid_rows = rows < output_size
        epsilon = tl.load(eps_ptr + problem)
        maximum = tl.full((ROWS,), -float("inf"), tl.float32)
        total = tl.full((ROWS,), 0.0, tl.float32)
        for base in tl.range(reduction_start, reduction_end, REDUCE):
            cols = base + tl.arange(0, REDUCE)
            valid_cols = cols < tl.minimum(reduction_size, reduction_end)
            valid = valid_rows[:, None] & valid_cols[None, :]
            if TRANSPOSE:
                addresses = cost_offset + cols[None, :] * m + rows[:, None]
            else:
                addresses = cost_offset + rows[:, None] * m + cols[None, :]
            cost = tl.load(cost_ptr + addresses, valid, other=0.0)
            other = tl.load(other_ptr + other_offset + cols, valid_cols, other=-float("inf"))
            scores = tl.where(valid, (other[None, :] - cost) / epsilon, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            # A tile can contain only zero-mass columns. Keep its zero sum
            # until a later tile supplies finite mass, without inf-inf.
            shift = tl.where(new_max == -float("inf"), 0.0, new_max)
            total = total * tl.exp(maximum - shift) + tl.sum(tl.exp(scores - shift[:, None]), 1)
            maximum = new_max
        lse = maximum + tl.log(total)
        if partial_offset < 0:
            log_mass = tl.load(log_mass_ptr + out_offset + rows, valid_rows, other=0.0)
            tl.store(out_ptr + out_offset + rows, epsilon * (log_mass - lse), valid_rows)
        else:
            tl.store(partial_ptr + partial_offset + tl.arange(0, ROWS) * partial_stride,
                     lse, valid_rows)


    @triton.jit
    def _finish_split(partial_ptr, log_mass_ptr, eps_ptr, descriptors, tiles, out_ptr,
                      TRANSPOSE: tl.constexpr, ROWS: tl.constexpr, REDUCE: tl.constexpr):
        """Combine disjoint reduction segments before the dependent half-step."""
        entry = tiles + 4 * tl.program_id(0)
        problem, start = tl.load(entry), tl.load(entry + 1)
        partial_offset, count = tl.load(entry + 2), tl.load(entry + 3)
        desc = descriptors + 5 * problem
        if TRANSPOSE:
            size, out_offset = tl.load(desc + 2), tl.load(desc + 4)
        else:
            size, out_offset = tl.load(desc + 1), tl.load(desc + 3)
        local_rows = tl.arange(0, ROWS)
        rows = start + local_rows
        maximum = tl.full((ROWS,), -float("inf"), tl.float32)
        total = tl.full((ROWS,), 0.0, tl.float32)
        for base in tl.range(0, count, REDUCE):
            cols = base + tl.arange(0, REDUCE)
            values = tl.load(partial_ptr + partial_offset + local_rows[:, None] * count + cols[None, :],
                             (rows[:, None] < size) & (cols[None, :] < count), other=-float("inf"))
            new_max = tl.maximum(maximum, tl.max(values, 1))
            shift = tl.where(new_max == -float("inf"), 0.0, new_max)
            total = total * tl.exp(maximum - shift) + tl.sum(tl.exp(values - shift[:, None]), 1)
            maximum = new_max
        mass = tl.load(log_mass_ptr + out_offset + rows, rows < size, other=0.0)
        epsilon = tl.load(eps_ptr + problem)
        tl.store(out_ptr + out_offset + rows, epsilon * (mass - maximum - tl.log(total)), rows < size)


def _tile_tables(costs: list[torch.Tensor], transpose: bool):
    """Split long reductions with few output tiles; keep wide grids one-pass."""
    updates, finishes = [], []
    partial_size = 0
    for problem, cost in enumerate(costs):
        output_size, reduction_size = cost.shape[::-1] if transpose else cost.shape
        # Small output grids cannot occupy the GPU while scanning a long axis.
        # Independent 512-column segments expose that work without matrix padding.
        split = output_size < 512 and reduction_size > 2048
        chunk = 512 if split else reduction_size
        count = (reduction_size + chunk - 1) // chunk
        for start in range(0, output_size, 16):
            if split:
                finishes.append((problem, start, partial_size, count))
            for index in range(count):
                updates.append((problem, start, index * chunk,
                                min((index + 1) * chunk, reduction_size),
                                partial_size + index if split else -1, count))
            if split:
                partial_size += 16 * count
    device = costs[0].device
    return (torch.tensor(updates, device=device, dtype=torch.int64),
            torch.tensor(finishes, device=device, dtype=torch.int64), partial_size)


def fixed_iterations(
    costs: list[torch.Tensor], a: list[torch.Tensor], b: list[torch.Tensor],
    epsilon: torch.Tensor, iterations: int,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Run K alternating updates on already validated CUDA float32 inputs."""
    device = costs[0].device
    descriptors = []
    c_offset = f_offset = g_offset = 0
    for problem, cost in enumerate(costs):
        n, m = cost.shape
        descriptors.append((c_offset, n, m, f_offset, g_offset))
        c_offset += n * m
        f_offset += n
        g_offset += m
    desc = torch.tensor(descriptors, device=device, dtype=torch.int64)
    row_table, row_finish, row_partial_size = _tile_tables(costs, False)
    column_table, column_finish, column_partial_size = _tile_tables(costs, True)
    partials = torch.empty(max(row_partial_size, column_partial_size), device=device, dtype=torch.float32)
    row_count, column_count = len(row_table), len(column_table)
    row_finish_count, column_finish_count = len(row_finish), len(column_finish)
    packed_cost = torch.cat([cost.reshape(-1) for cost in costs])
    log_a, log_b = torch.cat(a).log(), torch.cat(b).log()
    f = torch.zeros(f_offset, device=device, dtype=torch.float32)
    g = torch.zeros(g_offset, device=device, dtype=torch.float32)
    for _ in range(iterations):
        _update[(row_count,)](
            packed_cost, g, log_a, epsilon, desc, row_table, f, partials,
            TRANSPOSE=False, ROWS=16, REDUCE=128, SPLIT=bool(row_finish_count), num_warps=4,
        )
        if row_finish_count:
            _finish_split[(row_finish_count,)](
                partials, log_a, epsilon, desc, row_finish, f,
                TRANSPOSE=False, ROWS=16, REDUCE=128, num_warps=4,
            )
        _update[(column_count,)](
            packed_cost, f, log_b, epsilon, desc, column_table, g, partials,
            TRANSPOSE=True, ROWS=16, REDUCE=128, SPLIT=bool(column_finish_count), num_warps=4,
        )
        if column_finish_count:
            _finish_split[(column_finish_count,)](
                partials, log_b, epsilon, desc, column_finish, g,
                TRANSPOSE=True, ROWS=16, REDUCE=128, num_warps=4,
            )
    return (
        f.split([cost.shape[0] for cost in costs]),
        g.split([cost.shape[1] for cost in costs]),
    )
