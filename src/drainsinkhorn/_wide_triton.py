"""Fixed-iteration Sinkhorn for problems with one short side (<=128) and one long side.

Label assignment couples a few boxes with tens of thousands of anchors. Each
program keeps the short-side potential on chip and owns one chunk of the long
side. Rows are visited in blocks over the problem's actual short side, so a batch
whose images have few boxes does not pay for the image with the most. A step
updates the chunk's long-side potential and writes each row's partial
log-sum-exp for the next short-side update; the next step combines the partials.
When every chunk of a call fits on the device at once, one launch runs all
steps and programs meet at a counter between steps; otherwise each step is one
launch. Problems in a batch may have different shapes. Costs are packed
short-major ([short, long] contiguous) for both orientations, so a transposed
view of a wide matrix is read the fast way; the orientation only decides which
side the row-then-column order updates first.

Each short-side entry's costs are shifted by their minimum. Label-assignment costs
add penalties near 1e6 for anchors outside a box, and a box whose costs are all
penalized would otherwise carry a potential near 1e6, where FP32 resolves only
0.06 and the plan's exponent errs by 0.6/eps. The shift changes the potential by
a constant and, with the short potential started at minus the shift when the
long side updates first, leaves the K-step map unchanged; plans are formed in
the shifted frame and the returned short potentials are shifted back.
"""

from __future__ import annotations

import torch

from ._dense_triton import triton, tl

SHORT_MAX = 128
# Launch constants from a sweep on captured COCO label-assignment calls (A100): the
# single launch for 2-image calls, separate launches for 16-image calls.
# Chunk of the long side per program when steps are separate launches.
CHUNK = 512
# Chunks tried in order for the single launch; the first whose program count fits
# on the device is used.
LOOP_CHUNKS = (1024, 2048)
# Short-side rows per on-chip [rows, chunk] tile.
ROW_BLOCK = 2
# Chunk partials combined per step at the start of an update.
COMBINE_BLOCK = 32
# Warps per program: the single launch has one program per SM, so it needs more of them.
LOOP_WARPS, STEP_WARPS = 16, 4
# Launch tables depend only on the shapes; training steps repeat them, so reuse the device copies.
_TABLES: dict = {}
_SMS: dict = {}
# Devices whose driver refused the cooperative single launch (e.g. an MPS client limited to
# fewer SMs than the device reports); they use one launch per step.
_REFUSED: set = set()

if triton is not None:

    @triton.jit
    def _update(C, LOG_LONG, LOG_SHORT, EPS, DESC, p, start, local, SHORT_OUT, LONG_OUT, PART_IN, PART_OUT,
                mode, SHORT_ROWS: tl.constexpr, SP: tl.constexpr, RB: tl.constexpr, CH: tl.constexpr,
                CB: tl.constexpr):
        # mode 0: partials from a zero long potential (first step, short rows)
        # mode 1: combine partials -> short potential, update the long chunk, write partials
        # mode 2: initial short potential (first step, short columns), update, write partials
        # mode 3: combine partials -> short potential only (last step, short columns)
        desc = DESC + 7 * p
        c_off = tl.load(desc)
        n = tl.load(desc + 1)
        m = tl.load(desc + 2)
        s_off = tl.load(desc + 3)
        l_off = tl.load(desc + 4)
        part_base = tl.load(desc + 5)
        count = tl.load(desc + 6)
        eps = tl.load(EPS + p)
        if SHORT_ROWS:
            short = n
            long = m
        else:
            short = m
            long = n
        s = tl.arange(0, SP)
        s_ok = s < short
        h = tl.zeros((SP,), tl.float32)
        if mode == 2:
            # Minus the cost shift, set by the host: the shifted problem then runs the same map.
            h = tl.load(SHORT_OUT + s_off + s, s_ok, other=0.0)
        if (mode == 1) | (mode == 3):
            # Combine the chunk partials CB at a time; .cg reads them from L2, where
            # programs on other SMs wrote them.
            maximum = tl.full((SP,), -float("inf"), tl.float32)
            total = tl.zeros((SP,), tl.float32)
            for c0 in range(0, count, CB):
                c = c0 + tl.arange(0, CB)
                block_ok = (c < count)[:, None] & s_ok[None, :]
                value = tl.load(PART_IN + (part_base + c)[:, None] * SP + s[None, :], block_ok,
                                other=-float("inf"), cache_modifier=".cg")
                new_max = tl.maximum(maximum, tl.max(value, 0))
                shift = tl.where(new_max == -float("inf"), 0.0, new_max)
                total = total * tl.exp(maximum - shift) + tl.sum(tl.exp(value - shift[None, :]), 0)
                maximum = new_max
            h = eps * (tl.load(LOG_SHORT + s_off + s, s_ok, other=0.0) - (maximum + tl.log(total)))
            h = tl.where(s_ok, h, 0.0)
            if local == 0:
                tl.store(SHORT_OUT + s_off + s, h, s_ok)
        if mode != 3:
            l = start + tl.arange(0, CH)
            l_ok = l < long
            if mode == 0:
                q = tl.zeros((CH,), tl.float32)
            else:
                # Long-side update: running log-sum-exp down the short side, RB rows at a time.
                col_max = tl.full((CH,), -float("inf"), tl.float32)
                col_sum = tl.zeros((CH,), tl.float32)
                for r0 in range(0, short, RB):
                    rr = r0 + tl.arange(0, RB)
                    ok = (rr < short)[:, None] & l_ok[None, :]
                    h_rows = tl.sum(tl.where(s[None, :] == rr[:, None], h[None, :], 0.0), 1)
                    cost = tl.load(C + c_off + rr[:, None] * long + l[None, :], ok, other=0.0)
                    x = tl.where(ok, (h_rows[:, None] - cost) / eps, -float("inf"))
                    new_max = tl.maximum(col_max, tl.max(x, 0))
                    shift = tl.where(new_max == -float("inf"), 0.0, new_max)
                    col_sum = col_sum * tl.exp(col_max - shift) + tl.sum(tl.exp(x - shift[None, :]), 0)
                    col_max = new_max
                q = eps * (tl.load(LOG_LONG + l_off + l, l_ok, other=0.0) - (col_max + tl.log(col_sum)))
                tl.store(LONG_OUT + l_off + l, q, l_ok)
            # Each row's partial log-sum-exp over this chunk for the next short-side update.
            for r0 in range(0, short, RB):
                rr = r0 + tl.arange(0, RB)
                ok = (rr < short)[:, None] & l_ok[None, :]
                cost = tl.load(C + c_off + rr[:, None] * long + l[None, :], ok, other=0.0)
                y = tl.where(ok, (q[None, :] - cost) / eps, -float("inf"))
                y_max = tl.max(y, 1)
                y_shift = tl.where(y_max == -float("inf"), 0.0, y_max)
                y_sum = tl.sum(tl.exp(y - y_shift[:, None]), 1)
                tl.store(PART_OUT + (part_base + local) * SP + rr, y_shift + tl.log(y_sum), rr < short)

    @triton.jit
    def _step(C, LOG_LONG, LOG_SHORT, EPS, DESC, CHUNKS, SHORT_OUT, LONG_OUT, PART_IN, PART_OUT,
              SHORT_ROWS: tl.constexpr, SP: tl.constexpr, RB: tl.constexpr, CH: tl.constexpr,
              CB: tl.constexpr, MODE: tl.constexpr):
        entry = CHUNKS + 3 * tl.program_id(0)
        _update(C, LOG_LONG, LOG_SHORT, EPS, DESC, tl.load(entry), tl.load(entry + 1), tl.load(entry + 2),
                SHORT_OUT, LONG_OUT, PART_IN, PART_OUT, MODE, SHORT_ROWS, SP, RB, CH, CB)

    @triton.jit
    def _loop(C, LOG_LONG, LOG_SHORT, EPS, DESC, CHUNKS, SHORT_OUT, LONG_OUT, PART, COUNTER, part_stride, steps,
              SHORT_ROWS: tl.constexpr, SP: tl.constexpr, RB: tl.constexpr, CH: tl.constexpr, CB: tl.constexpr):
        # The host launches at most one program per SM as a cooperative grid: the driver
        # either makes all programs resident or refuses the launch, so the counter barrier
        # between steps never waits on an unscheduled program.
        entry = CHUNKS + 3 * tl.program_id(0)
        p = tl.load(entry)
        start = tl.load(entry + 1)
        local = tl.load(entry + 2)
        programs = tl.num_programs(0)
        for step in range(0, steps):
            if SHORT_ROWS:
                mode = tl.where(step == 0, 0, 1)
            else:
                mode = tl.where(step == 0, 2, tl.where(step == steps - 1, 3, 1))
            _update(C, LOG_LONG, LOG_SHORT, EPS, DESC, p, start, local, SHORT_OUT, LONG_OUT,
                    PART + ((step + 1) % 2) * part_stride, PART + (step % 2) * part_stride,
                    mode, SHORT_ROWS, SP, RB, CH, CB)
            tl.debug_barrier()
            tl.atomic_add(COUNTER, 1, sem="release", scope="gpu")
            while tl.atomic_add(COUNTER, 0, sem="acquire", scope="gpu") < (step + 1) * programs:
                pass
            tl.debug_barrier()


def supports(shape) -> bool:
    """Short side on chip, long side worth streaming in chunks."""
    return min(shape) <= SHORT_MAX and max(shape) > 4096


def _sms(device):
    if device not in _SMS:
        _SMS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return _SMS[device]


def _tables(shapes, short_rows, chunk, device):
    key = (device, short_rows, chunk, shapes)
    if key not in _TABLES:
        if len(_TABLES) > 256:
            _TABLES.clear()
        desc, chunks = [], []
        c_off = s_off = l_off = part = 0
        for index, (n, m) in enumerate(shapes):
            short, long = (n, m) if short_rows else (m, n)
            count = -(-long // chunk)
            desc.append((c_off, n, m, s_off, l_off, part, count))
            chunks.extend((index, k * chunk, k) for k in range(count))
            c_off += n * m
            s_off += short
            l_off += long
            part += count
        _TABLES[key] = (torch.tensor(desc, device=device, dtype=torch.int64),
                        torch.tensor(chunks, device=device, dtype=torch.int64),
                        len(chunks), part, max(d[6] for d in desc))
    return _TABLES[key]


def _orientation_group(costs, a, b, eps, iterations, short_rows):
    device = costs[0].device
    shapes = tuple(tuple(c.shape) for c in costs)
    shorts = [min(shape) for shape in shapes]
    longs = [max(shape) for shape in shapes]
    fits = [] if device in _REFUSED else [c for c in LOOP_CHUNKS if sum(-(-l // c) for l in longs) <= _sms(device)]
    chunk = fits[0] if fits else CHUNK
    desc, table, programs, parts, most = _tables(shapes, short_rows, chunk, device)
    sp = max(16, triton.next_power_of_2(max(shorts)))
    meta = dict(SHORT_ROWS=short_rows, SP=sp, RB=ROW_BLOCK, CH=chunk,
                CB=min(COMBINE_BLOCK, triton.next_power_of_2(most)))
    # Short-major packing of the shifted costs: one pass writes the packed copy.
    views = [c if short_rows else c.t() for c in costs]
    shift = [v.amin(1) for v in views]
    packed = torch.empty(sum(s * l for s, l in zip(shorts, longs)), device=device, dtype=torch.float32)
    offset = 0
    for v, s in zip(views, shift):
        torch.sub(v, s[:, None], out=packed[offset:offset + v.numel()].view(v.shape))
        offset += v.numel()
    log_short = torch.cat(list(a if short_rows else b)).log()
    log_long = torch.cat(list(b if short_rows else a)).log()
    shift = torch.cat(shift)
    short_pot = -shift
    long_pot = torch.zeros(sum(longs), device=device, dtype=torch.float32)
    partials = torch.empty(2 * parts * sp, device=device, dtype=torch.float32)
    steps = iterations + 1
    if fits:
        counter = torch.zeros(1, device=device, dtype=torch.int32)
        try:
            _loop[(programs,)](packed, log_long, log_short, eps, desc, table, short_pot, long_pot, partials, counter,
                               parts * sp, steps, num_warps=LOOP_WARPS, launch_cooperative_grid=True, **meta)
        except RuntimeError as error:
            if "cooperative launch" not in str(error):
                raise
            # The driver could not make every program resident; nothing ran. Plan again per step.
            _REFUSED.add(device)
            return _orientation_group(costs, a, b, eps, iterations, short_rows)
    else:
        buffers = partials.split(parts * sp)
        for step in range(steps):
            mode = (0 if short_rows else 2) if step == 0 else (3 if step == steps - 1 and not short_rows else 1)
            _step[(programs,)](packed, log_long, log_short, eps, desc, table, short_pot, long_pot,
                               buffers[(step + 1) % 2], buffers[step % 2], MODE=mode, num_warps=STEP_WARPS,
                               **meta)
    return short_pot.split(shorts), long_pot.split(longs), shift.split(shorts)


def fixed_iterations(costs, a, b, epsilon, iterations, plans=False):
    """K row-then-column updates for validated CUDA float32 problems accepted by ``supports``.

    Returns the row and column potentials, and with ``plans`` the plans formed in the shifted frame.
    """
    f, g, p = [None] * len(costs), [None] * len(costs), [None] * len(costs)
    for short_rows in (True, False):
        index = [i for i, c in enumerate(costs) if (c.shape[0] <= c.shape[1]) == short_rows]
        if not index:
            continue
        shorts, longs, shifts = _orientation_group([costs[i] for i in index], [a[i] for i in index],
                                                   [b[i] for i in index], epsilon[index], iterations, short_rows)
        for position, i in enumerate(index):
            short, long, shift = shorts[position], longs[position], shifts[position]
            if short_rows:
                f[i], g[i] = short + shift, long
                if plans:
                    p[i] = torch.exp((short[:, None] + long[None, :] - (costs[i] - shift[:, None])) / epsilon[i])
            else:
                f[i], g[i] = long, short + shift
                if plans:
                    p[i] = torch.exp((long[:, None] + short[None, :] - (costs[i] - shift[None, :])) / epsilon[i])
    return (tuple(f), tuple(g), tuple(p)) if plans else (tuple(f), tuple(g))
