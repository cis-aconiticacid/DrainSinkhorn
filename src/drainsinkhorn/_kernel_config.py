"""Fixed CUDA launch rules, without compiling or timing candidate kernels.

See docs/KERNEL_PRESETS.md for the resource model and its source references.
Resource estimates guide tile selection; they are not compiler occupancy data.
"""

from dataclasses import dataclass
from functools import lru_cache

import torch


@dataclass(frozen=True)
class KernelPreset:
    name: str
    max_rows: int
    max_stages: int
    sm_count: int
    shared_per_sm: int
    shared_per_block: int
    registers_per_sm: int
    ragged_bn: int = 64
    channel_tile: int = 16
    resident_tile: int = 8
    resident_warps: int = 4
    separable_warps: int = 4

    @lru_cache(maxsize=256)
    def _lse_layout(self, n, m, dimension, active_width, cached_dot):
        # Bound padding and keep at least two row-program waves where possible.
        bm = min(self.max_rows, 16 if n <= 32 else 32 if n <= 128 else 64)
        while bm > 16 and active_width * ((n + bm - 1) // bm) < 2 * self.sm_count:
            bm //= 2
        bn = 16 if m <= 32 else 32 if m <= 128 else 128
        bk = 32 if dimension >= 32 and not cached_dot else 16
        warps = 4

        # Two score-sized values plus coordinate operands and row statistics.
        # Four blocks' worth of register budget is a target, not a guarantee.
        def register_estimate():
            operands = 0 if cached_dot else (bm + bn) * min(dimension, bk)
            return 2 * bm * bn + operands + 8 * bm

        while bn > 16 and register_estimate() > self.registers_per_sm // 4:
            bn //= 2

        # Extra stages only for a dot-product loop with work to overlap.
        # Cached dot products have no K loop.
        stages = self.max_stages if dimension > bk and not cached_dot else 2
        operand_bytes = 4 * (bm + bn) * bk
        shared_budget = min(self.shared_per_block, self.shared_per_sm // 2)
        while stages > 1 and stages * operand_bytes > shared_budget:
            stages -= 1
        return bm, bn, bk, warps, stages

    def lse_kwargs(self, n, m, dimension=3, active_width=1, *, cached_dot=False):
        """Choose one launch from host-side shape/device metadata only."""
        bm, bn, bk, warps, stages = self._lse_layout(
            n, m, dimension, active_width, cached_dot)
        return dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                    num_warps=warps, num_stages=stages)


_ARCHITECTURES = {
    (8, 0): ("ampere-sm80", 64, 3),
    (8, 6): ("ampere-sm86", 32, 2),
    (8, 9): ("ada-sm89", 32, 2),
    (9, 0): ("hopper-sm90", 64, 3),
}


def preset_for_properties(properties, *, driver_shared_limit=None):
    """Pure policy construction; runtime properties also respect smaller GPUs."""
    capability = (properties.major, properties.minor)
    name, rows, stages = _ARCHITECTURES.get(capability, ("generic", 32, 2))
    # PyTorch 2.5 does not expose either shared-memory attribute. Triton's
    # driver query supplies the actual opt-in block limit on that version.
    # A block's capacity is also a conservative lower bound for SM capacity;
    # use it for the resource budget, without guessing from a GPU name.
    shared = getattr(properties, "shared_memory_per_multiprocessor", driver_shared_limit)
    block = getattr(properties, "shared_memory_per_block_optin", driver_shared_limit)
    if shared is None or block is None:
        raise ValueError("shared-memory limits require CUDA driver metadata")
    if shared < 128 * 1024:
        rows, stages = min(rows, 32), min(stages, 2)
    return KernelPreset(name, rows, stages, properties.multi_processor_count,
                        shared, block,
                        properties.regs_per_multiprocessor,
                        ragged_bn=128 if shared >= 128 * 1024 else 64)


@lru_cache(maxsize=None)
def _preset_for_index(index):
    properties = torch.cuda.get_device_properties(index)
    shared_limit = None
    if not all(hasattr(properties, field) for field in (
            "shared_memory_per_multiprocessor", "shared_memory_per_block_optin")):
        from triton.runtime import driver
        shared_limit = driver.active.utils.get_device_properties(index)["max_shared_mem"]
    return preset_for_properties(properties, driver_shared_limit=shared_limit)


def preset_for_device(device):
    device = torch.device(device)
    index = torch.cuda.current_device() if device.index is None else device.index
    return _preset_for_index(index)


def resolve_autotune(value, inherited=True):
    if value is not None and type(value) is not bool:
        raise TypeError("autotune must be bool or None")
    return inherited if value is None else value


def configured_kernel(kernel, autotune, **fixed):
    """Bypass a Triton Autotuner entirely when using preset launch arguments."""
    return (kernel, {}) if autotune else (kernel.fn, fixed)
