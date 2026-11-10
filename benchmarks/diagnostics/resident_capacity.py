"""Record resident A1 compiler resources and baseline parity, without timing."""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from drainsinkhorn._resident_triton import _adaptive_solve


def compiler_resources(compiled, device):
    """Query the loaded function, including its actual dynamic shared memory.

    CUDA occupancy is a residency limit, not observed scheduling or throughput.
    https://docs.nvidia.com/cuda/archive/12.4.1/cuda-driver-api/group__CUDA__OCCUPANCY.html
    """
    from triton.runtime import driver

    cuda = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
    occupancy = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor
    occupancy.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    occupancy.restype = ctypes.c_int
    warp_size = driver.active.get_current_target().warp_size
    threads = compiled.metadata.num_warps * warp_size
    blocks = ctypes.c_int()
    error = occupancy(ctypes.byref(blocks), ctypes.c_void_p(compiled.function),
                      threads, compiled.metadata.shared)
    if error:
        raise RuntimeError(f"cuOccupancyMaxActiveBlocksPerMultiprocessor failed: {error}")
    properties = torch.cuda.get_device_properties(device)
    return dict(registers=compiled.n_regs, spills=compiled.n_spills,
                shared_bytes=compiled.metadata.shared, num_warps=compiled.metadata.num_warps,
                threads_per_program=threads, active_blocks_per_sm=blocks.value,
                sm_count=properties.multi_processor_count,
                maximum_resident_programs=blocks.value * properties.multi_processor_count)


def launch(kernel, cost, a, b, eps, *, mode=None, cap=53, check_every=5, tolerance=2e-4):
    batch, n, m = cost.shape
    f, g = torch.empty_like(a), torch.empty_like(b)
    row, col = torch.empty_like(eps), torch.empty_like(eps)
    steps = torch.empty(batch, device=cost.device, dtype=torch.int64)
    passage = torch.empty_like(steps)
    options = {} if mode is None else dict(
        EARLY_EXIT=mode == "active", CHECK_INSIDE=mode != "static_fixed",
        FIRST_PASS=None if mode == "active" else passage,
    )
    compiled = kernel[(batch,)](
        cost, a, b, a.log(), b.log(), eps, f, g, row, col, steps,
        n, m, *cost.stride(), cap, check_every, tolerance, n, m, num_warps=4, **options,
    )
    torch.cuda.synchronize()
    resources = compiler_resources(compiled, cost.device)
    return (f, g, row, col, steps), resources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="7ea1cc7e")
    parser.add_argument("--baseline-source-root", type=Path,
                        help="standalone baseline checkout on a benchmark host")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-iterations", type=int, default=53)
    parser.add_argument("--check-every", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=2e-4)
    args = parser.parse_args()
    import triton

    if args.baseline_source_root is None:
        source = subprocess.check_output([
            "git", "show", f"{args.baseline}:open_source/DrainSinkhorn/src/drainsinkhorn/_resident_triton.py"
        ], text=True)
        baseline_identity = args.baseline
    else:
        source = (args.baseline_source_root / "src/drainsinkhorn/_resident_triton.py").read_text(
            encoding="utf-8"
        )
        baseline_identity = subprocess.check_output([
            "git", "-C", str(args.baseline_source_root), "rev-parse", "HEAD"
        ], text=True).strip()
    result = dict(evidence="CUDA correctness/compiler/occupancy probe; not performance",
                  baseline=baseline_identity, device=torch.cuda.get_device_name(),
                  torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__,
                  source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  command=sys.argv, max_iterations=args.max_iterations,
                  check_every=args.check_every, tolerance=args.tolerance,
                  occupancy_scope="CUDA capacity limit for this exact compilation; not measured concurrent execution",
                  cases=[])
    options = dict(cap=args.max_iterations, check_every=args.check_every, tolerance=args.tolerance)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "resident_baseline.py"
        path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("drainsinkhorn._resident_baseline", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        for n in (16, 32, 64):
            torch.manual_seed(1709)
            cost = torch.rand(8, n, n, device="cuda")
            a = torch.rand(8, n, device="cuda") + .1
            b = torch.rand_like(a) + .1
            a, b = a / a.sum(1, keepdim=True), b / b.sum(1, keepdim=True)
            eps = torch.linspace(.01, .2, 8, device="cuda")
            baseline, resources = launch(module._adaptive_solve, cost, a, b, eps, **options)
            case = dict(n=n, baseline_resources=resources, modes={})
            for mode in ("active", "static_checked", "static_fixed"):
                tensors, resources = launch(_adaptive_solve, cost, a, b, eps, mode=mode, **options)
                case["modes"][mode] = resources
                if mode == "active":
                    case["active_bitwise_equal_to_baseline"] = all(
                        torch.equal(x, y) for x, y in zip(baseline, tensors)
                    )
                    assert case["active_bitwise_equal_to_baseline"]
            result["cases"].append(case)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
