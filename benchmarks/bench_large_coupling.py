"""Scope probe for one large OT-FM-like coupling on a single A100.

Each backend runs in a fresh process on the same card for a given (n, d).
Solve-only wall times exclude synthetic input generation and quality checking.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path


BACKENDS = {
    "drain": "benchmarks.backends.drainsinkhorn",
    "flash": "benchmarks.backends.flashsinkhorn_upstream",
    "ott": "benchmarks.backends.ott_jax",
    "pot": "benchmarks.backends.pot_native",
}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def gpu_memory_mib() -> int | None:
    try:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        output = subprocess.check_output(["nvidia-smi", f"--id={visible}",
                                          "--query-gpu=memory.used",
                                          "--format=csv,noheader,nounits"], text=True)
        return int(output.splitlines()[0].strip())
    except (OSError, ValueError, subprocess.CalledProcessError, IndexError):
        return None


def make_data(n: int, dimension: int, seed: int):
    import torch
    from benchmarks.core.protocol import SolveRequest

    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    scale = 1.0 / math.sqrt(dimension)
    x = torch.randn((1, n, dimension), device=device, dtype=torch.float32) * scale
    y = torch.randn((1, n, dimension), device=device, dtype=torch.float32) * scale
    sample_cost = ((x[:, :128, None, :] - y[:, None, :128, :]) ** 2).sum(-1)
    cost_median = float(sample_cost.median().item())
    epsilon = 0.03 * cost_median
    a = torch.full((1, n), 1.0 / n, device=device)
    b = torch.full((1, n), 1.0 / n, device=device)
    request = SolveRequest(x=x, y=y, a=a, b=b, epsilon=epsilon,
                           iterations=None, tolerance=1e-4,
                           max_iterations=500, check_every=5, output="potentials")
    request.validate()
    digest = hashlib.sha256()
    for value in (x, y):
        digest.update(value.cpu().numpy().tobytes())
    return request, cost_median, digest.hexdigest()


def quality(request, result, chunk: int = 128) -> dict:
    """Rebuild both marginals from returned potentials in FP64 row chunks."""
    import torch

    if result.f is None or result.g is None:
        return {"status": "missing_potentials", "quality_pass": False}
    x = request.x[0].double()
    y = request.y[0].double()
    f = result.f[0].double()
    g = result.g[0].double()
    eps = float(request.epsilon)
    y2 = (y * y).sum(1)
    rows = torch.empty_like(request.a[0], dtype=torch.float64)
    cols = torch.zeros_like(request.b[0], dtype=torch.float64)
    for start in range(0, x.shape[0], chunk):
        end = min(start + chunk, x.shape[0])
        xx = x[start:end]
        cost = (xx * xx).sum(1)[:, None] + y2[None] - 2 * (xx @ y.T)
        plan = torch.exp((f[start:end, None] + g[None] - cost) / eps)
        rows[start:end] = plan.sum(1)
        cols += plan.sum(0)
    row_l1 = float((rows - request.a[0].double()).abs().sum().item())
    col_l1 = float((cols - request.b[0].double()).abs().sum().item())
    return {"status": "evaluated", "row_l1": row_l1, "column_l1": col_l1,
            "quality_pass": max(row_l1, col_l1) <= 0.002,
            "strict_1e4_pass": max(row_l1, col_l1) <= 0.0001}


def single(args: argparse.Namespace) -> int:
    cache = args.output / "cache"
    if cache.exists():
        raise ValueError("fresh backend process requires a new cache root")
    cache.mkdir(parents=True)
    os.environ["TRITON_CACHE_DIR"] = str(cache / "triton")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache / "inductor")
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(cache / "jax")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    import torch

    request, cost_median, input_sha = make_data(args.n, args.dimension, args.seed)
    module = importlib.import_module(BACKENDS[args.backend])
    config = {"source_root": str(args.source_root), "diagnostics": False} if args.backend == "drain" else {}
    backend = module.create_backend(config, device=torch.device("cuda:0"))

    def call():
        torch.cuda.synchronize()
        begun = time.perf_counter()
        value = backend.solve(request)
        torch.cuda.synchronize()
        return time.perf_counter() - begun, value

    first_seconds, result = call()
    torch_peak = int(torch.cuda.max_memory_allocated())
    card_after_first_mib = gpu_memory_mib()
    first_quality = quality(request, result)
    for _ in range(args.warmup):
        call()
    timings = []
    for _ in range(args.repeat):
        elapsed, result = call()
        timings.append(elapsed)
    final_quality = quality(request, result)
    payload = {
        "schema": "drainsinkhorn_large_coupling_arm_v1",
        "backend": args.backend, "n": args.n, "dimension": args.dimension,
        "seed": args.seed, "batch": 1, "epsilon_rule": "0.03 * median(sampled squared cost)",
        "sampled_cost_median": cost_median, "epsilon": request.epsilon,
        "input_xy_sha256": input_sha,
        "first_solve_seconds": first_seconds, "steady_solve_seconds": timings,
        "steady_solve_median_seconds": statistics.median(timings),
        "warmup": args.warmup, "repeat": args.repeat,
        "first_quality": first_quality, "final_quality": final_quality,
        "torch_peak_allocated_bytes": torch_peak if args.backend != "ott" else None,
        "card_memory_after_first_mib": card_after_first_mib,
        "card_memory_scope": "whole visible card snapshot, not process peak",
        "gpu": torch.cuda.get_device_name(0),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "nccl": str(torch.cuda.nccl.version()), "python": platform.python_version(),
        "source_commit": subprocess.run(["git", "-C", str(args.source_root), "rev-parse", "HEAD"], capture_output=True,
                                        text=True, check=False).stdout.strip() or None,
        "argv": [sys.executable, *sys.argv],
    }
    write_json(args.output / "result.json", payload)
    if not first_quality["quality_pass"] or not final_quality["quality_pass"]:
        print("quality_failed: see result.json", flush=True)
        return 2
    return 0


def pair(args: argparse.Namespace) -> int:
    started = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    root = args.output / f"attempt-{started}-{os.getpid()}"
    root.mkdir(parents=True, exist_ok=False)
    order = list(BACKENDS)
    order = order[args.order_shift % len(order):] + order[:args.order_shift % len(order)]
    rows = []
    for backend in order:
        arm = root / backend
        arm.mkdir()
        command = [sys.executable, str(Path(__file__).resolve()), "single",
                   "--n", str(args.n), "--dimension", str(args.dimension),
                   "--seed", str(args.seed), "--backend", backend,
                   "--source-root", str(args.source_root), "--output", str(arm),
                   "--warmup", str(args.warmup), "--repeat", str(args.repeat)]
        try:
            with (arm / "run.log").open("wb") as log:
                completed = subprocess.run(command, cwd=Path(__file__).resolve().parents[1], stdout=log,
                                           stderr=subprocess.STDOUT, timeout=args.timeout)
            returncode = completed.returncode
            state = "done" if returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            returncode = 124
            state = "timeout"
        result = arm / "result.json"
        rows.append({"backend": backend, "status": state, "exit_code": returncode,
                     "result": str(result) if result.exists() else None,
                     "log": str(arm / "run.log")})
        write_json(root / "progress.json", {"n": args.n, "dimension": args.dimension, "arms": rows})
    write_json(root / "summary.json", {
        "schema": "drainsinkhorn_large_coupling_case_v1", "n": args.n,
        "dimension": args.dimension, "seed": args.seed,
        "order": order, "arms": rows,
        "timing_boundary": "solver API only; fresh process first call and subsequent warm solves",
        "quality_boundary": "FP64 reconstruction from returned f/g, both full marginals",
        "output_root": str(root),
    })
    print(root / "summary.json", flush=True)
    return 0 if all(row["status"] == "done" for row in rows) else 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("single", "pair"):
        item = sub.add_parser(name)
        item.add_argument("--n", type=int, required=True)
        item.add_argument("--dimension", type=int, required=True)
        item.add_argument("--seed", type=int, default=20260924)
        item.add_argument("--source-root", type=Path, required=True)
        item.add_argument("--output", type=Path, required=True)
        item.add_argument("--warmup", type=int, default=3)
        item.add_argument("--repeat", type=int, default=20)
        if name == "single":
            item.add_argument("--backend", choices=tuple(BACKENDS), required=True)
        else:
            item.add_argument("--order-shift", type=int, default=0)
            item.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if args.action == "single":
        raise SystemExit(single(args))
    raise SystemExit(pair(args))


if __name__ == "__main__":
    main()
