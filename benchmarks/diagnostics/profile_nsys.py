"""Run one warmed MOT bucket-016 solve inside an Nsight Systems NVTX capture."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("drain", "ott", "pot"), required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    import torch
    from benchmarks.backends import drainsinkhorn, ott_jax, pot_native
    from benchmarks.workloads import mot17_association

    config = {
        "artifact": str(args.artifact.resolve()),
        "epsilon": 0.05, "stopping": "adaptive", "tolerance": 1e-4,
        "quality_tolerance": 0.002, "max_iterations": 500, "check_every": 5,
        "multi_gpu_mode": "fixed_work_shard",
    }
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    request = mot17_association.build_request(config, device=device, rank=0, world_size=1)
    request.validate()
    module = {"drain": drainsinkhorn, "ott": ott_jax, "pot": pot_native}[args.backend]
    backend_config = {"source_root": str(args.source_root), "diagnostics": False} if args.backend == "drain" else {}
    backend = module.create_backend(backend_config, device=device)

    for _ in range(3):
        warm = backend.solve(request)
        torch.cuda.synchronize()
        del warm

    # --capture-range=nvtx --nvtx-capture=profiled_solve collects only this call.
    torch.cuda.nvtx.range_push("profiled_solve")
    result = backend.solve(request)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    quality = mot17_association.consume_and_validate(request, result, config)
    payload = {
        "schema": "drainsinkhorn_nsys_mot16_arm_v1",
        "backend": args.backend, "source_commit": subprocess.check_output(
            ["git", "-C", str(args.source_root), "rev-parse", "HEAD"], text=True
        ).strip(),
        "artifact": str(args.artifact),
        "artifact_sha256": __import__("hashlib").sha256(args.artifact.read_bytes()).hexdigest(),
        "quality_pass": quality.get("strict_quality_pass", quality.get("quality_pass")),
        "quality_max_l1": quality.get("maximum_marginal_l1"),
        "metadata": {key: str(value) for key, value in result.metadata.items() if key != "first_passage"},
        "gpu": torch.cuda.get_device_name(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "nccl": str(torch.cuda.nccl.version()),
        "python": platform.python_version(), "argv": [sys.executable, *sys.argv],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not payload["quality_pass"]:
        raise RuntimeError(f"quality_failed: {payload['quality_max_l1']}")


if __name__ == "__main__":
    main()
