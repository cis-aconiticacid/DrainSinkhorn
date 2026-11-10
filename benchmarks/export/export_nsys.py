"""Export the three final-source MOT16 Nsight diagnostics as a trace table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .analyze_nsys_solve import analyze


FIELDS = (
    "backend", "source_commit", "artifact_sha256", "trace_sha256",
    "quality_max_l1", "kernel_launches", "gpu_kernel_duration_sum_ms",
    "cuda_runtime_calls", "cuda_sync_api_calls", "cuda_sync_api_host_duration_sum_ms",
    "cupti_synchronization_events", "nvtx_duration_ms", "gpu", "cuda_visible_devices",
    "torch", "cuda", "nccl",
)


def export(inputs: dict[str, Path], source_commit: str, output: Path) -> list[dict]:
    if set(inputs) != {"drain", "ott", "pot"}:
        raise ValueError("A4 table needs Drain, OTT, and POT traces")
    rows = []
    artifacts = set()
    environments = set()
    for backend, root in sorted(inputs.items()):
        quality = json.loads((root / "quality.json").read_text(encoding="utf-8"))
        if quality["backend"] != backend or quality["source_commit"] != source_commit:
            raise ValueError(f"backend or source mismatch in {root}")
        if not quality["quality_pass"] or float(quality["quality_max_l1"]) > 0.002:
            raise ValueError(f"common quality gate failed in {root}")
        trace = analyze(root / "trace.sqlite")
        artifacts.add(quality["artifact_sha256"])
        environments.add((quality["gpu"], quality["torch"], quality["cuda"],
                          str(quality["nccl"])))
        rows.append({
            "backend": backend, "source_commit": source_commit,
            "artifact_sha256": quality["artifact_sha256"],
            "trace_sha256": trace["source_sha256"],
            "quality_max_l1": quality["quality_max_l1"],
            "kernel_launches": trace["kernel_launches_by_runtime_correlation"],
            "gpu_kernel_duration_sum_ms": trace["gpu_kernel_duration_sum_ns"] / 1e6,
            "cuda_runtime_calls": trace["cuda_runtime_calls"],
            "cuda_sync_api_calls": trace["cuda_sync_api_calls"],
            "cuda_sync_api_host_duration_sum_ms": (
                trace["cuda_sync_api_host_duration_sum_ns"] / 1e6),
            "cupti_synchronization_events": trace["cupti_synchronization_events"],
            "nvtx_duration_ms": trace["nvtx_duration_ns"] / 1e6,
            "gpu": quality["gpu"], "cuda_visible_devices": quality["cuda_visible_devices"],
            "torch": quality["torch"],
            "cuda": quality["cuda"], "nccl": quality["nccl"],
        })
    if len(artifacts) != 1 or len(environments) != 1:
        raise ValueError("A4 traces mix input artifact or GPU/software environment")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing export: {output}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "nsys_mot16.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "% One Nsight trace per backend; profiler event sums are not formal timing.",
        f"% Final solver source: {source_commit}",
        "\\begin{tabular}{lrrrr}", "\\toprule",
        "Backend & Kernels & GPU kernel sum (ms) & Sync APIs & Sync API host sum (ms) " + r"\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['backend']} & {row['kernel_launches']} & "
            f"{row['gpu_kernel_duration_sum_ms']:.3f} & {row['cuda_sync_api_calls']} & "
            f"{row['cuda_sync_api_host_duration_sum_ms']:.3f} " + r"\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (output / "nsys_mot16_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--drain", type=Path, required=True)
    parser.add_argument("--ott", type=Path, required=True)
    parser.add_argument("--pot", type=Path, required=True)
    args = parser.parse_args()
    rows = export({"drain": args.drain, "ott": args.ott, "pot": args.pot},
                  args.source_commit, args.output_dir)
    print(f"exported {len(rows)} Nsight rows")


if __name__ == "__main__":
    main()
