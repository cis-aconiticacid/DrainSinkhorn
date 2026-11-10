"""Summarize the one profiled_solve NVTX range in an Nsight SQLite export.

These numbers describe a diagnostic trace, not an unprofiled timing sample.
Kernel duration is the sum of recorded events and may include overlap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path


def analyze(path: Path) -> dict[str, object]:
    path = path.resolve(strict=True)
    with sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) as db:
        windows = db.execute(
            "SELECT start, end FROM NVTX_EVENTS "
            "WHERE text = ? AND end IS NOT NULL", ("profiled_solve",)
        ).fetchall()
        if len(windows) != 1:
            raise ValueError(f"expected one complete profiled_solve range, got {len(windows)}")
        start, end = windows[0]
        if end <= start:
            raise ValueError("profiled_solve range has nonpositive duration")

        runtime_where = "r.start >= ? AND r.end <= ?"
        runtime_count, runtime_ns = db.execute(
            "SELECT COUNT(*), COALESCE(SUM(r.end-r.start),0) "
            "FROM CUPTI_ACTIVITY_KIND_RUNTIME r WHERE " + runtime_where,
            (start, end),
        ).fetchone()
        sync_apis = [
            {"name": name, "calls": count, "host_duration_ns": duration}
            for name, count, duration in db.execute(
                "SELECT s.value, COUNT(*), SUM(r.end-r.start) "
                "FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                "JOIN StringIds s ON s.id = r.nameId "
                "WHERE " + runtime_where + " AND s.value LIKE '%Synchronize%' "
                "GROUP BY s.value ORDER BY s.value", (start, end)
            )
        ]
        kernel_count, kernel_ns = db.execute(
            "SELECT COUNT(*), COALESCE(SUM(k.end-k.start),0) "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "WHERE k.correlationId IN ("
            "SELECT r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
            "WHERE " + runtime_where + " AND r.correlationId IS NOT NULL)",
            (start, end),
        ).fetchone()
        window_kernel_count, window_kernel_ns = db.execute(
            "SELECT COUNT(*), COALESCE(SUM(end-start),0) "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ? AND end <= ?",
            (start, end),
        ).fetchone()
        kernel_breakdown = [
            {"name": name, "calls": count, "duration_sum_ns": duration}
            for name, count, duration in db.execute(
                "SELECT s.value, COUNT(*), SUM(k.end-k.start) "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                "JOIN StringIds s ON s.id = k.shortName "
                "WHERE k.start >= ? AND k.end <= ? "
                "GROUP BY s.value ORDER BY SUM(k.end-k.start) DESC",
                (start, end),
            )
        ]
        sync_count, sync_ns = db.execute(
            "SELECT COUNT(*), COALESCE(SUM(end-start),0) "
            "FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION "
            "WHERE start >= ? AND end <= ?", (start, end)
        ).fetchone()

    with path.open("rb") as stream:
        source_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()

    return {
        "schema": "drainsinkhorn_nsys_profiled_solve_v1",
        "source_sqlite": str(path),
        "source_sha256": source_sha256,
        "nvtx_range": "profiled_solve",
        "nvtx_start_ns": start,
        "nvtx_end_ns": end,
        "nvtx_duration_ns": end - start,
        "cuda_runtime_calls": runtime_count,
        "cuda_runtime_host_duration_sum_ns": runtime_ns,
        "kernel_launches_by_runtime_correlation": kernel_count,
        "gpu_kernel_duration_sum_ns": kernel_ns,
        "kernel_events_fully_in_nvtx": window_kernel_count,
        "window_gpu_kernel_duration_sum_ns": window_kernel_ns,
        "kernel_breakdown": kernel_breakdown,
        "cuda_sync_api_calls": sum(item["calls"] for item in sync_apis),
        "cuda_sync_api_host_duration_sum_ns": sum(item["host_duration_ns"] for item in sync_apis),
        "cuda_sync_api_breakdown": sync_apis,
        "cupti_synchronization_events": sync_count,
        "cupti_synchronization_duration_sum_ns": sync_ns,
        "caveat": (
            "One Nsight trace. Summed kernel/API/synchronization event durations are "
            "not elapsed GPU/CPU time and must not enter the unprofiled speed table."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(analyze(args.sqlite), indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
