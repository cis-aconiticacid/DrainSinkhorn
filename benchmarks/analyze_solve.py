"""Paired ratios with bootstrap intervals over the outer blocks of a bench_solve run (directory or tar.gz)."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any



def _reader(source: Path):
    if source.is_dir():
        def read(name: str) -> dict[str, Any]:
            return json.loads((source / name).read_text(encoding="utf-8"))
        return read, None
    archive = tarfile.open(source, "r:gz")
    names = {member.name.removeprefix("./"): member for member in archive.getmembers()}
    if "status.json" not in names:
        status_paths = [
            name for name, member in names.items()
            if not member.isdir() and name.endswith("/status.json")
        ]
        if len(status_paths) == 1:
            prefix = status_paths[0][:-len("status.json")]
            root_directory = prefix.rstrip("/")
            if all(name == root_directory or name.startswith(prefix) for name in names):
                names = {
                    name[len(prefix):]: member
                    for name, member in names.items()
                    if name.startswith(prefix)
                }
        if "status.json" not in names:
            archive.close()
            raise ValueError(
                "campaign archive must contain status.json at its root or under one common top-level directory"
            )
    def read(name: str) -> dict[str, Any]:
        member = names[name]
        stream = archive.extractfile(member)
        if stream is None:
            raise ValueError(f"not a regular archive member: {name}")
        return json.load(stream)
    return read, archive


def _percentile(ordered: list[float], q: float) -> float:
    position = (len(ordered) - 1) * q
    lower = int(position)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (position - lower)


def _interval(values: list[float], *, seed: int, draws: int) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    estimates = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(draws))
    return [_percentile(estimates, 0.025), _percentile(estimates, 0.975)]


def analyze(source: Path, *, reference: str = "drainsinkhorn_after", seed: int = 20260922, draws: int = 10000) -> dict[str, Any]:
    read, archive = _reader(source)
    try:
        status = read("status.json")
        if status["status"] != "complete" or status.get("arms_failed", 0):
            raise ValueError("campaign is not complete without failures")
        if len(status["results"]) != status["trials_total"]:
            raise ValueError("campaign trial count does not match status")
        blocks: dict[tuple[str, int], dict[int, dict[str, dict[str, Any]]]] = defaultdict(dict)
        expected_backends: set[str] | None = None
        for trial in status["results"]:
            task, gpu_count, repeat_index = trial["task"], int(trial["gpu_count"]), int(trial["repeat_index"])
            arms = trial["arms"]
            backend_ids = {arm["backend"] for arm in arms}
            if len(backend_ids) != len(arms):
                raise ValueError(f"duplicate backend in {trial['id']}")
            if backend_ids != set(trial["backend_order"]):
                raise ValueError(f"missing arm in {trial['id']}: {set(trial['backend_order']) - backend_ids}")
            if expected_backends is None:
                expected_backends = backend_ids
            if backend_ids != expected_backends:
                raise ValueError(f"missing arm in {trial['id']}: {expected_backends - backend_ids}")
            records = {}
            for arm in arms:
                if arm["returncode"] != 0:
                    raise ValueError(f"failed arm: {trial['id']} / {arm['backend']}")
                records[arm["backend"]] = read(f"{trial['id']}/{arm['backend']}/result.json")
            key = (task, gpu_count)
            if repeat_index in blocks[key]:
                raise ValueError(f"duplicate paired block: {key} / {repeat_index}")
            blocks[key][repeat_index] = records
        if not expected_backends or reference not in expected_backends:
            raise ValueError(f"reference backend {reference} is absent")
        output: dict[str, Any] = {
            "schema": "drainsinkhorn_paired_campaign_analysis_v1",
            "source": str(source), "reference": reference,
            "bootstrap": {"unit": "outer paired block", "draws": draws, "seed": seed, "confidence": 0.95},
            "timing": {"seconds": "wall solve plus public consumer and quality gate; median per process, then median across outer blocks",
                       "gpu_ms": "CUDA events bracket solver API and public consumer; host stalls between events can contribute, and these are not kernel-only timings"},
            "cells": {},
        }
        for (task, gpu_count), by_repeat in sorted(blocks.items()):
            ordered = [by_repeat[index] for index in sorted(by_repeat)]
            if len(ordered) != status.get("outer_repeat", len(ordered)):
                raise ValueError(f"incomplete outer blocks for {task} g{gpu_count}")
            if status.get("outer_repeat") is not None and set(by_repeat) != set(range(status["outer_repeat"])):
                raise ValueError(f"outer block indices are incomplete for {task} g{gpu_count}")
            if set.intersection(*(set(block) for block in ordered)) != expected_backends:
                raise ValueError(f"incomplete backend set for {task} g{gpu_count}")
            cell: dict[str, Any] = {"outer_blocks": len(ordered), "backends": {}}
            medians: dict[str, list[float]] = {}
            solve_gpu_medians: dict[str, list[float | None]] = {}
            for backend in sorted(expected_backends):
                records = [block[backend] for block in ordered]
                medians[backend] = [float(record["median_makespan_seconds"]) for record in records]
                solve_gpu_medians[backend] = []
                qualities = [rank["samples"][0]["quality"] for rank in records[0]["ranks"]]
                all_qualities = [rank["samples"][0]["quality"] for record in records for rank in record["ranks"]]
                all_sample_qualities = [
                    sample["quality"]
                    for record in records for rank in record["ranks"]
                    for sample in rank["samples"]
                ]
                eligible = all(
                    quality.get("quality_pass", True)
                    and quality.get(
                        "strict_quality_pass",
                        quality["maximum_marginal_l1"] <= 2e-3,
                    )
                    for quality in all_sample_qualities
                )
                counts = [q.get("n_instances") for q in qualities]
                converged = [q.get("n_converged_internal") for q in qualities]
                at_cap = [q.get("n_at_cap") for q in qualities]
                instance_maxima = [
                    max(row, column)
                    for quality in qualities
                    for row, column in zip(
                        quality.get("instances", {}).get("row_l1", []),
                        quality.get("instances", {}).get("column_l1", []),
                    )
                ]
                instance_maxima.sort()
                quantiles = (
                    {name: _percentile(instance_maxima, q) for name, q in
                     (("p50", 0.5), ("p90", 0.9), ("p95", 0.95), ("p99", 0.99), ("max", 1.0))}
                    if instance_maxima else qualities[0].get("maximum_l1_quantiles")
                )
                first_record = records[0]
                first_metadata = first_record["ranks"][0]["samples"][0].get("result_metadata", {})
                gpu_solve = [rank.get("median_solve_gpu_ms") for record in records for rank in record["ranks"]]
                gpu_consumer = [rank.get("median_consumer_gpu_ms") for record in records for rank in record["ranks"]]
                solve_gpu_medians[backend] = [
                    statistics.median(
                        float(rank["median_solve_gpu_ms"])
                        for rank in record["ranks"]
                    )
                    if all(rank.get("median_solve_gpu_ms") is not None for rank in record["ranks"])
                    else None
                    for record in records
                ]
                cell["backends"][backend] = {
                    "median_seconds": statistics.median(medians[backend]),
                    "outer_block_seconds": medians[backend],
                    "solve_gpu_ms": statistics.median(gpu_solve) if all(v is not None for v in gpu_solve) else None,
                    "outer_block_solve_gpu_ms": solve_gpu_medians[backend],
                    "consumer_gpu_ms": statistics.median(gpu_consumer) if all(v is not None for v in gpu_consumer) else None,
                    "n_instances": sum(counts) if all(v is not None for v in counts) else None,
                    "converged_internal_fraction": sum(converged) / sum(counts) if all(v is not None for v in counts + converged) else None,
                    "n_at_cap": sum(at_cap) if all(v is not None for v in at_cap) else None,
                    "maximum_l1_quantiles": quantiles,
                    "maximum_marginal_l1": max(q["maximum_marginal_l1"] for q in all_qualities),
                    "strict_quality_eligible": eligible,
                    "route": first_metadata.get("backend"),
                    "resident_mode": first_metadata.get("resident_mode"),
                    "static_steps": first_metadata.get("static_steps"),
                    "backend_source_commit": first_record["ranks"][0].get("backend_source", {}).get("git_commit") if first_record["ranks"][0].get("backend_source") else None,
                }
            ratios = {}
            reference_values = medians[reference]
            for backend in sorted(expected_backends - {reference}):
                if not (cell["backends"][reference]["strict_quality_eligible"]
                        and cell["backends"][backend]["strict_quality_eligible"]):
                    ratios[backend] = {
                        "paired_median": None,
                        "paired_bootstrap_95": None,
                        "ratio_of_arm_medians": None,
                        "eligible": False,
                    }
                    continue
                paired = [base / ref for base, ref in zip(medians[backend], reference_values)]
                ratios[backend] = {
                    "paired_median": statistics.median(paired),
                    "paired_bootstrap_95": _interval(paired, seed=seed, draws=draws),
                    "ratio_of_arm_medians": statistics.median(medians[backend]) / statistics.median(reference_values),
                    "eligible": True,
                }
            cell["ratios_to_reference"] = ratios
            solve_gpu_ratios = {}
            reference_gpu_values = solve_gpu_medians[reference]
            for backend in sorted(expected_backends - {reference}):
                base_values = solve_gpu_medians[backend]
                missing_gpu = any(
                    value is None for value in [*reference_gpu_values, *base_values]
                )
                quality_ok = (
                    cell["backends"][reference]["strict_quality_eligible"]
                    and cell["backends"][backend]["strict_quality_eligible"]
                )
                if not quality_ok or missing_gpu:
                    solve_gpu_ratios[backend] = {
                        "paired_median": None,
                        "paired_bootstrap_95": None,
                        "ratio_of_arm_medians": None,
                        "eligible": False,
                        "reason": "missing solve_gpu_ms" if missing_gpu else "quality_gate",
                    }
                    continue
                paired_gpu = [
                    float(base) / float(ref)
                    for base, ref in zip(base_values, reference_gpu_values, strict=True)
                ]
                solve_gpu_ratios[backend] = {
                    "paired_median": statistics.median(paired_gpu),
                    "paired_bootstrap_95": _interval(paired_gpu, seed=seed, draws=draws),
                    "ratio_of_arm_medians": statistics.median(base_values) / statistics.median(reference_gpu_values),
                    "eligible": True,
                    "reason": None,
                }
            cell["solve_gpu_ms_ratios_to_reference"] = solve_gpu_ratios
            output["cells"][f"{task}__g{gpu_count}"] = cell
        return output
    finally:
        if archive is not None:
            archive.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--reference", default="drainsinkhorn_after")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    parser.add_argument("--seed", type=int, default=20260922)
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    output = analyze(args.source, reference=args.reference, seed=args.seed, draws=args.draws)
    json_path = args.json_out or args.source.with_suffix(".paired_analysis.json")
    markdown_path = args.markdown_out or args.source.with_suffix(".paired_analysis.md")
    json_path.write_text(json.dumps(output, indent=2, sort_keys=True), encoding="utf-8")
    lines = [f"# Campaign analysis: {args.source.name}", "", "| Task | GPU | Backend | Median ms | Paired ratio | 95% bootstrap |", "|---|---:|---|---:|---:|---|"]
    for key, cell in output["cells"].items():
        task, count = key.rsplit("__g", 1)
        for backend, record in cell["backends"].items():
            ratio = cell["ratios_to_reference"].get(backend)
            interval = ratio["paired_bootstrap_95"] if ratio else None
            ratio_text = (
                f"{ratio['paired_median']:.3f}x" if ratio and ratio["eligible"]
                else "ineligible" if ratio or not record["strict_quality_eligible"]
                else "1.000x"
            )
            lines.append(f"| {task} | {count} | {backend} | {record['median_seconds'] * 1000:.3f} | {ratio_text} | {interval if interval else 'null'} |")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json_path, markdown_path)


if __name__ == "__main__":
    main()
