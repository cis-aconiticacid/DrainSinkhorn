"""Turn complete four-backend A3/A9/A11 trial trees into figure CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def _write(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("no rows to write")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read_trial(root: Path, task: str, backend: str, block: int) -> tuple[float, float, list[int], float | str]:
    path = root / f"{task}__g1__repeat-{block:02d}" / backend / "result.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    ranks = record["ranks"]
    if len(ranks) != 1:
        raise ValueError(f"{path}: expected single-GPU trial")
    if any(sample["quality"].get("quality_pass") is False for sample in ranks[0]["samples"]):
        raise ValueError(f"{path}: diagnostic quality gate failed")
    qualities = [sample["quality"]["maximum_marginal_l1"] for sample in ranks[0]["samples"]]
    instances = ranks[0]["samples"][0]["quality"].get("instances") or {}
    iterations = [int(value) for value in instances.get("iterations", [])]
    rows = instances.get("row_l1", [])
    columns = instances.get("column_l1", [])
    public_tau_fraction = (sum(max(float(row), float(column)) <= 1e-4
                               for row, column in zip(rows, columns)) / len(iterations)
                           if iterations and len(rows) == len(iterations) and len(columns) == len(iterations) else "")
    return float(record["median_makespan_seconds"]), max(map(float, qualities)), iterations, public_tau_fraction


def summarize_precision(inputs: list[Path], output_csv: Path) -> None:
    """Keep plan, cost, reference convergence, and marginal gates separate."""
    rows = []
    for source in inputs:
        with source.open(newline="", encoding="utf-8") as handle:
            samples = list(csv.DictReader(handle))
        if not samples:
            raise ValueError(f"{source}: empty precision sample")
        plans = [float(item["plan_relative_l1_to_reference"]) for item in samples]
        costs = [float(item["transport_cost_relative_error"]) for item in samples]
        residuals = [max(float(item["reference_row_l1"]), float(item["reference_column_l1"]))
                     for item in samples]
        comparison = [max(float(item["comparison_row_l1"]), float(item["comparison_column_l1"]))
                      for item in samples]
        if not all(map(math.isfinite, plans + costs + residuals + comparison)):
            raise ValueError(f"{source}: missing or nonfinite precision value")
        rows.append({"source_csv": source.name, "samples": len(samples),
                     "reference_strict_converged": sum(item["reference_converged"] == "True" for item in samples),
                     "reference_operational_1e-6_pass": sum(value <= 1e-6 for value in residuals),
                     "reference_maximum_l1": max(residuals),
                     "comparison_common_gate_pass": sum(value <= 0.002 for value in comparison),
                     "maximum_plan_relative_l1": max(plans),
                     "median_plan_relative_l1": statistics.median(plans),
                     "maximum_cost_relative_error": max(costs),
                     "median_cost_relative_error": statistics.median(costs),
                     "maximum_absolute_cost_gap": max(abs(float(item["transport_cost_gap"])) for item in samples)})
    _write(output_csv, rows)


def summarize_cap_diagnostic(input_json: Path, output_csv: Path) -> None:
    """Export the single-sample quality scan without turning its time into a result."""
    record = json.loads(input_json.read_text(encoding="utf-8"))
    rows = [{"task": item["task"].rsplit("__cap", 1)[0],
             "backend": item["backend"], "cap": item["cap"],
             "maximum_l1": item["max_l1"], "strict_gate": item["strict_gate"],
             "eligible": item["eligible"], "instances": item["instances"],
             "at_cap": item["at_cap"],
             "at_cap_above_internal_tau_in_public_consumer":
                 item["at_cap_above_internal_tau_in_public_consumer"],
             "source_result": item["source_result"]} for item in record["rows"]]
    _write(output_csv, rows)


def summarize_cap_target(inputs: list[Path], index: int, output_csv: Path) -> None:
    """Compare one fixed original instance across probe caps and one FP64 definition."""
    rows = []
    for source in inputs:
        metadata = json.loads(source.with_suffix(".meta.json").read_text(encoding="utf-8"))
        with source.open(newline="", encoding="utf-8") as handle:
            matches = [row for row in csv.DictReader(handle) if int(row["index"]) == index]
        if len(matches) != 1:
            raise ValueError(f"{source}: expected exactly one row for original index {index}")
        sample = matches[0]
        rows.append({"index": index, "cap": int(metadata["drain"]["max_iterations"]),
                     "epsilon": metadata["epsilon"], "source_commit": metadata["drain"]["source_commit"],
                     "reference_converged": sample["reference_converged"],
                     "reference_iterations": sample["reference_iterations"],
                     "reference_transport_cost": sample["reference_transport_cost"],
                     "drain_iterations": sample["drain_iterations"],
                     "comparison_maximum_l1": max(float(sample["comparison_row_l1"]),
                                                  float(sample["comparison_column_l1"])),
                     "plan_relative_l1_to_reference": sample["plan_relative_l1_to_reference"],
                     "transport_cost_gap": sample["transport_cost_gap"],
                     "transport_cost_relative_error": sample["transport_cost_relative_error"],
                     "source_csv": source.name})
    if len({(row["epsilon"], row["source_commit"], row["reference_transport_cost"])
            for row in rows}) != 1:
        raise ValueError("target cap probes must use the same epsilon, source, and reference cost")
    _write(output_csv, sorted(rows, key=lambda row: row["cap"]))


def summarize(mode: str, root: Path, manifest_path: Path, output_csv: Path,
              assignment_path: Path | None = None, artifact_root: Path | None = None,
              allow_partial: bool = False) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    blocks = int(manifest["repeat"])
    backend_ids = [item["id"] for item in manifest["backends"]]
    block_rows = []
    failed_rows = []
    assignment = None
    if mode == "regroup":
        if assignment_path is None:
            raise ValueError("regroup requires assignment JSON")
        assignment = json.loads(assignment_path.read_text(encoding="utf-8"))
        depth_ranges = {(item["strategy"], int(item["batch"])): max(item["depths"]) - min(item["depths"])
                        for item in assignment["assignments"]}
    for task in manifest["tasks"]:
        task_id = task["id"]
        for backend in backend_ids:
            for block in range(blocks):
                try:
                    ms, maximum_l1, iterations, public_tau_fraction = _read_trial(root, task_id, backend, block)
                except (FileNotFoundError, ValueError, KeyError, IndexError) as error:
                    if not allow_partial:
                        raise
                    failed_rows.append({"task": task_id, "backend": backend,
                                        "block": block, "error": str(error)})
                    continue
                row = {"task": task_id, "backend": backend, "block": block,
                       "median_ms": ms * 1000, "maximum_l1": maximum_l1,
                       "public_1e-4_pass_fraction": public_tau_fraction,
                       "median_iterations": statistics.median(iterations) if iterations else "",
                       "maximum_iterations": max(iterations) if iterations else "",
                       "capped_instances": sum(value == int(task["config"]["max_iterations"]) for value in iterations)
                       if iterations and "config" in task and "max_iterations" in task["config"] else "",
                       "instances_logged": len(iterations)}
                if mode == "regroup":
                    stem, strategy, group = task_id.rsplit("__", 2)
                    del stem
                    row.update(strategy=strategy, group=int(group),
                               depth_range=depth_ranges[(strategy, int(group))])
                elif mode == "cap":
                    stem, cap = task_id.rsplit("__cap", 1)
                    strict_gate = float(task["config"]["strict_quality_tolerance"])
                    row.update(task=stem, cap=int(cap),
                               strict_gate=strict_gate, eligible=maximum_l1 <= strict_gate)
                elif mode == "scope":
                    provenance_path = Path(task["config"]["artifact"])
                    if artifact_root is not None:
                        provenance_path = artifact_root / provenance_path.name
                    import numpy as np
                    with np.load(provenance_path, allow_pickle=False) as loaded:
                        provenance = json.loads(str(loaded["provenance_json"].item()))
                    row.update(batch=provenance["batch"], n=provenance["n"], m=provenance["m"],
                               dimension=provenance["dimension"],
                               strict_gate=float(task["config"]["quality_tolerance"]))
                block_rows.append(row)
    if block_rows:
        _write(output_csv.with_suffix(".blocks.csv"), block_rows)
    if failed_rows:
        _write(output_csv.with_suffix(".failures.csv"), failed_rows)
        return
    if mode == "regroup":
        grouped: dict[tuple, list[dict]] = defaultdict(list)
        for row in block_rows:
            grouped[(row["strategy"], row["group"], row["backend"])].append(row)
        rows = [{"strategy": key[0], "group": key[1], "backend": key[2],
                 "depth_range": values[0]["depth_range"],
                 "median_ms": statistics.median(item["median_ms"] for item in values)}
                for key, values in sorted(grouped.items())]
        totals: dict[tuple, float] = defaultdict(float)
        for row in block_rows:
            totals[(row["strategy"], row["backend"], row["block"])] += row["median_ms"]
        total_rows = [{"strategy": key[0], "backend": key[1], "block": key[2], "total_ms": value}
                      for key, value in sorted(totals.items())]
        _write(output_csv.with_suffix(".totals.csv"), total_rows)
        paired_totals = []
        for row in total_rows:
            reference = totals[("homogeneous", row["backend"], row["block"])]
            paired_totals.append({**row, "homogeneous_total_ms": reference,
                                  "homogeneous_over_strategy": reference / row["total_ms"]})
        _write(output_csv.with_suffix(".paired_totals.csv"), paired_totals)
        by_strategy: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in paired_totals:
            by_strategy[(row["strategy"], row["backend"])].append(row)
        _write(output_csv.with_suffix(".strategy.csv"), [
            {"strategy": strategy, "backend": backend, "blocks": len(values),
             "median_total_ms": statistics.median(item["total_ms"] for item in values),
             "median_homogeneous_over_strategy": statistics.median(
                 item["homogeneous_over_strategy"] for item in values)}
            for (strategy, backend), values in sorted(by_strategy.items())])
        if {"resident_active", "resident_static_checked"} <= set(backend_ids):
            backend_pairs = []
            for strategy in ("homogeneous", "heterogeneous", "random"):
                for block in range(blocks):
                    active = totals[(strategy, "resident_active", block)]
                    static = totals[(strategy, "resident_static_checked", block)]
                    pot = totals.get((strategy, "pot_native", block))
                    backend_pairs.append({"strategy": strategy, "block": block,
                                          "active_total_ms": active, "static_total_ms": static,
                                          "static_over_active": static / active,
                                          "pot_total_ms": pot if pot is not None else "",
                                          "pot_over_active": pot / active if pot is not None else ""})
            _write(output_csv.with_suffix(".backend_pairs.csv"), backend_pairs)
            _write(output_csv.with_suffix(".strategy_pairs.csv"), [
                {"strategy": strategy, "blocks": blocks,
                 "median_static_over_active": statistics.median(
                     row["static_over_active"] for row in backend_pairs if row["strategy"] == strategy),
                 "median_pot_over_active": (statistics.median(
                     row["pot_over_active"] for row in backend_pairs if row["strategy"] == strategy)
                     if "pot_native" in backend_ids else "")}
                for strategy in ("homogeneous", "heterogeneous", "random")])
    elif mode == "cap":
        grouped = defaultdict(list)
        for row in block_rows:
            grouped[(row["task"], row["backend"], row["cap"])].append(row)
        rows = [{"task": key[0], "backend": key[1], "cap": key[2],
                 "median_ms": statistics.median(item["median_ms"] for item in values),
                 "maximum_l1": max(item["maximum_l1"] for item in values),
                 "median_iterations": (statistics.median(item["median_iterations"] for item in values)
                                       if values[0]["instances_logged"] else ""),
                 "median_public_1e-4_pass_fraction": (statistics.median(
                     item["public_1e-4_pass_fraction"] for item in values)
                     if values[0]["public_1e-4_pass_fraction"] != "" else ""),
                 "capped_instances": max(item["capped_instances"] for item in values)
                 if values[0]["instances_logged"] else "",
                 "strict_gate": values[0]["strict_gate"],
                 "eligible": all(item["eligible"] for item in values),
                 "strict_pass_all_blocks": all(item["eligible"] for item in values)}
                for key, values in sorted(grouped.items())]
        paired = defaultdict(dict)
        for row in block_rows:
            paired[(row["task"], row["cap"], row["block"])][row["backend"]] = row
        paired_blocks = []
        for (task_id, cap, block), backends in sorted(paired.items()):
            drain, pot = backends["drainsinkhorn_after"], backends["pot_native"]
            eligible = bool(drain["eligible"] and pot["eligible"])
            paired_blocks.append({"task": task_id, "cap": cap, "block": block,
                                  "strict_gate": drain["strict_gate"], "eligible": eligible,
                                  "pot_over_drain": pot["median_ms"] / drain["median_ms"] if eligible else ""})
        _write(output_csv.with_suffix(".paired_blocks.csv"), paired_blocks)
        by_pair = defaultdict(list)
        for row in paired_blocks:
            by_pair[(row["task"], row["cap"])].append(row)
        _write(output_csv.with_suffix(".paired.csv"), [
            {"task": task_id, "cap": cap, "strict_gate": values[0]["strict_gate"],
             "eligible": all(item["eligible"] for item in values),
             "pot_over_drain": (statistics.median(float(item["pot_over_drain"]) for item in values)
                                if all(item["eligible"] for item in values) else "")}
            for (task_id, cap), values in sorted(by_pair.items())])
    elif mode == "scope":
        grouped = defaultdict(dict)
        for row in block_rows:
            grouped[(row["task"], row["block"])][row["backend"]] = row
        pairs = []
        for (task_id, block), backends in sorted(grouped.items()):
            drain, pot = backends["drainsinkhorn_after"], backends["pot_native"]
            strict_gate = drain["strict_gate"]
            eligible = max(pot["maximum_l1"], drain["maximum_l1"]) <= strict_gate
            pairs.append({"task": task_id, "block": block, "batch": drain["batch"], "n": drain["n"],
                          "m": drain["m"], "dimension": drain["dimension"],
                          "strict_gate": strict_gate, "eligible": eligible,
                          "pot_over_drain": pot["median_ms"] / drain["median_ms"] if eligible else ""})
        _write(output_csv.with_suffix(".paired_blocks.csv"), pairs)
        by_task = defaultdict(list)
        for row in pairs:
            by_task[row["task"]].append(row)
        rows = [{"task": task_id, "batch": values[0]["batch"], "n": values[0]["n"],
                 "m": values[0]["m"], "dimension": values[0]["dimension"],
                 "median_iterations": (statistics.median(
                     item["median_iterations"] for item in block_rows
                     if item["task"] == task_id and item["backend"] == "drainsinkhorn_after")
                     if any(item["instances_logged"] for item in block_rows
                            if item["task"] == task_id and item["backend"] == "drainsinkhorn_after") else ""),
                 "maximum_iterations": (max(
                     item["maximum_iterations"] for item in block_rows
                     if item["task"] == task_id and item["backend"] == "drainsinkhorn_after")
                     if any(item["instances_logged"] for item in block_rows
                            if item["task"] == task_id and item["backend"] == "drainsinkhorn_after") else ""),
                 "strict_gate": values[0]["strict_gate"],
                 "eligible": all(item["eligible"] for item in values),
                 "pot_over_drain": (statistics.median(float(item["pot_over_drain"]) for item in values)
                                    if all(item["eligible"] for item in values) else ""),
                 "strict_pass_all_blocks": all(item["eligible"] for item in values)}
                for task_id, values in sorted(by_task.items())]
    else:
        raise ValueError(mode)
    _write(output_csv, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("regroup", "cap", "scope", "precision", "cap_diagnostic", "cap_target"))
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--input-csv", type=Path, action="append")
    parser.add_argument("--input-json", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--assignment", type=Path)
    parser.add_argument("--artifact-root", type=Path,
                        help="local directory containing scope artifacts when original manifest uses host paths")
    parser.add_argument("--allow-partial", action="store_true",
                        help="keep successful block rows and list failed/missing arms; withhold paired summary")
    args = parser.parse_args()
    if args.mode == "precision":
        if not args.input_csv:
            parser.error("precision requires at least one --input-csv")
        summarize_precision(args.input_csv, args.output_csv)
    elif args.mode == "cap_diagnostic":
        if args.input_json is None:
            parser.error("cap_diagnostic requires --input-json")
        summarize_cap_diagnostic(args.input_json, args.output_csv)
    elif args.mode == "cap_target":
        if not args.input_csv or args.index is None:
            parser.error("cap_target requires --input-csv and --index")
        summarize_cap_target(args.input_csv, args.index, args.output_csv)
    else:
        if args.results_root is None or args.manifest is None:
            parser.error(f"{args.mode} requires --results-root and --manifest")
        summarize(args.mode, args.results_root, args.manifest, args.output_csv,
                  args.assignment, args.artifact_root, args.allow_partial)


if __name__ == "__main__":
    main()
