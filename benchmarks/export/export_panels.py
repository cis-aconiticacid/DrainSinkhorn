"""Render evidence-bound panels for the frozen 2026-09-24 campaign.

These panels intentionally label the measured controls, which differ in places
from captions in the unedited manuscript draft.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TASK_NAMES = {
    "domdec_tile04__g1": "DD04",
    "domdec_tile08__g1": "DD08",
    "domdec_tile16__g1": "DD16",
    "mot17_bucket016__g1": "MOT16",
    "mot17_bucket032__g1": "MOT32",
    "mot17_bucket064__g1": "MOT64",
    "mot17_window_b64_n1024__g1": "MOT-win",
}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def setup() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "final-20260924",
        }
    )


def save_svg(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, metadata={"Date": "2026-09-24"})


def c3_panels(evidence: Path, output: Path) -> None:
    data = json.loads((evidence / "c3" / "analysis.json").read_text(encoding="utf-8"))
    rows = []
    for task, cell in data["cells"].items():
        assert cell["outer_blocks"] == 10
        for arm in ("resident_active", "resident_static_checked", "resident_static_fixed", "geometry_active"):
            stats = cell["backends"][arm]
            ratio = cell["ratios_to_reference"].get(arm, {})
            lo, hi = ratio.get("paired_bootstrap_95") or (1.0, 1.0)
            rows.append(
                {
                    "task": TASK_NAMES[task],
                    "arm": arm,
                    "median_wall_ms": stats["median_seconds"] * 1000,
                    "paired_arm_over_active": ratio.get("paired_median", 1.0),
                    "ci_low": lo,
                    "ci_high": hi,
                    "quality_max_l1": stats["maximum_marginal_l1"],
                }
            )
    write_csv(output / "figure_3ab_mechanism.csv", rows)
    task_order = ["DD04", "DD08", "MOT16", "MOT32", "MOT64"]
    colors = {"resident_static_checked": "#c77916", "resident_static_fixed": "#446caa"}
    fig, ax = plt.subplots(figsize=(7.1, 3.0), layout="constrained")
    x = np.arange(len(task_order))
    for offset, arm, label in [(-0.18, "resident_static_checked", "static checked"), (0.18, "resident_static_fixed", "static fixed")]:
        selected = [next(r for r in rows if r["task"] == task and r["arm"] == arm) for task in task_order]
        y = np.array([r["paired_arm_over_active"] for r in selected])
        lower = y - np.array([r["ci_low"] for r in selected])
        upper = np.array([r["ci_high"] for r in selected]) - y
        ax.errorbar(x + offset, y, yerr=[lower, upper], fmt="o", markersize=5, color=colors[arm], ecolor=colors[arm], capsize=2, linewidth=1, label=label)
    ax.axhline(1, color="black", linewidth=0.8)
    ax.set_xticks(x, task_order)
    ax.set_ylabel("paired wall / resident active")
    ax.set_ylim(0.95, 1.7)
    ax.legend(frameon=False, ncol=2)
    save_svg(fig, output / "figure_3a_resident_controls.svg")
    plt.close(fig)

    selected = [next(r for r in rows if r["task"] == task and r["arm"] == "geometry_active") for task in task_order]
    y = np.array([r["paired_arm_over_active"] for r in selected])
    fig, ax = plt.subplots(figsize=(6.3, 3.0), layout="constrained")
    ax.bar(task_order, y, color="#447a75")
    ax.set_yscale("log")
    ax.set_ylabel("geometry active / resident active wall")
    ax.set_ylim(1, 100)
    for index, value in enumerate(y):
        ax.text(index, value * 1.07, f"{value:.1f}×", ha="center", fontsize=8)
    save_svg(fig, output / "figure_3b_route_comparison.svg")
    plt.close(fig)


def c5_panel(evidence: Path, output: Path) -> None:
    cases = [
        ("DD04 B32", "domdec_tile04", "dd04_b32.assignment.json"),
        ("MOT16 B32", "mot17_bucket016", "mot16_b32.assignment.json"),
        ("MOT32 B32", "mot17_bucket032", "mot32_b32.assignment.json"),
        ("MOT16 B1024", "mot17_bucket016_b1024", "mot16_b1024.assignment.json"),
    ]
    rows = []
    for label, directory, assignment_file in cases:
        assignment = json.loads((evidence / "c5" / "assignments" / assignment_file).read_text(encoding="utf-8"))
        with (evidence / "c5" / directory / "regroup.strategy_pairs.csv").open(newline="", encoding="utf-8") as handle:
            for source in csv.DictReader(handle):
                assert int(source["blocks"]) == 10
                groups = [group for group in assignment["assignments"] if group["strategy"] == source["strategy"]]
                assert groups and all(len(group["depths"]) == assignment["group_size"] for group in groups)
                fixed_work = sum(len(group["depths"]) * max(group["depths"]) for group in groups)
                useful_work = sum(sum(group["depths"]) for group in groups)
                rows.append(
                    {
                        "case": label,
                        "strategy": source["strategy"],
                        "rwork_fixed_over_useful": fixed_work / useful_work,
                        "paired_static_over_active": float(source["median_static_over_active"]),
                        "paired_pot_over_active": float(source["median_pot_over_active"]),
                    }
                )
    write_csv(output / "figure_3c_regroup.csv", rows)
    fig, ax = plt.subplots(figsize=(6.5, 3.3), layout="constrained")
    for label, _, _ in cases:
        selected = sorted((r for r in rows if r["case"] == label), key=lambda r: r["rwork_fixed_over_useful"])
        ax.plot(
            [r["rwork_fixed_over_useful"] for r in selected],
            [r["paired_static_over_active"] for r in selected],
            marker="o",
            markersize=5,
            linewidth=1.3,
            label=label,
        )
    ax.axhline(1, color="black", linewidth=0.8)
    ax.set_xlabel("$R_{work}$ = fixed / useful instance-updates")
    ax.set_ylabel("paired total static / active")
    ax.set_xlim(1, 3.9)
    ax.set_ylim(0.95, 1.27)
    ax.legend(frameon=False, ncol=2)
    save_svg(fig, output / "figure_3c_regroup.svg")
    plt.close(fig)


def c1_intervals(evidence: Path, output: Path) -> None:
    data = json.loads((evidence / "c1" / "table" / "external_paired_analysis.json").read_text(encoding="utf-8"))
    rows = []
    for task, cell in data["cells"].items():
        stats = cell["backends"]["drainsinkhorn_after"]
        rows.append(
            {
                "task": TASK_NAMES[task],
                "median_wall_ms": stats["median_seconds"] * 1000,
                "median_solve_gpu_interval_ms": stats["solve_gpu_ms"],
                "median_consumer_gpu_interval_ms": stats["consumer_gpu_ms"],
                "quality_max_l1": stats["maximum_marginal_l1"],
            }
        )
    write_csv(output / "figure_4b_timing_intervals.csv", rows)
    fig, ax = plt.subplots(figsize=(7.4, 3.3), layout="constrained")
    x = np.arange(len(rows))
    width = 0.26
    for offset, column, label, color in [
        (-width, "median_wall_ms", "wall", "#3b77a0"),
        (0, "median_solve_gpu_interval_ms", "GPU solve interval", "#c77916"),
        (width, "median_consumer_gpu_interval_ms", "GPU consumer interval", "#7a8f3d"),
    ]:
        ax.bar(x + offset, [row[column] for row in rows], width, label=label, color=color)
    ax.set_yscale("log")
    ax.set_xticks(x, [row["task"] for row in rows], rotation=25, ha="right")
    ax.set_ylabel("median interval (ms, log scale)")
    ax.legend(frameon=False, ncol=3)
    save_svg(fig, output / "figure_4b_timing_intervals.svg")
    plt.close(fig)


def depth_panel(assignment_path: Path, observations_path: Path, output: Path) -> None:
    assignment = json.loads(assignment_path.read_text(encoding="utf-8"))
    with observations_path.open(newline="", encoding="utf-8") as handle:
        observations = {int(row["index"]): int(row["iterations"]) for row in csv.DictReader(handle)}
    assert len(observations) >= 3072
    assert all(observations[index] == depth for group in assignment["assignments"] for index, depth in zip(group["indices"], group["depths"], strict=True))
    group = next(group for group in assignment["assignments"] if group["strategy"] == "heterogeneous" and group["batch"] == 0)
    assert len(group["depths"]) == 1024
    rows = [{"instance_index": index, "observed_first_passage_iterations": depth} for index, depth in zip(group["indices"], group["depths"], strict=True)]
    write_csv(output / "figure_1c_depths.csv", rows)
    depths = np.array(group["depths"])
    fig, ax = plt.subplots(figsize=(4.6, 3.2), layout="constrained")
    ax.hist(depths, bins=np.arange(0, 526, 25), color="#447a75", edgecolor="white", linewidth=0.5)
    ax.axvline(np.median(depths), color="#c77916", linestyle="--", linewidth=1.4, label=f"median {np.median(depths):.0f}")
    ax.set_xlim(0, 500)
    ax.set_xlabel("observed first-passage iterations")
    ax.set_ylabel("instances")
    ax.legend(frameon=False)
    save_svg(fig, output / "figure_1c_depths.svg")
    plt.close(fig)
    metadata = {
        "contract": "pilot observations used for final C5 B1024 regroup assignment; not a final C1 per-instance depth trace",
        "assignment_sha256": hashlib.sha256(assignment_path.read_bytes()).hexdigest(),
        "observations_sha256": hashlib.sha256(observations_path.read_bytes()).hexdigest(),
        "strategy": "heterogeneous",
        "batch": 0,
        "instances": len(rows),
        "minimum": int(depths.min()),
        "median": float(np.median(depths)),
        "maximum": int(depths.max()),
    }
    (output / "figure_1c_depths_provenance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assignment", type=Path)
    parser.add_argument("--observations", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    setup()
    c3_panels(args.evidence, args.output)
    c5_panel(args.evidence, args.output)
    c1_intervals(args.evidence, args.output)
    if args.assignment or args.observations:
        assert args.assignment is not None and args.observations is not None
        depth_panel(args.assignment, args.observations, args.output)


if __name__ == "__main__":
    main()
