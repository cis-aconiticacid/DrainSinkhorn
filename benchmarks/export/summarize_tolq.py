"""Summarize the tolerance and check-interval sweeps (scheduler results) into one CSV.

For every job directory (T_<task>_tol<tau> or Q_<task>_q<q>) and arm: median wall time per call over the
outer repeats, the paired ratio to DrainSinkhorn per repeat (median and range), and, from the first timed
sample of the first repeat (outputs are identical across samples), the share of instances whose two-sided
FP32 residual is within the requested tolerance, the median and maximum residual, the number of instances
at the cap, and the median iteration count.
Usage: python summarize_tolq.py RESULTS_DIR OUT.csv
"""
import csv
import glob
import json
import os
import re
import statistics
import sys

root, out = sys.argv[1], sys.argv[2]
rows = []
for job in sorted(glob.glob(os.path.join(root, "[TQ]_*"))):
    name = os.path.basename(job)
    kind, task, value = re.match(r"([TQ])_(.+)_(tol|q)(.+)$", name).group(1, 2, 4)
    times = {}
    first = {}
    for repeat in sorted(glob.glob(os.path.join(job, "*repeat-*"))):
        for arm_dir in glob.glob(os.path.join(repeat, "*")):
            rank = os.path.join(arm_dir, "rank-00.json")
            if not os.path.exists(rank):
                continue
            d = json.load(open(rank))
            arm = os.path.basename(arm_dir)
            times.setdefault(arm, {})[repeat] = d["median_seconds"]
            if arm not in first:
                first[arm] = d
    ref = times.get("drainsinkhorn_after", {})
    for arm, per in times.items():
        d = first[arm]
        q = d["samples"][0]["quality"]
        tol = d["task_config"]["tolerance"]
        inst = q["instances"]
        worst = [max(r, c) for r, c in zip(inst["row_l1"], inst["column_l1"])]
        common = [r for r in per if r in ref]
        ratios = [per[r] / ref[r] for r in common]
        rows.append({
            "sweep": "tolerance" if kind == "T" else "check_every", "task": task, "value": value, "arm": arm,
            "tolerance": tol, "cap": d["task_config"]["max_iterations"], "check_every": d["task_config"]["check_every"],
            "repeats": len(per), "median_ms": statistics.median(per.values()) * 1e3,
            "ratio_to_drain_median": statistics.median(ratios) if ratios else "",
            "ratio_to_drain_min": min(ratios) if ratios else "", "ratio_to_drain_max": max(ratios) if ratios else "",
            "within_tolerance_share": sum(w <= tol for w in worst) / len(worst),
            "median_residual": statistics.median(worst), "max_residual": max(worst),
            "n_at_cap": q.get("n_at_cap", ""), "median_iterations": q.get("median_iterations", ""),
            "quality_pass": d["quality_pass"],
        })
with open(out, "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(len(rows), "rows ->", out)
