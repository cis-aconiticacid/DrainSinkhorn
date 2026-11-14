"""
Paired ratios over outer blocks, and the rows of the paper's tables.

Every timing script writes results.csv with one row per (cell, block, method): the median time of
that method's calls in that block, and whether its outputs passed the accuracy gate. Because the
methods of one block run back to back on the same GPU, analyze.py pairs them by block:

    ratio_b = time(method, block b) / time(reference, block b)

and reports, per cell and method, the median time over blocks, the median and range of ratio_b, and a
95% bootstrap interval of the median ratio over blocks (10,000 resamples of the blocks, seed 20260922).
A method whose outputs failed the gate gets no ratio (marked "gate failed"), so no method is
credited with time it saved by returning a wrong answer. The cap sweep, which shows what a budget
costs, reports ratios at every cap (--ignore-gate) and keeps the gate result in the "passed" column.

Regrouped batches (--sum-groups): the cells <strategy>_00, <strategy>_01, ... of one strategy are added up
per block and method before pairing, giving the time of the whole pool under each grouping.

Extra columns, when the timing script recorded them, are the method's median over blocks of: the
share of instances within the requested tolerance, the instances at the cap, the median iteration
count, the worst residual, and the first call in a fresh process.

Usage:
    python benchmarks/analyze.py results/table2/results.csv
    python benchmarks/analyze.py results/paths/results.csv --reference resident-release indexed-release
    python benchmarks/analyze.py results/grids/results.csv --reference logsinkhorn --out grids_table.csv
    python benchmarks/analyze.py results/cap/results.csv --ignore-gate
    python benchmarks/analyze.py results/regroup/results.csv --reference resident-release --sum-groups
    python benchmarks/analyze.py "results/layers/mhc_*.csv" --reference drain_graph
    python benchmarks/analyze.py nsys trace.sqlite        # launches and kernel time of one profiled call
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import random
import re
import sqlite3
import statistics
import sys
from collections import defaultdict

EXTRA = ("within_tol", "at_cap", "median_iterations", "max_l1", "first_call_s")


def percentile(ordered, q):
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def bootstrap(values, draws=10000, seed=20260922):
    """95% interval of the median, resampling blocks with replacement."""
    if len(values) < 2:
        return None, None
    rng = random.Random(seed)
    medians = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(draws))
    return percentile(medians, 0.025), percentile(medians, 0.975)


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def sum_groups(rows):
    """Add up the cells <prefix>_NN of one prefix, per (experiment, block, method)."""
    totals = {}
    for row in rows:
        cell = re.sub(r"_\d+$", "", row["cell"])
        key = (row.get("experiment", ""), cell, row.get("phase", ""), row["block"], row["method"])
        total = totals.setdefault(key, dict(row, cell=cell, median_ms=0.0, passed=True))
        if number(row.get("median_ms")) is None or row.get("error"):
            total["error"] = row.get("error") or "missing"
        else:
            total["median_ms"] += number(row["median_ms"])
        total["passed"] = total["passed"] and row.get("passed") in ("True", "true", "1")
        for name in EXTRA:
            total[name] = None
    return [dict(t, passed=str(t["passed"])) for t in totals.values()]


def summarize(rows, references=("drain",), draws=10000, ignore_gate=False):
    """rows: dicts read from results.csv files. One output row per (experiment, cell, phase, method).
    The reference of a cell is the first of `references` that ran in it."""
    groups = defaultdict(lambda: defaultdict(dict))  # (experiment, cell, phase) -> method -> block -> row
    for row in rows:
        key = (row.get("experiment", ""), row["cell"], row.get("phase", ""))
        groups[key][row["method"]][int(row["block"])] = row
    out = []
    for (experiment, cell, phase), methods in groups.items():
        def times(method):
            return {block: number(r.get("median_ms")) for block, r in methods[method].items()
                    if number(r.get("median_ms")) is not None and not r.get("error")}

        def gate(method):  # the training layers check the gate in block 0 only; later rows leave it blank
            values = [r.get("passed") for r in methods[method].values() if r.get("passed") not in (None, "")]
            return bool(values) and all(v in ("True", "true", "1") for v in values)

        ref = next((name for name in references if name in methods), None)
        for method in methods:
            own = times(method)
            record = dict(experiment=experiment, cell=cell, phase=phase, method=method, reference=ref or "",
                          blocks=len(own), median_ms=statistics.median(own.values()) if own else None,
                          passed=gate(method))
            for name in EXTRA:
                values = [number(r.get(name)) for r in methods[method].values()]
                values = [v for v in values if v is not None]
                record[name] = statistics.median(values) if values else None
            if ref and method != ref:
                base = times(ref)
                common = sorted(set(own) & set(base))
                if common and (ignore_gate or (gate(method) and gate(ref))):
                    ratios = [own[b] / base[b] for b in common]
                    low, high = bootstrap(ratios, draws)
                    record.update(reference_ms=statistics.median(base[b] for b in common),
                                  ratio=statistics.median(ratios), ratio_min=min(ratios), ratio_max=max(ratios),
                                  ci_low=low, ci_high=high)
                elif common:
                    record["ratio"] = "gate failed"
            out.append(record)
    return out


def show(table):
    columns = ("experiment", "cell", "phase", "method", "blocks", "median_ms", "ratio", "ratio_min",
               "ratio_max", "ci_low", "ci_high", "passed", "within_tol", "at_cap", "median_iterations", "max_l1")

    def text(value):
        if isinstance(value, float):
            return f"{value:.4g}"
        return "" if value is None else str(value)

    cells = [[text(row.get(c)) for c in columns] for row in table]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(columns)]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths)))
    for r in cells:
        print("  ".join(v.ljust(w) for v, w in zip(r, widths)))


def nsys(path):
    """Kernel launches, kernel time and CUDA runtime calls inside the NVTX range 'profiled_solve'.
    Summed kernel durations are not elapsed time and do not belong in the speed tables."""
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        (start, end), = db.execute("SELECT start, end FROM NVTX_EVENTS WHERE text = 'profiled_solve' "
                                   "AND end IS NOT NULL").fetchall()
        runtime_calls, = db.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                                    "WHERE r.start >= ? AND r.end <= ?", (start, end)).fetchone()
        launches, kernel_ns = db.execute(
            "SELECT COUNT(*), COALESCE(SUM(k.end - k.start), 0) FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "WHERE k.correlationId IN (SELECT r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
            "WHERE r.start >= ? AND r.end <= ? AND r.correlationId IS NOT NULL)", (start, end)).fetchone()
        syncs, = db.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId "
                            "WHERE r.start >= ? AND r.end <= ? AND s.value LIKE '%Synchronize%'",
                            (start, end)).fetchone()
    print(json.dumps(dict(kernel_launches=launches, kernel_time_ms=kernel_ns / 1e6, cuda_runtime_calls=runtime_calls,
                          synchronize_calls=syncs, range_ms=(end - start) / 1e6), indent=1))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "nsys":
        nsys(sys.argv[2])
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", help="results.csv files (globs allowed)")
    parser.add_argument("--reference", nargs="+", default=["drain"],
                        help="method the ratios are taken against (the first one present in each cell)")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--ignore-gate", action="store_true", help="report ratios even when a gate failed (cap sweep)")
    parser.add_argument("--sum-groups", action="store_true", help="add up the cells <prefix>_NN per block (regroup)")
    parser.add_argument("--out", help="write the table as CSV")
    args = parser.parse_args()
    rows = []
    for pattern in args.results:
        for path in sorted(glob.glob(pattern)) or [pattern]:
            with open(path, newline="", encoding="utf-8") as stream:
                rows.extend(csv.DictReader(stream))
    if args.sum_groups:
        rows = sum_groups(rows)
    table = summarize(rows, args.reference, args.draws, args.ignore_gate)
    show(table)
    if args.out:
        fields = list(dict.fromkeys(key for row in table for key in row))
        with open(args.out, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(table)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
