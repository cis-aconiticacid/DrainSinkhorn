"""Export layer and bench_solve results to one CSV of ratios paired per outer block.

Usage: python -m benchmarks.analyze RESULT_PATH [...] --output rows.csv

Understands these layouts (the ``suite`` column names them):
  * ``inloop_mhc_v1``: bench_layer mhc (suite "R-1 mhc", Table 1(b) and the synthetic mHC tables);
  * ``inloop_ota_v1``: bench_layer ota (suite "R-2 ota", Table 1(a));
  * ``inloop_geo_v1``: bench_layer patch (suite "R-3 patch", Table 1(c));
  * bench_solve output directories, ``*repeat-XX/<arm>/result.json`` (suite "R-6 pointcloud" for the
    point-cloud sweep, "R-4/R-5 c1" for the Table 2 workloads).
A ratio is other method's time / Drain's time in the same outer block. Rows give
the median and range over blocks, both methods' gate results, Drain's actual route,
and the solver reference.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics

# Fixed-iteration map gate (benchmarks/README.md): FP64 same-map errors.
FORWARD_GATE, GRADIENT_GATE = 1e-4, 1e-3
DRAIN_ARMS = ("drain", "drainsinkhorn_after")


def _row(**fields):
    ratios = fields.pop("ratios")
    fields.update(blocks=len(ratios), ratio_median=statistics.median(ratios),
                  ratio_min=min(ratios), ratio_max=max(ratios))
    return fields


def _mhc(path):
    data = json.load(open(path))
    if data.get("logits"):  # captured inputs: name the cell by its input file
        cell = "captured_" + os.path.basename(data["logits"]).rsplit(".", 1)[0]
    else:
        cell = f"n{data['n']}_b{data['batch']}_s{data['sigma']:g}"
    arms = data["arms"]
    rows = []
    quality = {arm: data["blocks"][0]["arms"].get(arm, {}).get("quality") for arm in arms}

    def gate(arm):
        q = quality.get(arm)
        return bool(q and q["finite"] and q["forward_max_abs"] <= FORWARD_GATE
                    and q["gradient_rel_l2"] <= GRADIENT_GATE)

    for reference in ("drain", "drain_graph"):
        if reference not in arms:
            continue
        for mode in ("f_k", "fb_k"):
            times = {}
            for block in data["blocks"]:
                for arm, record in block["arms"].items():
                    if "samples_seconds" in record:
                        times.setdefault(arm, {})[block["index"]] = statistics.median(record["samples_seconds"][mode])
            for arm in arms:
                if arm == reference or arm not in times:
                    continue
                common = sorted(set(times[arm]) & set(times[reference]))
                rows.append(_row(suite="R-1 mhc", cell=cell, mode=mode, reference=reference, arm=arm,
                                 reference_ms=statistics.median(times[reference][b] for b in common) * 1e3,
                                 arm_ms=statistics.median(times[arm][b] for b in common) * 1e3,
                                 ratios=[times[arm][b] / times[reference][b] for b in common],
                                 gate_reference=gate(reference), gate_arm=gate(arm),
                                 same_map=arm in data["same_map_arms"],
                                 forward_error=(quality.get(arm) or {}).get("forward_max_abs"),
                                 gradient_error=(quality.get(arm) or {}).get("gradient_rel_l2"),
                                 route="triton-resident-fixed", solver=data.get("solver_source_ref", ""),
                                 source=os.path.basename(path)))
    return rows


def _per_block(data, arm, unit):
    """{outer block index: median over the captured calls of the per-call median seconds}."""
    out = {}
    for block in data["blocks"]:
        record = block["arms"].get(arm, {})
        if unit in record:  # an arm that errored in this block has no timings
            out[block["index"]] = statistics.median(r["median_seconds"] for r in record[unit].values())
    return out


def _captured(data, path, suite, cell, unit, gate, error, route):
    """Rows of a captured-input cell (R-2, R-3): per-block medians over the captured calls,
    paired by outer-block index so a block missing for one arm drops out of that pair only."""
    summary = data["summary"]
    drain = _per_block(data, "drain", unit)
    rows = []
    for arm, record in summary.items():
        if arm == "drain":
            continue
        values = _per_block(data, arm, unit)
        common = sorted(set(values) & set(drain))
        if not common:
            continue
        rows.append(_row(suite=suite, cell=cell, mode="f_k", reference="drain", arm=arm,
                         reference_ms=statistics.median(drain[b] for b in common) * 1e3,
                         arm_ms=statistics.median(values[b] for b in common) * 1e3,
                         ratios=[values[b] / drain[b] for b in common],
                         gate_reference=gate(summary["drain"]["quality"]), gate_arm=gate(record["quality"]),
                         same_map=True, forward_error=error(record["quality"]), gradient_error=None, route=route,
                         solver=data.get("solver_source_ref", ""), source=os.path.basename(path)))
    return rows


def _ota(path):
    """R-2: gate = unchanged assignment."""
    data = json.load(open(path))
    # The captured steps have 16 images; --call-size splits each into per-GPU calls, the timed unit.
    command = data.get("command", [])
    size = int(command[command.index("--call-size") + 1]) if "--call-size" in command else 16
    cell = f"coco_{len(data['batches'])}x16" + (f"_calls_of_{size}" if size != 16 else "")
    return _captured(data, path, "R-2 ota", cell, "batches",
                     lambda q: q["assignment_changed_fraction_max"] == 0, lambda q: q["forward_max_abs_median"],
                     "triton-wide-fixed")


def _geo(path):
    """R-3 on captured 3DMatch pairs: gate = FP64 same-map forward error."""
    data = json.load(open(path))
    drain = data["blocks"][0]["arms"]["drain"]
    return _captured(data, path, "R-3 patch", f"3dmatch_{len(drain['pairs'])}_pairs", "pairs",
                     lambda q: q["passes_forward_gate"], lambda q: q["forward_max_abs_max"],
                     str(drain["arm_info"].get("backend")))


def _scheduler(path, suite):
    repeats = sorted(glob.glob(os.path.join(path, "*repeat-*")))
    times, gates, routes, solver = {}, {}, set(), ""
    for repeat in repeats:
        for arm in os.listdir(repeat):
            result = os.path.join(repeat, arm, "result.json")
            if not os.path.exists(result):
                continue
            data = json.load(open(result))
            times.setdefault(arm, {})[repeat] = data["median_makespan_seconds"]
            gates.setdefault(arm, []).append(bool(data["quality_pass"]))
            if arm in DRAIN_ARMS:
                rank = json.load(open(os.path.join(repeat, arm, "rank-00.json")))
                routes.update(s.get("result_metadata", {}).get("backend", "") for s in rank.get("samples", []))
                solver = rank.get("backend_config", {}).get("source_root", "")
    reference = next(arm for arm in times if arm in DRAIN_ARMS)
    cell = os.path.basename(repeats[0]).split("__")[0]
    mode = "f_k" if suite in ("R-2 ota", "R-3 patch") else "tolerance"
    rows = []
    for arm, values in times.items():
        if arm == reference:
            continue
        common = [r for r in repeats if r in values and r in times[reference]]
        rows.append(_row(suite=suite, cell=cell, mode=mode, reference="drain", arm=arm,
                         reference_ms=statistics.median(times[reference][r] for r in common) * 1e3,
                         arm_ms=statistics.median(values[r] for r in common) * 1e3,
                         ratios=[values[r] / times[reference][r] for r in common],
                         gate_reference=all(gates[reference]), gate_arm=all(gates[arm]), same_map=True,
                         forward_error=None, gradient_error=None, route="+".join(sorted(routes)),
                         solver=solver, source=os.path.basename(path)))
    return rows


def rows_for(path):
    name = os.path.basename(path.rstrip("/\\"))
    if os.path.isfile(path) and name.endswith(".json"):
        schema = json.load(open(path)).get("schema", "")
        if schema == "inloop_mhc_v1":
            return _mhc(path)
        if schema == "inloop_ota_v1":
            return _ota(path)
        if schema == "inloop_geo_v1":
            return _geo(path)
        return []
    if os.path.isdir(path) and glob.glob(os.path.join(path, "*repeat-*")):
        suite = ("R-3 patch" if "PP_" in name else "R-2 ota" if "PO_" in name
                 else "R-6 pointcloud" if "PG_" in name else "R-4/R-5 c1")
        return _scheduler(path, suite)
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = []
    for pattern in args.paths:
        for path in sorted(glob.glob(pattern)):
            rows.extend(rows_for(path))
    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows -> {args.output}")


if __name__ == "__main__":
    main()
