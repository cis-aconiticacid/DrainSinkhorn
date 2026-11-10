"""Export nine final-ref, single-coupling scope cases without hiding failed arms."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


BACKENDS = ("drain", "pot", "ott", "flash")
N_VALUES = (1024, 4096, 16384)
D_VALUES = (3, 64, 3072)
FIELDS = (
    "n", "dimension", "backend", "status", "source_commit", "input_xy_sha256",
    "epsilon", "first_solve_ms", "steady_solve_median_ms", "repeat",
    "first_row_l1", "first_column_l1", "final_row_l1", "final_column_l1",
    "strict_quality_eligible", "card_memory_after_first_mib",
    "card_memory_scope", "torch_peak_allocated_bytes", "gpu", "torch", "cuda", "nccl",
    "summary_sha256", "result_sha256",
)


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fmt(value: float | None) -> str:
    return "--" if value is None else f"{value:.2f}"


def export(summaries: list[Path], source_commit: str, output: Path) -> dict:
    expected = {(n, d) for n in N_VALUES for d in D_VALUES}
    if len(summaries) != len(expected):
        raise ValueError(f"expected {len(expected)} A5 case summaries")
    cases = {}
    rows = []
    for summary_path in summaries:
        summary_path = summary_path.resolve(strict=True)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        key = (int(summary["n"]), int(summary["dimension"]))
        if key not in expected or key in cases:
            raise ValueError(f"unexpected or duplicate case: {key}")
        arm_records = summary["arms"]
        if {arm["backend"] for arm in arm_records} != set(BACKENDS):
            raise ValueError(f"incomplete backend list in {summary_path}")
        input_ids = set()
        epsilons = set()
        devices = set()
        case_rows = {}
        for arm in arm_records:
            backend = arm["backend"]
            row = {field: None for field in FIELDS}
            row.update(n=key[0], dimension=key[1], backend=backend,
                       status=arm["status"], summary_sha256=_hash(summary_path))
            if arm["status"] == "done":
                result_path = summary_path.parent / backend / "result.json"
                if not result_path.is_file():
                    raise FileNotFoundError(result_path)
                result = json.loads(result_path.read_text(encoding="utf-8"))
                if result.get("source_commit") != source_commit:
                    raise ValueError(f"wrong source in {result_path}")
                if (result["backend"], int(result["n"]), int(result["dimension"])) != (
                    backend, *key
                ):
                    raise ValueError(f"arm identity mismatch in {result_path}")
                if int(result["seed"]) != int(summary["seed"]):
                    raise ValueError(f"seed mismatch in {result_path}")
                if len(result["steady_solve_seconds"]) != int(result["repeat"]):
                    raise ValueError(f"missing repeats in {result_path}")
                if any(not math.isfinite(float(value)) or float(value) <= 0
                       for value in result["steady_solve_seconds"]):
                    raise ValueError(f"invalid timings in {result_path}")
                if not math.isclose(
                    statistics.median(result["steady_solve_seconds"]),
                    float(result["steady_solve_median_seconds"]),
                    rel_tol=1e-10, abs_tol=1e-12,
                ):
                    raise ValueError(f"stored median disagrees with repeats in {result_path}")
                if not math.isfinite(float(result["first_solve_seconds"])) or float(
                    result["first_solve_seconds"]
                ) <= 0:
                    raise ValueError(f"invalid first solve in {result_path}")
                first = result["first_quality"]
                final = result["final_quality"]
                input_ids.add(result["input_xy_sha256"])
                epsilons.add(float(result["epsilon"]))
                devices.add((result["gpu"], result["torch"], result["cuda"], str(result["nccl"]),
                             result["cuda_visible_devices"]))
                row.update(
                    source_commit=source_commit,
                    input_xy_sha256=result["input_xy_sha256"], epsilon=result["epsilon"],
                    first_solve_ms=1000 * float(result["first_solve_seconds"]),
                    steady_solve_median_ms=1000 * float(result["steady_solve_median_seconds"]),
                    repeat=result["repeat"],
                    first_row_l1=first.get("row_l1"), first_column_l1=first.get("column_l1"),
                    final_row_l1=final.get("row_l1"), final_column_l1=final.get("column_l1"),
                    strict_quality_eligible=bool(first["quality_pass"] and final["quality_pass"]),
                    card_memory_after_first_mib=result.get("card_memory_after_first_mib"),
                    card_memory_scope=result.get("card_memory_scope"),
                    torch_peak_allocated_bytes=result.get("torch_peak_allocated_bytes"),
                    gpu=result["gpu"], torch=result["torch"], cuda=result["cuda"],
                    nccl=result["nccl"], result_sha256=_hash(result_path),
                )
            rows.append(row)
            case_rows[backend] = row
        if len(input_ids) != 1 or len(epsilons) != 1 or len(devices) != 1:
            raise ValueError(f"arm input/epsilon/device identity differs in {summary_path}")
        if not case_rows["drain"]["strict_quality_eligible"]:
            raise ValueError(f"Drain missing common quality gate in {summary_path}")
        peers = [row for backend, row in case_rows.items() if backend != "drain"
                 and row["strict_quality_eligible"]]
        if not peers:
            raise ValueError(f"no eligible peer in {summary_path}")
        fastest = min(peers, key=lambda row: row["steady_solve_median_ms"])
        cases[key] = {
            "summary_path": str(summary_path), "summary_sha256": _hash(summary_path),
            "input_xy_sha256": next(iter(input_ids)), "epsilon": next(iter(epsilons)),
            "fastest_eligible_peer": fastest["backend"],
            "drain_over_fastest_peer": (
                case_rows["drain"]["steady_solve_median_ms"] /
                fastest["steady_solve_median_ms"]),
        }
    if set(cases) != expected:
        raise ValueError(f"missing cases: {sorted(expected - set(cases))}")

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing export: {output}")
    output.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda row: (row["n"], row["dimension"], BACKENDS.index(row["backend"])))
    with (output / "large_coupling.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    analysis = {
        "schema": "drainsinkhorn_final_large_coupling_export_v1",
        "source_commit": source_commit,
        "evidence_scope": "one fresh process per arm; exploratory, not ten paired outer blocks",
        "card_memory_scope": "whole-card snapshot after first solve, not process peak",
        "cases": {f"n{n}_d{d}": cases[(n, d)] for n, d in sorted(cases)},
    }
    (output / "large_coupling_analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "% One-process-per-arm exploratory evidence; not a paired CI table.",
        f"% Final solver source: {source_commit}",
        "\\begin{tabular}{rr|rrrr|r}",
        "\\toprule",
        "N & D & Drain & POT & OTT-JAX & Flash & Drain / fastest peer " + r"\\",
        "\\midrule",
    ]
    by_case = {(row["n"], row["dimension"], row["backend"]): row for row in rows}
    for n, d in sorted(cases):
        cells = [_fmt(by_case[(n, d, backend)]["steady_solve_median_ms"])
                 if by_case[(n, d, backend)]["strict_quality_eligible"] else "--"
                 for backend in BACKENDS]
        lines.append(f"{n} & {d} & " + " & ".join(cells) +
                     f" & {cases[(n, d)]['drain_over_fastest_peer']:.2f} " + r"\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (output / "large_coupling_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return analysis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("summaries", nargs="+", type=Path)
    args = parser.parse_args()
    result = export(args.summaries, args.source_commit, args.output_dir)
    print(f"exported {len(result['cases'])} large coupling cases")


if __name__ == "__main__":
    main()
