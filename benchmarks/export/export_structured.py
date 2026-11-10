"""Export the three complete final DD structured comparisons."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


TILES = ("04", "08", "16")
NATIVE_COMMIT = "58ac43cce9cbbda66381f7c47ab05443edc8049c"


def export(root: Path, source_commit: str, output: Path) -> list[dict]:
    rows = []
    for tile in TILES:
        path = (root / f"domdec_tile{tile}" / "analysis.json").resolve(strict=True)
        raw = path.read_bytes()
        analysis = json.loads(raw)
        cell = analysis["cells"][f"domdec_tile{tile}__g1"]
        if (analysis["reference"] != "logsinkhorn_gpu_cuda"
                or cell["outer_blocks"] != 10
                or set(cell["backends"]) != {"drain_separable", "logsinkhorn_gpu_cuda"}):
            raise ValueError(f"wrong C2 protocol: {path}")
        drain = cell["backends"]["drain_separable"]
        native = cell["backends"]["logsinkhorn_gpu_cuda"]
        ratio = cell["ratios_to_reference"]["drain_separable"]
        if (drain["backend_source_commit"] != source_commit
                or native["backend_source_commit"] != NATIVE_COMMIT
                or not drain["strict_quality_eligible"]
                or not native["strict_quality_eligible"]
                or not ratio["eligible"]):
            raise ValueError(f"source or quality mismatch: {path}")
        low, high = ratio["paired_bootstrap_95"]
        paired = ratio["paired_median"]
        if not 0 < low <= paired <= high:
            raise ValueError(f"invalid paired interval: {path}")
        rows.append({
            "task": f"dd-t{int(tile)}",
            "drain_ms": 1000 * drain["median_seconds"],
            "native_ms": 1000 * native["median_seconds"],
            "native_over_drain_paired": 1 / paired,
            "speedup_ci_low": 1 / high,
            "speedup_ci_high": 1 / low,
            "drain_max_two_sided_l1": drain["maximum_marginal_l1"],
            "native_max_two_sided_l1": native["maximum_marginal_l1"],
            "drain_at_cap": drain["n_at_cap"],
            "native_at_cap": native["n_at_cap"],
            "n_instances": drain["n_instances"],
            "controller_commit": source_commit,
            "native_commit": NATIVE_COMMIT,
            "analysis_sha256": hashlib.sha256(raw).hexdigest(),
        })
    output.mkdir(parents=True, exist_ok=True)
    with (output / "final_c2_structured.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        r"% Ten paired outer blocks, shared two-sided L1 gate <= 0.002.",
        r"% DD04 native arm runs all 2304 instances to cap; speedup includes stopping work.",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Task & Drain (ms) & Native (ms) & Native/Drain (95\% CI) & Drain L1 & Native L1 \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['task']} & {row['drain_ms']:.3f} & {row['native_ms']:.3f} & "
            f"{row['native_over_drain_paired']:.2f} "
            f"[{row['speedup_ci_low']:.2f}, {row['speedup_ci_high']:.2f}] & "
            f"{row['drain_max_two_sided_l1']:.3g} & "
            f"{row['native_max_two_sided_l1']:.3g} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (output / "final_c2_structured.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = export(args.analysis_dir, args.source_commit, args.output_dir)
    print(args.output_dir, len(rows))


if __name__ == "__main__":
    main()
