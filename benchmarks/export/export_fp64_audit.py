"""Export final C8 returned-solution FP64 residuals without substituting references."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


ARTIFACTS = {
    "domdec_tile04": "domain_decomposition_tile_04.npz",
    "domdec_tile08": "domain_decomposition_tile_08.npz",
    "domdec_tile16": "domain_decomposition_tile_16.npz",
    "mot17_bucket016": "mot17_association_bucket_016.npz",
    "mot17_bucket032": "mot17_association_bucket_032.npz",
    "mot17_bucket064": "mot17_association_bucket_064.npz",
    "mot17_window_b64_n1024": "mot17_window_b64_n1024.npz",
}
FIELDS = ("campaign", "group", "task", "arm_id", "artifact_sha256", "artifact_index",
          "returned_fp64_row_l1", "returned_fp64_column_l1", "returned_fp64_maximum_l1",
          "returned_fp64_transport_cost", "quality_tolerance", "source_commit",
          "audit_json_sha256", "gpu", "torch", "cuda", "nccl")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_csv(path: Path, rows: list[dict], fields: tuple[str, ...] | None = None) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    position = 0.95 * (len(ordered) - 1)
    lo = int(position)
    return ordered[lo] + (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]) * (position - lo)


def export(raw_root: Path, artifact_root: Path, output: Path, source_commit: str) -> int:
    if output.is_file():
        raise FileExistsError(output)
    campaigns = sorted(raw_root.glob("final_C8_*"))
    if len(campaigns) != 10:
        raise ValueError(f"expected 10 C8 campaigns, got {len(campaigns)}")
    all_rows: list[dict] = []
    summaries: list[dict] = []
    for campaign in campaigns:
        label = campaign.name.removeprefix("final_C8_")
        group = "structured" if label.endswith("_structured") else "main"
        task = label.removesuffix("_structured").removesuffix("_main")
        if task not in ARTIFACTS:
            raise ValueError(f"unexpected campaign: {label}")
        artifact_matches = list(artifact_root.rglob(ARTIFACTS[task]))
        if len(artifact_matches) != 1:
            raise ValueError(f"expected one artifact for {task}, got {artifact_matches}")
        artifact_sha = _sha256(artifact_matches[0])
        status = json.loads((campaign / "status.json").read_text(encoding="utf-8"))
        if status.get("status") != "complete" or status.get("trials_complete") != 1 or status.get("arms_failed") != 0:
            raise ValueError(f"incomplete audit campaign: {campaign}")
        audits = sorted(campaign.rglob("audit.json"))
        expected_arms = 2 if group == "structured" else 4
        if len(audits) != expected_arms:
            raise ValueError(f"expected {expected_arms} arms in {campaign}, got {len(audits)}")
        campaign_rows: list[dict] = []
        for path in audits:
            audit = json.loads(path.read_text(encoding="utf-8"))
            arm_id = path.parents[2].name
            if audit["controller_source"]["git_commit"] != source_commit:
                raise ValueError(f"wrong source commit in {path}")
            if audit["validator"] != "common_fp64_centered_squared_euclidean_v1" or audit["audit_source"] != "audit_only_non_timed":
                raise ValueError(f"wrong FP64 protocol in {path}")
            if audit["artifact_identity"]["sha256"] != artifact_sha or Path(audit["task_config"]["artifact"]).name != artifact_matches[0].name:
                raise ValueError(f"wrong artifact in {path}")
            indices = audit["artifact_indices"]
            residuals = audit["per_instance"]
            fields = ("row_l1", "column_l1", "maximum_l1", "transport_cost")
            if len(indices) != int(audit["batch"]) or any(len(residuals[field]) != len(indices) for field in fields):
                raise ValueError(f"incomplete per-instance FP64 audit in {path}")
            if len(indices) != len(set(indices)):
                raise ValueError(f"duplicate artifact index in {path}")
            gate = float(audit["quality_tolerance"])
            arm_rows = []
            for position, index in enumerate(indices):
                row_l1 = float(residuals["row_l1"][position])
                column_l1 = float(residuals["column_l1"][position])
                maximum = float(residuals["maximum_l1"][position])
                if not all(math.isfinite(value) for value in (row_l1, column_l1, maximum)):
                    raise ValueError(f"nonfinite FP64 residual in {path}")
                if not math.isclose(maximum, max(row_l1, column_l1), rel_tol=1e-5, abs_tol=1e-8):
                    raise ValueError(f"maximum residual mismatch in {path}")
                arm_rows.append({
                    "campaign": label, "group": group, "task": task, "arm_id": arm_id,
                    "artifact_sha256": artifact_sha, "artifact_index": int(index),
                    "returned_fp64_row_l1": row_l1,
                    "returned_fp64_column_l1": column_l1,
                    "returned_fp64_maximum_l1": maximum,
                    "returned_fp64_transport_cost": residuals["transport_cost"][position],
                    "quality_tolerance": gate, "source_commit": source_commit,
                    "audit_json_sha256": _sha256(path), "gpu": audit["device"],
                    "torch": audit["torch"], "cuda": audit["torch_cuda"],
                    "nccl": str(audit["nccl"]),
                })
            maxima = [row["returned_fp64_maximum_l1"] for row in arm_rows]
            if bool(audit["quality_pass"]) != all(value <= gate for value in maxima):
                raise ValueError(f"aggregate quality flag disagrees in {path}")
            if not math.isclose(max(maxima), float(audit["maximum_marginal_l1"]), rel_tol=1e-5, abs_tol=1e-8):
                raise ValueError(f"aggregate maximum disagrees in {path}")
            summaries.append({
                "campaign": label, "group": group, "task": task, "arm_id": arm_id,
                "instances": len(arm_rows), "fp64_gate_pass": sum(value <= gate for value in maxima),
                "quality_tolerance": gate, "fp64_median_l1": statistics.median(maxima),
                "fp64_p95_l1": _p95(maxima), "fp64_maximum_l1": max(maxima),
                "within_1e_4": sum(value <= 1e-4 for value in maxima),
                "artifact_sha256": artifact_sha, "audit_json_sha256": _sha256(path),
                "source_commit": source_commit,
            })
            campaign_rows.extend(arm_rows)
        _write_csv(output / label / "fp64.csv", campaign_rows, FIELDS)
        all_rows.extend(campaign_rows)
    _write_csv(output / "fp64_all.csv", all_rows, FIELDS)
    _write_csv(output / "fp64_summary.csv", summaries)
    lines = [
        "% Independent non-timed FP64 reconstruction of returned solver results.",
        "% No independently reoptimized FP64 reference is included in this table.",
        r"\begin{tabular}{lllrrrr}", r"\toprule",
        r"Task & Group & Arm & Instances & Gate pass & p95 L1 & max L1 \\",
        r"\midrule",
    ]
    for item in summaries:
        task_label = item["task"].replace("_", r"\_")
        arm_label = item["arm_id"].replace("_", r"\_")
        lines.append(
            f"{task_label} & {item['group']} & {arm_label} & {item['instances']} & "
            f"{item['fp64_gate_pass']}/{item['instances']} & "
            f"{item['fp64_p95_l1']:.2e} & {item['fp64_maximum_l1']:.2e} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (output / "fp64_summary_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(all_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    count = export(args.raw_root, args.artifact_root, args.output_dir, args.source_commit)
    print(f"exported {count} returned-solution FP64 residuals")


if __name__ == "__main__":
    main()
