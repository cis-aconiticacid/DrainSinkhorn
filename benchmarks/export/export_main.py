"""Export the strict-quality external main table from one complete campaign.

Usage: python -m benchmarks.export.export_main CAMPAIGN OUT_DIR
CAMPAIGN may be a result directory or its raw .tar.gz archive.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..analyze_solve import _reader, analyze


FIELDS = (
    "task", "gpu_count", "backend", "controller_commit", "backend_source_commit",
    "device", "torch",
    "torch_cuda", "nccl", "outer_blocks", "median_ms",
    "strict_quality_eligible", "quality_measurement_precision",
    "quality_residual_definition", "quality_sample_unit", "quality_sample_outer_repeat",
    "quality_sample_inner_repeat", "quality_sample_n_instances",
    "quality_sample_p50_l1", "quality_sample_p95_l1", "quality_sample_max_l1",
    "quality_public_gate_l1", "quality_public_pass_count", "quality_public_pass_rate",
    "quality_requested_tolerance_l1", "quality_within_requested_tolerance_count",
    "quality_within_requested_tolerance_rate",
    "quality_all_timed_samples_max_l1", "quality_all_timed_samples_within_requested_tolerance",
    "quality_source_trial_id",
    "paired_speedup_to_drain",
    "paired_speedup_ci_low", "paired_speedup_ci_high",
    "nvml_status", "nvml_device_start_mib", "nvml_device_sampled_peak_mib",
    "nvml_process_sampled_peak_mib", "paper_process_peak_mib",
    "paper_memory_eligible", "torch_allocator_peak_mib",
)
BACKENDS = ("drainsinkhorn_after", "pot_native", "geomloss_ot_batch", "ott_jax")


def _median_mib(values: list[int | None]) -> float | None:
    return statistics.median(values) / 1048576 if values and all(
        value is not None for value in values
    ) else None


def _format(value: float | None, digits: int = 2) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def _instance_quality(rank: dict[str, Any], *, expected_outer_repeat: int) -> dict[str, Any]:
    """Summarize one stored FP32 consumer sample, without stacking repeated blocks."""
    samples = rank.get("samples", [])
    if not samples or samples[0].get("repeat") != 0:
        raise ValueError("per-instance quality source must be the first timed inner sample")
    quality = samples[0]["quality"]
    instances = quality.get("instances", {})
    row_l1 = instances.get("row_l1")
    column_l1 = instances.get("column_l1")
    if not isinstance(row_l1, list) or not isinstance(column_l1, list) or len(row_l1) != len(column_l1):
        raise ValueError("missing or misaligned per-instance row_l1/column_l1 records")
    if len(row_l1) != int(quality.get("n_instances", -1)) or not row_l1:
        raise ValueError("per-instance residual count differs from recorded n_instances")

    residuals = [max(float(row), float(column)) for row, column in zip(row_l1, column_l1)]
    if any(not math.isfinite(value) for value in residuals):
        raise ValueError("per-instance residuals must all be finite")

    # Reuse the original linear-interpolation quantiles recorded by quality_record.
    # Also check that those summaries describe the exact row/column vectors exported here.
    source_quantiles = quality.get("maximum_l1_quantiles")
    if not isinstance(source_quantiles, dict) or not {"p50", "p95", "max"}.issubset(source_quantiles):
        raise ValueError("source quality record lacks p50/p95/max maximum_l1_quantiles")
    sorted_residuals = sorted(residuals)
    for name, q in (("p50", 0.50), ("p95", 0.95), ("max", 1.0)):
        stored = float(source_quantiles[name])
        position = (len(sorted_residuals) - 1) * q
        lower = int(position)
        recomputed = sorted_residuals[lower] + (
            sorted_residuals[min(lower + 1, len(sorted_residuals) - 1)]
            - sorted_residuals[lower]
        ) * (position - lower)
        if not math.isclose(stored, recomputed, rel_tol=1e-5, abs_tol=1e-8):
            raise ValueError(f"source {name} does not match per-instance max(row_l1,column_l1)")

    public_gate = float(quality["quality_tolerance"])
    strict_gate = float(quality.get("strict_quality_tolerance", public_gate))
    if not math.isclose(public_gate, strict_gate, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("quality and strict quality gates differ in selected external sample")
    requested_tolerance = quality.get("internal_tolerance")
    public_count = sum(value <= public_gate for value in residuals)
    requested_count = (
        sum(value <= float(requested_tolerance) for value in residuals)
        if requested_tolerance is not None else None
    )
    return {
        "quality_measurement_precision": "FP32 common task consumer",
        "quality_residual_definition": "max(row_l1, column_l1) per OT instance",
        "quality_sample_unit": "one prepared OT instance; first inner sample in outer block 0",
        "quality_sample_outer_repeat": expected_outer_repeat,
        "quality_sample_inner_repeat": 0,
        "quality_sample_n_instances": len(residuals),
        "quality_sample_p50_l1": float(source_quantiles["p50"]),
        "quality_sample_p95_l1": float(source_quantiles["p95"]),
        "quality_sample_max_l1": float(source_quantiles["max"]),
        "quality_public_gate_l1": public_gate,
        "quality_public_pass_count": public_count,
        "quality_public_pass_rate": public_count / len(residuals),
        "quality_requested_tolerance_l1": (
            float(requested_tolerance) if requested_tolerance is not None else None
        ),
        "quality_within_requested_tolerance_count": requested_count,
        "quality_within_requested_tolerance_rate": (
            requested_count / len(residuals) if requested_count is not None else None
        ),
    }


def export(source: Path, output_dir: Path) -> list[dict[str, Any]]:
    analysis = analyze(source, reference="drainsinkhorn_after")
    read, archive = _reader(source)
    try:
        status = read("status.json")
        records: dict[tuple[str, int, str], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        identities: set[tuple[str, str, str, str, str]] = set()
        for trial in status["results"]:
            for arm in trial["arms"]:
                result = read(f"{trial['id']}/{arm['backend']}/result.json")
                if result["status"] != "complete" or len(result["ranks"]) != 1:
                    raise ValueError(f"non-complete single-GPU arm: {trial['id']}/{arm['backend']}")
                rank = result["ranks"][0]
                identities.add((
                    rank["controller_source"]["git_commit"], rank["device"],
                    rank["torch"], rank["torch_cuda"], str(rank["nccl"]),
                ))
                records[(trial["task"], int(trial["gpu_count"]), arm["backend"])].append(
                    (int(trial["repeat_index"]), rank)
                )
        if len(identities) != 1:
            raise ValueError(f"source or software/device identity mixed: {identities}")
        commit, device, torch_version, cuda_version, nccl_version = next(iter(identities))

        rows: list[dict[str, Any]] = []
        sample_counts: dict[str, set[int]] = defaultdict(set)
        for cell_key, cell in sorted(analysis["cells"].items()):
            task, gpu_text = cell_key.rsplit("__g", 1)
            gpu_count = int(gpu_text)
            if gpu_count != 1 or set(cell["backends"]) != set(BACKENDS):
                raise ValueError(f"external main table requires four single-GPU arms: {cell_key}")
            for backend in BACKENDS:
                block_records = records[(task, gpu_count, backend)]
                if len(block_records) != cell["outer_blocks"]:
                    raise ValueError(f"missing memory records for {cell_key}/{backend}")
                by_repeat = dict(block_records)
                if len(by_repeat) != len(block_records) or set(by_repeat) != set(range(cell["outer_blocks"])):
                    raise ValueError(f"incomplete or duplicate outer block indices for {cell_key}/{backend}")
                ranks = [by_repeat[index] for index in sorted(by_repeat)]
                if 0 not in by_repeat:
                    raise ValueError(f"missing repeat_index=0 quality sample for {cell_key}/{backend}")
                quality_sample = _instance_quality(by_repeat[0], expected_outer_repeat=0)
                sample_counts[task].add(int(quality_sample["quality_sample_n_instances"]))
                backend_commits = {
                    rank["backend_source"]["git_commit"]
                    if rank.get("backend_source") else commit for rank in ranks
                }
                if len(backend_commits) != 1:
                    raise ValueError(f"backend source mixed for {cell_key}/{backend}")
                nvml = [rank["memory_probe"]["nvml"] for rank in ranks]
                arm = cell["backends"][backend]
                ratio = cell["ratios_to_reference"].get(backend)
                interval = ratio["paired_bootstrap_95"] if ratio else None
                requested_tolerance = quality_sample["quality_requested_tolerance_l1"]
                all_timed_sample_maxima = [
                    float(sample["quality"]["maximum_marginal_l1"])
                    for rank in ranks for sample in rank.get("samples", [])
                ]
                if not all_timed_sample_maxima or any(
                    not math.isfinite(value) for value in all_timed_sample_maxima
                ):
                    raise ValueError(f"missing or non-finite timed quality records for {cell_key}/{backend}")
                all_timed_samples_max_l1 = max(all_timed_sample_maxima)
                all_timed_within_requested_tolerance = (
                    all_timed_samples_max_l1 <= requested_tolerance
                    if requested_tolerance is not None else None
                )
                process_peak = _median_mib([
                    item.get("process_sampled_peak_bytes") for item in nvml
                ]) if all(item["status"] == "ok" for item in nvml) else None
                rows.append({
                    "task": task, "gpu_count": gpu_count, "backend": backend,
                    "controller_commit": commit, "device": device,
                    "backend_source_commit": next(iter(backend_commits)),
                    "torch": torch_version, "torch_cuda": cuda_version, "nccl": nccl_version,
                    "outer_blocks": cell["outer_blocks"],
                    "median_ms": arm["median_seconds"] * 1000,
                    "strict_quality_eligible": arm["strict_quality_eligible"],
                    **quality_sample,
                    "quality_all_timed_samples_max_l1": all_timed_samples_max_l1,
                    "quality_all_timed_samples_within_requested_tolerance": (
                        all_timed_within_requested_tolerance
                    ),
                    "quality_source_trial_id": next(
                        trial["id"] for trial in status["results"]
                        if trial["task"] == task
                        and int(trial["gpu_count"]) == gpu_count
                        and int(trial["repeat_index"]) == 0
                    ),
                    "paired_speedup_to_drain": (
                        ratio["paired_median"] if ratio and ratio["eligible"] else None
                    ),
                    "paired_speedup_ci_low": interval[0] if interval else None,
                    "paired_speedup_ci_high": interval[1] if interval else None,
                    "nvml_status": ",".join(sorted({item["status"] for item in nvml})),
                    "nvml_device_start_mib": _median_mib([
                        item.get("device_start_bytes") for item in nvml
                    ]),
                    "nvml_device_sampled_peak_mib": _median_mib([
                        item.get("device_sampled_peak_bytes") for item in nvml
                    ]),
                    "nvml_process_sampled_peak_mib": process_peak,
                    "paper_process_peak_mib": process_peak,
                    "paper_memory_eligible": process_peak is not None,
                    "torch_allocator_peak_mib": _median_mib([
                        rank["memory_probe"]["torch_peak_allocated_bytes"] for rank in ranks
                    ]),
                })
        inconsistent_counts = {
            task: counts for task, counts in sample_counts.items() if len(counts) != 1
        }
        if inconsistent_counts:
            raise ValueError(f"backend sample counts differ for shared task inputs: {inconsistent_counts}")
    finally:
        if archive is not None:
            archive.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "external_paired_analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True), encoding="utf-8"
    )
    with (output_dir / "external_main.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    by_task = defaultdict(dict)
    for row in rows:
        by_task[row["task"]][row["backend"]] = row
    main = [
        f"% Raw campaign: {source}; controller SHA: {commit}",
        "% Paired median baseline/Drain; speed ratios are populated only for cells passing the public strict gate.",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Task & Drain (ms) & POT / Drain & GeomLoss / Drain & OTT / Drain \\",
        r"\midrule",
    ]
    memory = [
        f"% Raw campaign: {source}; controller SHA: {commit}",
        "% Paper comparison uses median 10 ms sampled per-process NVML peak across outer blocks; -- is unavailable.",
        "% OTT/JAX is N/A if no reliable process-scoped measurement exists.",
        "% Whole-device samples and Torch allocator fields are excluded from this table.",
        r"\begin{tabular}{llr}",
        r"\toprule",
        r"Task & Backend & Median process NVML peak (MiB) \\",
        r"\midrule",
    ]
    for task, arms in sorted(by_task.items()):
        label = task.replace("_", r"\_")
        main.append(
            f"{label} & {_format(arms['drainsinkhorn_after']['median_ms'])} & "
            f"{_format(arms['pot_native']['paired_speedup_to_drain'])} & "
            f"{_format(arms['geomloss_ot_batch']['paired_speedup_to_drain'])} & "
            f"{_format(arms['ott_jax']['paired_speedup_to_drain'])} " + r"\\"
        )
        for backend in BACKENDS:
            row = arms[backend]
            backend_label = backend.replace("_", r"\_")
            memory.append(
                f"{label} & {backend_label} & "
                f"{('N/A' if backend == 'ott_jax' and row['paper_process_peak_mib'] is None else _format(row['paper_process_peak_mib']))} "
                + r"\\"
            )
    for lines in (main, memory):
        lines.extend([r"\bottomrule", r"\end{tabular}"])
    (output_dir / "external_main_table.tex").write_text("\n".join(main) + "\n", encoding="utf-8")
    (output_dir / "external_memory_table.tex").write_text("\n".join(memory) + "\n", encoding="utf-8")

    quality_table = [
        f"% Raw campaign: {source}; controller SHA: {commit}",
        "% Residual = max(row_l1,column_l1), one instance per observation.",
        "% p50/p95/max are the source linear quantiles from outer repeat_index=0, inner repeat=0.",
        "% The per-instance sample has n=B; the ten outer blocks are not stacked as independent instances.",
        "% FP32 common consumer residuals; public gate is 2e-3. Requested 1e-4 rates are empirical, not a GeomLoss stopping guarantee.",
        "% The all-timed stricter flag compares campaign maximum across every timed sample with that task's requested tolerance.",
        r"\begin{tabular}{llrlllllll}",
        r"\toprule",
        r"Task & Method & $n$ & $p_{50}$ & $p_{95}$ & Sample max & All-timed max & $\leq \tau_{\rm req}$ & $\leq 2\times10^{-3}$ & All timed $\max\leq\tau_{\rm req}$? \\",
        r"\midrule",
    ]
    method_labels = {
        "drainsinkhorn_after": "DrainSinkhorn",
        "pot_native": "POT",
        "geomloss_ot_batch": "GeomLoss",
        "ott_jax": "OTT-JAX",
    }
    for row in rows:
        label = row["task"].replace("_", r"\_")
        n = int(row["quality_sample_n_instances"])
        internal_count = row["quality_within_requested_tolerance_count"]
        internal_rate = row["quality_within_requested_tolerance_rate"]
        internal_text = (
            "--" if internal_count is None else f"{internal_count}/{n} ({internal_rate:.1%})"
        )
        public_text = (
            f"{row['quality_public_pass_count']}/{n} ({row['quality_public_pass_rate']:.1%})"
        )
        all_timed_internal = row["quality_all_timed_samples_within_requested_tolerance"]
        all_timed_internal_text = (
            "--" if all_timed_internal is None else ("yes" if all_timed_internal else "no")
        )
        quality_table.append(
            f"{label} & {method_labels[row['backend']]} & {n} & "
            f"{row['quality_sample_p50_l1']:.3e} & {row['quality_sample_p95_l1']:.3e} & "
            f"{row['quality_sample_max_l1']:.3e} & {row['quality_all_timed_samples_max_l1']:.3e} & "
            f"{internal_text} & {public_text} & "
            f"{all_timed_internal_text} " + r"\\"
        )
    quality_table.extend([r"\bottomrule", r"\end{tabular}"])
    (output_dir / "external_quality_table.tex").write_text(
        "\n".join(quality_table) + "\n", encoding="utf-8"
    )

    audit = [
        "# 外部正式主表：逐实例质量审计",
        "",
        f"原始 campaign：`{source}`。controller SHA：`{commit}`。",
        "",
        "## 残差与样本口径",
        "",
        "每个 OT 实例的两侧残差定义为 `max(row_l1, column_l1)`；其中 `row_l1` 和 `column_l1` 是公共 consumer 从返回势函数重构 plan 后，与输入边际的 L1 差。结果来自本次正式 campaign 的 FP32 任务与公共 consumer 记录，TF32 是否启用以 rank 原始记录为准。",
        "",
        "分布统计固定取每个 task/backend 的 `outer repeat_index=0` 下 `samples[0]`（inner repeat 0，三次 warmup 后的首个计时样本）。每个输入实例仅计一次，因此样本数应为该任务的 B；不把十个 outer blocks 对相同实例的重复观测堆成十倍样本。p50、p95 和 max 复用原始 `quality.maximum_l1_quantiles` 的线性分位数。公共门通过率按该样本的逐实例 max residual ≤ 2e-3 计算；另列 ≤ 1e-4 的观测比例，表示经验误差，不表示 solver 的停止保证。",
        "",
        "正式严格质量资格另外要求本 task/backend 所有外层区组与每个计时样本都通过 2e-3 公共门；CSV 的 `strict_quality_eligible` 记录整批门结果，`quality_all_timed_samples_max_l1` 是扫描每个外层区组、每个计时样本后的最大双边 L1。",
        "",
        "GeomLoss 0.3.1 `ot.solve_batch` 使用 `max_iter` epsilon 退火步数，不接受边际残差 `tol` 判停。本次只把公共 2e-3 门作为四方法共同质量资格；其 p50/p95/max 和 ≤1e-4 实例比例按场景如实报告，不把其他方法的请求 tolerance 1e-4 当作 GeomLoss 的保证。若某一场景的记录实际满足更严门，仅能陈述该场景的观测结果。",
        "",
        "这里的 FP32 campaign 质量统计与另行执行的无计时 FP64 审计属于不同计算精度和证据来源，不能合并为一组分位数。",
        "",
        "## 显存比较口径",
        "",
        "论文显存表只列 10 ms NVML 进程采样峰值；设备整卡采样与 Torch allocator 留在 CSV 的独立字段，不作为进程峰值或 JAX/XLA 估计。OTT/JAX 若没有可靠同口径进程峰值，在论文表标 N/A。若 Drain/POT/GeomLoss 也缺少进程口径值，则该任务没有可比较的论文显存数字。",
        "",
        "## 按任务和方法的逐实例统计",
        "",
        "表中请求阈值通过率仅针对所选 outer block 0 的 B 个实例；“全计时样本最大值≤请求 tolerance”则将整场所有 outer blocks 和 inner timing samples 的最大残差与该阈值比较。GeomLoss 若在某场景为“是”，只表示该场景本 campaign 的观测结果，不代表其原生停止准则提供 1e-4 保证。",
        "",
        "| Task | 方法 | n 实例 | p50 L1 | p95 L1 | 样本 Max L1 | 全计时 Max L1 | ≤请求 tolerance 数量/比例 | ≤2e-3 数量/比例 | 全计时样本最大值≤请求 tolerance | 全 campaign 公共门 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        n = int(row["quality_sample_n_instances"])
        internal_count = row["quality_within_requested_tolerance_count"]
        internal_rate = row["quality_within_requested_tolerance_rate"]
        internal_text = "--" if internal_count is None else f"{internal_count}/{n} ({internal_rate:.1%})"
        public_text = f"{row['quality_public_pass_count']}/{n} ({row['quality_public_pass_rate']:.1%})"
        all_timed_internal = row["quality_all_timed_samples_within_requested_tolerance"]
        all_timed_internal_text = (
            "--" if all_timed_internal is None else ("是" if all_timed_internal else "否")
        )
        audit.append(
            f"| {row['task']} | {method_labels[row['backend']]} | {n} | "
            f"{row['quality_sample_p50_l1']:.6g} | {row['quality_sample_p95_l1']:.6g} | "
            f"{row['quality_sample_max_l1']:.6g} | {row['quality_all_timed_samples_max_l1']:.6g} | "
            f"{internal_text} | {public_text} | "
            f"{all_timed_internal_text} | {'pass' if row['strict_quality_eligible'] else 'fail'} |"
        )
    eligible_memory_rows = sum(bool(row["paper_memory_eligible"]) for row in rows)
    audit.extend([
        "",
                f"同口径进程 NVML 值可用的 task/backend 行数：{eligible_memory_rows}/{len(rows)}。OTT/JAX 缺少此值时在 external_memory_table.tex 中记为 N/A；Torch allocator 没有用于替代 JAX/XLA。",
    ])
    (output_dir / "EXTERNAL_QUALITY_AUDIT_ZH.md").write_text(
        "\n".join(audit) + "\n", encoding="utf-8"
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    print(f"exported {len(export(args.campaign, args.output_dir))} strict-quality rows")


if __name__ == "__main__":
    main()
