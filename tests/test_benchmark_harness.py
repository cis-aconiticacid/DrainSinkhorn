"""CPU checks for benchmark evidence semantics and historical aggregation."""

import json
from pathlib import Path

import pytest
import torch

from benchmarks.analyze_solve import analyze
from benchmarks.core.protocol import SolveRequest, SolveResult
from benchmarks.bench_solve import _read_manifest, _trial_matrix
from benchmarks.workloads._artifact import quality_record


ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "data" / "templates"


def test_quality_gate_does_not_claim_internal_convergence():
    a = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    request = SolveRequest(a=a, b=a, cost=torch.zeros(2, 2, 2), epsilon=0.1,
                           tolerance=1e-4, max_iterations=10)
    result = SolveResult(iterations_per_problem=torch.tensor([10, 5]))
    statistics = {
        "row_l1": torch.tensor([0.001, 0.00001]),
        "column_l1": torch.tensor([0.0005, 0.00002]),
        "maximum_l1": torch.tensor([0.001, 0.00002]),
        "transport_cost": torch.zeros(2),
    }
    quality = quality_record(request, result, {"quality_tolerance": 0.002}, statistics)
    assert quality["n_converged_internal"] == 1
    assert quality["converged_internal_fraction"] == 0.5
    assert quality["n_at_cap"] == 1
    assert quality["instances"]["iterations"] == [10, 5]
    assert quality["maximum_l1_quantiles"]["max"] == pytest.approx(0.001)
    assert quality["quality_pass"] and quality["strict_quality_pass"]
    loose = quality_record(request, result, {
        "quality_tolerance": 2.0,
        "strict_quality_tolerance": 0.0001,
    }, statistics)
    assert loose["quality_pass"] and not loose["strict_quality_pass"]
    assert loose["instances"]["row_l1"] == pytest.approx([0.001, 0.00001])


def test_manifest_allows_five_backends_and_rejects_duplicates(tmp_path):
    manifest = _read_manifest(ROOT / "manifest.mechanism.json")
    assert len(manifest["backends"]) == 5
    trials = _trial_matrix(manifest, tmp_path)
    assert len(trials) == 50
    assert trials[1]["backends"][0]["id"] == "resident_static_checked"
    manifest["backends"][1]["id"] = manifest["backends"][0]["id"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="unique IDs"):
        _read_manifest(path)


def test_analysis_uses_paired_outer_blocks(tmp_path):
    trials = []
    for repeat, values in enumerate(((1.0, 2.0), (2.0, 8.0))):
        trial_id = f"task__g1__repeat-{repeat:02d}"
        arms = []
        for backend, seconds in zip(("ref", "base"), values):
            directory = tmp_path / trial_id / backend
            directory.mkdir(parents=True)
            quality = {"n_instances": 2, "n_converged_internal": 1, "n_at_cap": 1,
                       "maximum_marginal_l1": 0.001, "maximum_l1_quantiles": {"max": 0.001}}
            rank = {"samples": [{"quality": quality, "result_metadata": {"backend": backend}}],
                    "median_solve_gpu_ms": 0.1, "median_consumer_gpu_ms": 0.2}
            (directory / "result.json").write_text(json.dumps({"median_makespan_seconds": seconds,
                                                                  "ranks": [rank]}))
            arms.append({"backend": backend, "returncode": 0})
        trials.append({"id": trial_id, "task": "task", "gpu_count": 1,
                       "repeat_index": repeat, "backend_order": ["ref", "base"], "arms": arms})
    (tmp_path / "status.json").write_text(json.dumps({"status": "complete", "arms_failed": 0,
                                                       "trials_total": 2, "outer_repeat": 2,
                                                       "results": trials}))
    cell = analyze(tmp_path, reference="ref", draws=1000)["cells"]["task__g1"]
    ratio = cell["ratios_to_reference"]["base"]
    assert ratio["paired_median"] == 3.0
    assert ratio["ratio_of_arm_medians"] == pytest.approx(10 / 3)
    assert ratio["paired_bootstrap_95"] == [2.0, 4.0]
    assert cell["backends"]["base"]["n_instances"] == 2
    path = tmp_path / trials[0]["id"] / "base" / "result.json"
    failed = json.loads(path.read_text())
    failed["ranks"][0]["samples"][0]["quality"].update({
        "quality_pass": True,
        "strict_quality_pass": False,
        "strict_quality_tolerance": 0.0001,
    })
    path.write_text(json.dumps(failed))
    ineligible = analyze(tmp_path, reference="ref", draws=10)["cells"]["task__g1"]
    assert not ineligible["backends"]["base"]["strict_quality_eligible"]
    assert ineligible["ratios_to_reference"]["base"]["paired_median"] is None
    trials[0]["arms"].pop()
    (tmp_path / "status.json").write_text(json.dumps({"status": "complete", "arms_failed": 0,
                                                       "trials_total": 2, "results": trials}))
    with pytest.raises(ValueError, match="missing arm"):
        analyze(tmp_path, reference="ref", draws=10)
