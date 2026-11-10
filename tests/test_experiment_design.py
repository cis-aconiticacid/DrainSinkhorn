"""CPU fixture checks for precision and experiment-input design."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from benchmarks.bench_solve import _read_manifest
from benchmarks.data.precision_reference import read_observations
from benchmarks.data.precision_reference import run as reference_run
from benchmarks.data.precision_reference import solve_fp64
from benchmarks.data.prepare_experiment_design import export_pilot, prepare, prepare_pilot
from benchmarks.data.regroup_instances import grouped_indices, run as regroup_run
from benchmarks.data.scope_sweep import cap_manifest, scope_manifest
from benchmarks.export.summarize_design import summarize
from benchmarks.workloads.prepared_geometry import build_request


BASE = Path("benchmarks/data/templates/manifest.real.template.json")


class ExperimentDesignTests(unittest.TestCase):
    def test_fp64_closed_form_and_conservation(self) -> None:
        a = np.asarray([0.2, 0.8], dtype=np.float64)
        b = np.asarray([0.3, 0.7], dtype=np.float64)
        result = solve_fp64(np.zeros((2, 2)), a, b, 0.05)
        np.testing.assert_allclose(result["plan"], np.outer(a, b), atol=1e-14)
        self.assertTrue(result["converged"])
        self.assertLessEqual(result["maximum_l1"], 1e-12)

    def test_fp64_zero_mass_matches_deleted_support(self) -> None:
        cost = np.asarray([[0.0, 1.0, 0.3], [0.4, 0.2, 0.7], [0.1, 0.6, 0.0]])
        a = np.asarray([0.4, 0.0, 0.6])
        b = np.asarray([0.3, 0.7, 0.0])
        full = solve_fp64(cost, a, b, 0.2)
        reduced = solve_fp64(cost[np.ix_([0, 2], [0, 1])], a[[0, 2]], b[[0, 1]], 0.2)
        self.assertTrue(full["converged"])
        self.assertTrue(np.isneginf(full["f"][1]))
        self.assertTrue(np.isneginf(full["g"][2]))
        np.testing.assert_allclose(full["plan"][np.ix_([0, 2], [0, 1])], reduced["plan"], atol=1e-14)
        np.testing.assert_array_equal(full["plan"][1], 0)
        np.testing.assert_array_equal(full["plan"][:, 2], 0)

    def test_reference_sampling_includes_bad_residual_and_padding(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            artifact = directory / "input.npz"
            coordinates = np.broadcast_to(np.asarray([[0.0], [1.0]], dtype=np.float32), (12, 2, 1)).copy()
            mass = np.broadcast_to(np.asarray([0.5, 0.5], dtype=np.float32), (12, 2)).copy()
            mass[-1] = [1 - 1e-8, 1e-8]
            np.savez_compressed(artifact, source_points=coordinates, target_points=coordinates,
                                a=mass, b=mass, provenance_json=np.asarray("{}"))
            observed = directory / "observed.csv"
            with observed.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["index", "iterations", "row_l1", "column_l1"])
                writer.writeheader()
                writer.writerows({"index": i, "iterations": i + 1,
                                  "row_l1": 0.1 if i == 7 else 0.0, "column_l1": 0.0} for i in range(12))
            rows = reference_run(artifact=artifact, epsilon=0.05, output_csv=directory / "reference.csv",
                                 observed_csv=observed, sample_size=8, seed=4,
                                 reference_tolerance=1e-9, reference_cap=200)
            self.assertIn(7, {row["index"] for row in rows})
            self.assertTrue(next(row for row in rows if row["index"] == 11)["padding"])
            self.assertTrue(all(row["reference_converged"] for row in rows))

    def test_regroup_preserves_exact_pool_and_epsilon(self) -> None:
        depth = {i: float(i) for i in range(16)}
        groups = grouped_indices(list(range(16)), depth, 4, 3)
        for batches in groups.values():
            self.assertEqual(sorted(i for batch in batches for i in batch), list(range(16)))
            self.assertTrue(all(len(batch) == 4 for batch in batches))
        homogeneous_spread = np.mean([np.ptp([depth[i] for i in batch]) for batch in groups["homogeneous"]])
        heterogeneous_spread = np.mean([np.ptp([depth[i] for i in batch]) for batch in groups["heterogeneous"]])
        self.assertLess(homogeneous_spread, heterogeneous_spread)

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            artifact = directory / "input.npz"
            points = np.zeros((16, 2, 4), dtype=np.float32)
            weights = np.full((16, 2), 0.5, dtype=np.float32)
            np.savez_compressed(artifact, source_points=points, target_points=points, a=weights,
                                b=weights, origin=np.asarray([["seq", str(i), "2", "2"] for i in range(16)]),
                                provenance_json=np.asarray('{"task":"fixture"}'))
            observed = directory / "observed.csv"
            with observed.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["index", "iterations", "row_l1", "column_l1"])
                writer.writeheader()
                writer.writerows({"index": i, "iterations": i + 1, "row_l1": 0, "column_l1": 0} for i in range(16))
            manifest = regroup_run(artifact=artifact, observed_csv=observed, base_manifest=BASE,
                                   task_id="mot17_bucket016", output_dir=directory / "batches",
                                   manifest_out=directory / "a3.json", group_size=4, pool_size=16, seed=3)
            self.assertEqual(len(manifest["tasks"]), 12)
            self.assertEqual({task["config"]["epsilon"] for task in manifest["tasks"]}, {0.05})
            self.assertEqual({task["config"]["max_iterations"] for task in manifest["tasks"]}, {500})

    def test_observation_indices_recover_fixed_work_shards(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            ranks = []
            for rank in (0, 1):
                ranks.append({"rank": rank, "world_size": 2,
                              "samples": [{"quality": {"instances": {
                                  "iterations": [5 + rank, 7 + rank], "row_l1": [0.0, 0.0],
                                  "column_l1": [0.0, 0.0]}}}]})
            path.write_text(json.dumps({"ranks": ranks}), encoding="utf-8")
            observed = read_observations(path)
            self.assertEqual(sorted(observed), [0, 1, 2, 3])
            self.assertEqual(observed[3]["iterations"], 8)

    def test_cap_and_scope_manifest_inputs(self) -> None:
        base = json.loads(BASE.read_text(encoding="utf-8"))
        cap = cap_manifest(base)
        self.assertEqual(len(cap["tasks"]), 12)
        self.assertEqual({task["config"]["max_iterations"] for task in cap["tasks"]}, {500, 1000, 2000, 4000})
        self.assertEqual({task["config"]["epsilon"] for task in cap["tasks"]}, {0.01, 0.05})
        with tempfile.TemporaryDirectory() as temporary:
            scope = scope_manifest(base, Path(temporary), epsilon=0.05, seed=8)
            self.assertEqual(len(scope["tasks"]), 12)
            edge = next(task for task in scope["tasks"] if "n32_m64" in task["id"])
            with np.load(edge["config"]["artifact"], allow_pickle=False) as loaded:
                self.assertEqual(loaded["source_points"].shape, (64, 32, 4))
                self.assertEqual(loaded["target_points"].shape, (64, 64, 4))
                np.testing.assert_allclose(loaded["a"].sum(axis=1), 1, atol=1e-6)
            request = build_request(edge["config"], device=torch.device("cpu"), rank=0, world_size=1)
            request.validate()
            self.assertEqual(request.metadata["task"], "synthetic_scope_probe")
            for name, manifest in (("cap", cap), ("scope", scope)):
                path = Path(temporary) / f"{name}.json"
                path.write_text(json.dumps(manifest), encoding="utf-8")
                self.assertEqual(len(_read_manifest(path)["tasks"]), len(manifest["tasks"]))

    def test_cap_summary_preserves_strict_quality_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            manifest = {"repeat": 2, "backends": [{"id": "drainsinkhorn_after"}, {"id": "pot_native"}],
                        "tasks": [{"id": "mot17_bucket016__cap0500",
                                   "config": {"strict_quality_tolerance": 0.002}}]}
            manifest_path = directory / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            root = directory / "results"
            for block, maximum in enumerate((0.001, 0.003)):
                for backend in ("drainsinkhorn_after", "pot_native"):
                    path = root / f"mot17_bucket016__cap0500__g1__repeat-{block:02d}" / backend / "result.json"
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps({"median_makespan_seconds": 0.01,
                                                "ranks": [{"samples": [{"quality": {"maximum_marginal_l1": maximum}}]}]}),
                                    encoding="utf-8")
            output = directory / "cap.csv"
            summarize("cap", root, manifest_path, output)
            with output.open(newline="", encoding="utf-8") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["strict_pass_all_blocks"], "False")
            self.assertEqual(row["eligible"], "False")
            self.assertAlmostEqual(float(row["strict_gate"]), 0.002)
            self.assertAlmostEqual(float(row["maximum_l1"]), 0.003)
            with output.with_suffix(".paired.csv").open(newline="", encoding="utf-8") as handle:
                paired = next(csv.DictReader(handle))
            self.assertEqual(paired["eligible"], "False")
            self.assertEqual(paired["pot_over_drain"], "")

    def test_scope_summary_excludes_failed_quality_ratio(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            artifact = directory / "scope.npz"
            np.savez_compressed(artifact, provenance_json=np.asarray(json.dumps({
                "batch": 1, "n": 16, "m": 16, "dimension": 4})))
            manifest = {"repeat": 1, "backends": [{"id": "drainsinkhorn_after"}, {"id": "pot_native"}],
                        "tasks": [{"id": "scope_fixture", "config": {
                            "artifact": str(artifact), "quality_tolerance": 0.002}}]}
            manifest_path = directory / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            root = directory / "results"
            for backend, maximum in (("drainsinkhorn_after", 0.003), ("pot_native", 0.001)):
                path = root / "scope_fixture__g1__repeat-00" / backend / "result.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"median_makespan_seconds": 0.01,
                                            "ranks": [{"samples": [{"quality": {
                                                "maximum_marginal_l1": maximum}}]}]}), encoding="utf-8")
            output = directory / "scope.csv"
            summarize("scope", root, manifest_path, output)
            with output.open(newline="", encoding="utf-8") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["eligible"], "False")
            self.assertEqual(row["pot_over_drain"], "")

    def test_unified_preparation_dry_run_and_host_local_commands(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            observations = root / "observations"
            observations.mkdir()
            fixture = np.zeros((8, 2, 4), dtype=np.float32)
            masses = np.full((8, 2), 0.5, dtype=np.float32)
            inputs = {
                "domdec_tile04": data / "domain_decomposition" / "domain_decomposition_tile_04.npz",
                "mot17_bucket016": data / "mot17" / "mot17_association_bucket_016.npz",
                "mot17_bucket032": data / "mot17" / "mot17_association_bucket_032.npz",
            }
            for task_id, path in inputs.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                if task_id.startswith("domdec"):
                    np.savez_compressed(path, a=masses, b=masses,
                                        support_points=np.zeros((2, 2), dtype=np.float32),
                                        provenance_json=np.asarray('{"task":"fixture"}'))
                else:
                    np.savez_compressed(path, a=masses, b=masses, source_points=fixture,
                                        target_points=fixture, provenance_json=np.asarray('{"task":"fixture"}'))
                with (observations / f"{task_id}.csv").open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["index", "iterations", "row_l1", "column_l1"])
                    writer.writeheader()
                    writer.writerows({"index": i, "iterations": i + 1,
                                      "row_l1": 0.0, "column_l1": 0.0} for i in range(8))
            pilot = prepare_pilot(artifact_dir=data, output_dir=root / "pilot", bench_root=root,
                                  campaign_prefix="fixture", task_ids=tuple(inputs))
            pilot_manifest = _read_manifest(Path(pilot["manifest"]))
            self.assertEqual(len(pilot_manifest["backends"]), 1)
            self.assertEqual(pilot_manifest["inner_repeat"], 1)
            pilot_results = root / "results" / "fixture_pilot"
            for task in pilot_manifest["tasks"]:
                path = pilot_results / f"{task['id']}__g1__repeat-00" / "drainsinkhorn_after" / "result.json"
                path.parent.mkdir(parents=True)
                passed = task["id"] != "mot17_bucket016"
                path.write_text(json.dumps({"ranks": [{"rank": 0, "world_size": 1,
                    "task_config": task["config"], "controller_source": {"git_commit": "fixture"},
                    "backend_source": {"git_commit": "fixture"},
                    "samples": [{"quality": {"quality_pass": passed, "instances": {
                        "iterations": list(range(1, 9)), "row_l1": [0.0] * 8,
                        "column_l1": [0.0] * 8}}}]}]}), encoding="utf-8")
            exported = export_pilot(results_root=pilot_results, observations_dir=root / "exported",
                                    task_ids=tuple(inputs))
            self.assertEqual(len(exported["exported"]), 3)
            self.assertEqual(len(read_observations(root / "exported" / "mot17_bucket016.csv")), 8)
            sidecar = json.loads((root / "exported" / "mot17_bucket016.meta.json").read_text(encoding="utf-8"))
            self.assertIs(sidecar["strict_quality_pass"], False)
            output = root / "design"
            arguments = dict(artifact_dir=data, observations_dir=observations, output_dir=output,
                             bench_root=root, campaign_prefix="fixture", task_ids=tuple(inputs),
                             group_size=2, pool_size=8, seed=4)
            plan = prepare(**arguments, dry_run=True)
            self.assertEqual(plan["mode"], "dry-run")
            self.assertEqual(len(plan["commands"]), 5)
            self.assertFalse(output.exists())
            plan = prepare(**arguments, dry_run=False)
            self.assertEqual(len(plan["manifests"]), 5)
            commands = json.loads((output / "commands.json").read_text(encoding="utf-8"))
            self.assertEqual(len(commands["commands"]), 5)
            cap = _read_manifest(Path(plan["manifests"]["cap"]))
            self.assertEqual(Path(cap["tasks"][0]["config"]["artifact"]), inputs["domdec_tile04"])
            self.assertEqual(cap["tasks"][0]["config"]["quality_tolerance"], 2.0)
            a3 = _read_manifest(Path(plan["manifests"]["a3_domdec_tile04"]))
            self.assertEqual({item["id"] for item in a3["backends"]}, set(("resident_active", "resident_static_checked", "pot_native")))


if __name__ == "__main__":
    unittest.main()
