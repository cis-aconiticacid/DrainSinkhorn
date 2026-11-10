"""FP64, per-instance reference and reproducible precision sample selection.

Run from the repository root, for example::

    python -m benchmarks.data.precision_reference \
      --artifact ../data/mot17/mot17_association_bucket_016.npz \
      --epsilon 0.05 --observed-csv observations.csv --output-csv reference.csv

``observations.csv`` has index,iterations,row_l1,column_l1 columns. A new
four-backend ``result.json`` or ``rank-00.json`` with per-instance quality is
accepted as well. Optional CSV
f and g columns contain JSON lists of backend potentials for plan comparison.
The index is the original zero-based artifact index, before any sharding.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def _logsumexp(value: np.ndarray, axis: int) -> np.ndarray:
    maximum = np.max(value, axis=axis, keepdims=True)
    return np.squeeze(maximum + np.log(np.exp(value - maximum).sum(axis=axis, keepdims=True)), axis=axis)


def centered_squared_cost(x: np.ndarray, y: np.ndarray, *, cost_scale: float = 1.0,
                          a: np.ndarray | None = None, b: np.ndarray | None = None) -> np.ndarray:
    """Build a cost in FP64 after translating both supports by one common center.

    Independent centering of the two supports changes cross-support distances.
    Converting the stored coordinates before calculating the center also avoids
    the large cancellation error of the FP32 norm/dot-product expression.
    """
    source = np.asarray(x, dtype=np.float64)
    target = np.asarray(y, dtype=np.float64)
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
        raise ValueError("source and target must be two-dimensional coordinates of matching dimension")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("coordinates must be finite")
    if not np.isfinite(cost_scale) or cost_scale <= 0:
        raise ValueError("cost_scale must be finite and positive")
    source_center = source.mean(axis=0) if a is None else np.average(source, axis=0, weights=np.asarray(a, dtype=np.float64))
    target_center = target.mean(axis=0) if b is None else np.average(target, axis=0, weights=np.asarray(b, dtype=np.float64))
    center = (source_center + target_center) * 0.5
    source = source - center
    target = target - center
    difference = source[:, None, :] - target[None, :, :]
    return float(cost_scale) * np.einsum("nmd,nmd->nm", difference, difference)


def cost_and_marginals(arrays: dict[str, np.ndarray], index: int, *, cost_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "cost" in arrays:
        cost = np.asarray(arrays["cost"][index], dtype=np.float64)
        n, m = cost.shape
        x = y = None
    elif "support_points" in arrays:
        x = y = arrays["support_points"]
        n, m = len(x), len(y)
    else:
        x = arrays["source_points"][index]
        y = arrays["target_points"][index]
        n, m = len(x), len(y)
    a = arrays["a"][index].astype(np.float64) if "a" in arrays else np.full(n, 1.0 / n)
    b = arrays["b"][index].astype(np.float64) if "b" in arrays else np.full(m, 1.0 / m)
    if (np.any(a < 0) or np.any(b < 0) or a.sum() <= 0 or b.sum() <= 0
            or not np.isclose(a.sum(), b.sum(), atol=1e-6)):
        raise ValueError(f"instance {index}: FP64 reference requires nonnegative balanced marginals")
    if x is not None:
        cost = centered_squared_cost(x, y, cost_scale=cost_scale, a=a, b=b)
    if cost.shape != (len(a), len(b)) or not np.isfinite(cost).all():
        raise ValueError(f"instance {index}: invalid cost shape or nonfinite cost")
    return cost, a, b


def plan_statistics(cost: np.ndarray, a: np.ndarray, b: np.ndarray, epsilon: float, f: np.ndarray, g: np.ndarray) -> dict[str, float | np.ndarray]:
    plan = np.exp((f[:, None] + g[None, :] - cost) / epsilon)
    return returned_plan_statistics(cost, a, b, plan)


def returned_plan_statistics(cost: np.ndarray, a: np.ndarray, b: np.ndarray, plan: np.ndarray) -> dict[str, float | np.ndarray]:
    """Audit a solver-returned plan; this function never reoptimizes it."""
    cost = np.asarray(cost, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    plan = np.asarray(plan, dtype=np.float64)
    if plan.shape != cost.shape or plan.shape != (len(a), len(b)):
        raise ValueError("returned plan and cost/marginal shapes disagree")
    if not np.isfinite(plan).all() or np.any(plan < 0):
        raise ValueError("returned plan must be finite and nonnegative")
    row_l1 = float(np.abs(plan.sum(axis=1) - a).sum())
    column_l1 = float(np.abs(plan.sum(axis=0) - b).sum())
    return {
        "plan": plan,
        "row_l1": row_l1,
        "column_l1": column_l1,
        "maximum_l1": max(row_l1, column_l1),
        "transport_cost": float((plan * cost).sum()),
    }


def solve_fp64(cost: np.ndarray, a: np.ndarray, b: np.ndarray, epsilon: float, *, tolerance: float = 1e-12, cap: int = 20000, check_every: int = 5) -> dict:
    if epsilon <= 0 or cap < 1 or check_every < 1:
        raise ValueError("epsilon, cap, and check_every must be positive")
    positive_a, positive_b = a > 0, b > 0
    if np.any(a < 0) or np.any(b < 0) or not positive_a.any() or not positive_b.any():
        raise ValueError("FP64 reference requires nonnegative marginals with positive total mass")
    sub_cost = cost[np.ix_(positive_a, positive_b)]
    log_a, log_b = np.log(a[positive_a]), np.log(b[positive_b])
    mass_gap = abs(float(a.sum() - b.sum()))
    effective_tolerance = max(tolerance, mass_gap + 1e-12)
    f_active = np.zeros_like(log_a)
    g_active = np.zeros_like(log_b)
    statistics = None
    for step in range(1, cap + 1):
        f_active = epsilon * (log_a - _logsumexp((g_active[None, :] - sub_cost) / epsilon, axis=1))
        g_active = epsilon * (log_b - _logsumexp((f_active[:, None] - sub_cost) / epsilon, axis=0))
        if step % check_every == 0 or step == cap:
            f = np.full_like(a, -np.inf)
            g = np.full_like(b, -np.inf)
            f[positive_a] = f_active
            g[positive_b] = g_active
            statistics = plan_statistics(cost, a, b, epsilon, f, g)
            if statistics["maximum_l1"] <= effective_tolerance:
                break
    return {"f": f, "g": g, "iterations": step,
            "converged": statistics["maximum_l1"] <= effective_tolerance,
            "mass_gap": mass_gap, "effective_tolerance": effective_tolerance, **statistics}


def select_indices(count: int, observations: dict[int, dict], *, sample_size: int, seed: int, padding: np.ndarray) -> list[int]:
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    rng = np.random.default_rng(seed)
    chosen: set[int] = set()
    valid = sorted(set(range(count)) & observations.keys()) if observations else list(range(count))
    if not valid:
        raise ValueError("no observation indices match the artifact")
    if observations:
        ordered = sorted(valid, key=lambda i: float(observations[i]["iterations"]))
        for band in np.array_split(ordered, 4):
            if len(band):
                chosen.add(int(rng.choice(band)))
        worst = sorted(valid, key=lambda i: max(float(observations[i]["row_l1"]), float(observations[i]["column_l1"])), reverse=True)
        chosen.update(worst[: min(8, max(1, sample_size // 4))])
    padded = [i for i in valid if padding[i]]
    if padded:
        chosen.add(padded[0])
        chosen.add(padded[-1])
        unpadded = [i for i in valid if not padding[i]]
        if unpadded:
            if observations:
                unpadded.sort(key=lambda i: max(float(observations[i]["row_l1"]),
                                                float(observations[i]["column_l1"])), reverse=True)
            chosen.update(unpadded[: min(4, len(unpadded))])
    target = min(count, max(sample_size, len(chosen)))
    remaining = sorted(set(valid) - chosen)
    if remaining and len(chosen) < target:
        chosen.update(map(int, rng.choice(remaining, size=min(target - len(chosen), len(remaining)), replace=False)))
    return sorted(chosen)


def read_observations(path: Path | None) -> dict[int, dict]:
    if path is None:
        return {}
    if path.suffix == ".json":
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema") == "drainsinkhorn_audit_v1":
            indices = record.get("artifact_indices")
            iterations = record.get("iterations")
            quality = record.get("per_instance") or {}
            if indices is None or iterations is None or any(
                len(values) != len(indices) for values in
                (iterations, quality.get("row_l1", []), quality.get("column_l1", []))
            ) or len(set(indices)) != len(indices) or any(value is None for value in iterations):
                raise ValueError(f"{path}: incomplete per-instance FP64 audit observations")
            return {int(index): {"index": int(index), "iterations": iterations[position],
                                 "row_l1": quality["row_l1"][position],
                                 "column_l1": quality["column_l1"][position]}
                    for position, index in enumerate(indices)}
        ranks = record.get("ranks", [record])
        result = {}
        for rank in ranks:
            instances = rank["samples"][0]["quality"].get("instances")
            if not instances or instances.get("iterations") is None:
                raise ValueError(f"{path}: no per-instance quality in first sample")
            world_size = int(rank.get("world_size", len(ranks)))
            rank_id = int(rank.get("rank", 0))
            for local_index, iterations in enumerate(instances["iterations"]):
                index = rank_id + local_index * world_size
                if index in result:
                    raise ValueError(f"{path}: duplicate artifact index {index}")
                result[index] = {"index": index, "iterations": iterations,
                                 "row_l1": instances["row_l1"][local_index],
                                 "column_l1": instances["column_l1"][local_index]}
        return result
    with path.open(newline="", encoding="utf-8") as handle:
        result = {}
        for row in csv.DictReader(handle):
            index = int(row["index"])
            if index in result:
                raise ValueError(f"{path}: duplicate artifact index {index}")
            result[index] = row
    return result


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_drain(arrays: dict[str, np.ndarray], indices: list[int], *, epsilon: float,
                source_root: Path, device_name: str, max_iterations: int, check_every: int) -> tuple[dict[int, dict], dict]:
    import torch

    from benchmarks.backends.drainsinkhorn import create_backend
    from benchmarks.core.protocol import SolveRequest

    device = torch.device(device_name)
    if "support_points" in arrays:
        support = torch.as_tensor(arrays["support_points"], device=device, dtype=torch.float32)
        x = y = support.unsqueeze(0).expand(len(indices), -1, -1)
        shared = True
    else:
        x = torch.as_tensor(arrays["source_points"][indices], device=device, dtype=torch.float32)
        y = torch.as_tensor(arrays["target_points"][indices], device=device, dtype=torch.float32)
        shared = False
    a = torch.as_tensor(arrays["a"][indices], device=device, dtype=torch.float32)
    b = torch.as_tensor(arrays["b"][indices], device=device, dtype=torch.float32)
    request = SolveRequest(a=a, b=b, x=x, y=y, epsilon=epsilon, shared_source=shared,
                           tolerance=1e-4, max_iterations=max_iterations, check_every=check_every)
    backend = create_backend({"source_root": str(source_root), "diagnostics": True}, device=device)
    solved = backend.solve(request)
    if solved.f is None or solved.g is None:
        raise ValueError("Drain probe did not return potentials")
    f = solved.f.detach().cpu().numpy().astype(np.float64)
    g = solved.g.detach().cpu().numpy().astype(np.float64)
    steps = solved.iterations_per_problem.detach().cpu().numpy().tolist()
    commit = subprocess.check_output(["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True).strip()
    metadata = {"source_root": str(source_root.resolve()), "source_commit": commit,
                "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                "backend": solved.metadata, "max_iterations": max_iterations, "check_every": check_every}
    return {index: {"f": f[position], "g": g[position], "iterations": steps[position]}
            for position, index in enumerate(indices)}, metadata


def run(*, artifact: Path, epsilon: float, output_csv: Path, observed_csv: Path | None, sample_size: int, seed: int, reference_tolerance: float, reference_cap: int,
        drain_source_root: Path | None = None, device: str = "cuda", max_iterations: int = 500, check_every: int = 5,
        cost_scale: float = 1.0, reference_state_dir: Path | None = None) -> list[dict]:
    with np.load(artifact, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    count = len(arrays["a"]) if "a" in arrays else len(arrays["source_points"])
    observed = read_observations(observed_csv)
    if "origin" in arrays and arrays["origin"].shape[1] >= 4 and "source_points" in arrays:
        padding = np.any(arrays["origin"][:, 2:4].astype(int) < arrays["source_points"].shape[1], axis=1)
    elif "a" in arrays and "source_points" in arrays:
        padding = np.any(arrays["a"] <= 1.1e-8, axis=1) | np.any(arrays["b"] <= 1.1e-8, axis=1)
    else:
        padding = np.zeros(count, dtype=bool)
    indices = select_indices(count, observed, sample_size=sample_size, seed=seed, padding=padding)
    drain, drain_metadata = ({}, None)
    if drain_source_root is not None:
        drain, drain_metadata = probe_drain(arrays, indices, epsilon=epsilon, source_root=drain_source_root,
                                            device_name=device, max_iterations=max_iterations, check_every=check_every)
    rows = []
    if reference_state_dir is not None:
        reference_state_dir.mkdir(parents=True, exist_ok=True)
    for index in indices:
        cost, a, b = cost_and_marginals(arrays, index, cost_scale=cost_scale)
        ref = solve_fp64(cost, a, b, epsilon, tolerance=reference_tolerance, cap=reference_cap)
        if reference_state_dir is not None:
            np.savez_compressed(reference_state_dir / f"reference_{index:06d}.npz",
                                f=ref["f"], g=ref["g"])
        item = {
            "index": index,
            "reference_protocol": "centered_fp64_cost_v1",
            "reference_solution_kind": "independent_fp64_log_domain_reoptimization",
            "origin": json.dumps(arrays["origin"][index].tolist()) if "origin" in arrays else "",
            "n": len(a), "m": len(b), "padding": bool(padding[index]),
            "reference_iterations": ref["iterations"], "reference_converged": ref["converged"],
            "input_mass_gap": ref["mass_gap"],
            "reference_effective_tolerance": ref["effective_tolerance"],
            "reference_row_l1": ref["row_l1"], "reference_column_l1": ref["column_l1"],
            "reference_transport_cost": ref["transport_cost"],
            "observed_iterations": observed.get(index, {}).get("iterations", ""),
            "observed_row_l1": observed.get(index, {}).get("row_l1", ""),
            "observed_column_l1": observed.get(index, {}).get("column_l1", ""),
            "drain_iterations": drain.get(index, {}).get("iterations", ""),
            "comparison_solution_kind": "",
            "comparison_row_l1": "", "comparison_column_l1": "",
            "plan_l1_to_reference": "", "plan_relative_l1_to_reference": "",
            "transport_cost_gap": "", "transport_cost_relative_error": "",
        }
        if index in drain:
            f, g = drain[index]["f"], drain[index]["g"]
        elif index in observed and observed[index].get("f") and observed[index].get("g"):
            f = np.asarray(json.loads(observed[index]["f"]), dtype=np.float64)
            g = np.asarray(json.loads(observed[index]["g"]), dtype=np.float64)
        else:
            f = g = None
        if f is not None and g is not None:
            peer = plan_statistics(cost, a, b, epsilon, f, g)
            item["comparison_solution_kind"] = "solver_returned_potentials_reconstructed_on_centered_fp64_cost"
            item["comparison_row_l1"] = peer["row_l1"]
            item["comparison_column_l1"] = peer["column_l1"]
            plan_gap = float(np.abs(peer["plan"] - ref["plan"]).sum())
            cost_gap = float(peer["transport_cost"] - ref["transport_cost"])
            item["plan_l1_to_reference"] = plan_gap
            item["plan_relative_l1_to_reference"] = plan_gap / float(ref["plan"].sum())
            item["transport_cost_gap"] = cost_gap
            if ref["transport_cost"] != 0:
                item["transport_cost_relative_error"] = abs(cost_gap) / abs(ref["transport_cost"])
        rows.append(item)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    reference_source_root = Path(__file__).resolve().parents[2]
    reference_code_commit = subprocess.check_output(
        ["git", "-C", str(reference_source_root), "rev-parse", "HEAD"], text=True
    ).strip()
    output_csv.with_suffix(".meta.json").write_text(json.dumps({
        "reference_protocol": "centered_fp64_cost_v1",
        "reference_code_commit": reference_code_commit,
        "reference_code_sha256": file_sha256(Path(__file__)),
        "numpy": np.__version__,
        "coordinate_definition": "stored coordinates converted to float64, one common midpoint of mass-weighted source and target centers, then squared differences",
        "explicit_cost_definition": "stored cost converted to float64 unchanged",
        "artifact": str(artifact.resolve()), "artifact_sha256": file_sha256(artifact),
        "observations": str(observed_csv.resolve()) if observed_csv else None,
        "epsilon": epsilon, "cost_scale": cost_scale, "sample_size": sample_size,
        "actual_samples": len(rows), "indices": indices, "seed": seed,
        "reference_tolerance": reference_tolerance, "reference_cap": reference_cap,
        "drain": drain_metadata, "reference_state_dir": str(reference_state_dir.resolve()) if reference_state_dir else None,
        "command": sys.argv,
    }, indent=2, default=str) + "\n", encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--epsilon", required=True, type=float)
    parser.add_argument("--cost-scale", type=float, default=1.0)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--observations", "--observed-csv", dest="observed_csv", type=Path)
    parser.add_argument("--sample-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260922)
    parser.add_argument("--reference-tolerance", type=float, default=1e-12)
    parser.add_argument("--reference-cap", type=int, default=20000)
    parser.add_argument("--reference-state-dir", type=Path)
    parser.add_argument("--drain-source-root", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-iterations", type=int, default=500)
    parser.add_argument("--check-every", type=int, default=5)
    args = parser.parse_args()
    run(artifact=args.artifact, epsilon=args.epsilon, output_csv=args.output_csv, observed_csv=args.observed_csv, sample_size=args.sample_size, seed=args.seed, reference_tolerance=args.reference_tolerance, reference_cap=args.reference_cap,
        drain_source_root=args.drain_source_root, device=args.device, max_iterations=args.max_iterations, check_every=args.check_every,
        cost_scale=args.cost_scale, reference_state_dir=args.reference_state_dir)


if __name__ == "__main__":
    main()
