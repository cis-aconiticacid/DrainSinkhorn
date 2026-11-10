"""Build a derived combined view of complete final campaign shards.

The solver runs stay in their original directories.  The resulting directory
contains a derived status.json and links (or copies) to each trial directory,
so the existing strict exporter can analyze all seven cells together.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def combine(manifest_path: Path, shards: list[Path], output: Path,
            expected_commit: str,
            *, copy_trials: bool = False) -> Path:
    manifest_path = manifest_path.resolve(strict=True)
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    tasks = [task["id"] for task in manifest["tasks"]]
    expected = set(tasks)
    repeat = int(manifest["repeat"])
    if not expected or len(expected) != len(tasks) or repeat < 1:
        raise ValueError("manifest needs unique tasks and a positive repeat count")
    if len(shards) != len(expected):
        raise ValueError(f"expected {len(expected)} shards, got {len(shards)}")
    resolved = [path.resolve(strict=True) for path in shards]
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"combined output already exists: {output}")
    if any(output == path or path in output.parents for path in resolved):
        raise ValueError("combined output must be outside every source shard")

    trials = []
    seen_tasks: set[str] = set()
    seen_trials: set[str] = set()
    provenance = []
    identities: set[tuple[str, str, str, str, str]] = set()
    for shard in resolved:
        status_path = shard / "status.json"
        raw = status_path.read_bytes()
        status = json.loads(raw)
        if status.get("status") != "complete" or status.get("arms_failed", 0):
            raise ValueError(f"incomplete shard: {shard}")
        if status.get("outer_repeat") != repeat or status.get("trials_total") != repeat:
            raise ValueError(f"shard needs {repeat} paired blocks: {shard}")
        block = status.get("results", [])
        if len(block) != repeat:
            raise ValueError(f"missing trial records: {shard}")
        task_ids = {trial["task"] for trial in block}
        if len(task_ids) != 1 or not task_ids <= expected or seen_tasks & task_ids:
            raise ValueError(f"duplicate or unexpected task: {shard}: {task_ids}")
        seen_tasks.update(task_ids)
        if {int(trial["repeat_index"]) for trial in block} != set(range(repeat)):
            raise ValueError(f"incomplete repeat indices: {shard}")
        for trial in block:
            trial_id = trial["id"]
            if Path(trial_id).name != trial_id or trial_id in (".", ".."):
                raise ValueError(f"unsafe trial ID: {trial_id}")
            if trial_id in seen_trials:
                raise ValueError(f"duplicate trial ID: {trial_id}")
            seen_trials.add(trial_id)
            for arm in trial["arms"]:
                result_path = shard / trial_id / arm["backend"] / "result.json"
                if not result_path.is_file():
                    raise FileNotFoundError(f"missing raw arm: {result_path}")
                result = json.loads(result_path.read_text(encoding="utf-8"))
                if result.get("status") != "complete" or len(result.get("ranks", [])) != 1:
                    raise ValueError(f"incomplete single-GPU raw arm: {result_path}")
                rank = result["ranks"][0]
                source_commit = rank["controller_source"]["git_commit"]
                if source_commit != expected_commit:
                    raise ValueError(f"source commit mismatch in {result_path}: {source_commit}")
                identities.add((source_commit, rank["device"], rank["torch"],
                                rank["torch_cuda"], str(rank["nccl"])))
            trials.append((shard, trial))
        provenance.append({
            "task": next(iter(task_ids)), "source": str(shard),
            "status_sha256": hashlib.sha256(raw).hexdigest(),
        })
    if seen_tasks != expected:
        raise ValueError(f"missing tasks: {sorted(expected - seen_tasks)}")
    if len(identities) != 1:
        raise ValueError(f"mixed device or software identities: {identities}")

    output.mkdir(parents=True)
    for shard, trial in trials:
        target = output / trial["id"]
        source = shard / trial["id"]
        if copy_trials:
            shutil.copytree(source, target)
        else:
            target.symlink_to(source, target_is_directory=True)
    combined = {
        "schema": "drainsinkhorn_final_shards_combined_view_v1",
        "status": "complete", "arms_failed": 0, "outer_repeat": repeat,
        "trials_total": len(trials),
        "results": [trial for _, trial in trials],
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "controller_source_commit": expected_commit,
        "source_device_software_identity": list(next(iter(identities))),
        "source_shards": provenance,
    }
    (output / "status.json").write_text(
        json.dumps(combined, indent=2) + "\n", encoding="utf-8"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("output", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--copy-trials", action="store_true",
                        help="copy raw trials when directory symlinks are unavailable")
    args = parser.parse_args()
    result = combine(args.manifest, args.shards, args.output,
                     args.source_commit,
                     copy_trials=args.copy_trials)
    print(result)


if __name__ == "__main__":
    main()
