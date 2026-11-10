"""Create an auditable read-only view of compatible one-task final manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def merge(paths: list[Path], output: Path) -> dict:
    if len(paths) < 2 or output.exists():
        raise ValueError("need multiple manifests and a new output path")
    common_keys = ("schema", "warmup", "repeat", "gpu_counts", "backends")
    common = None
    tasks = []
    sources = []
    for path in paths:
        raw = path.read_bytes()
        manifest = json.loads(raw)
        if len(manifest.get("tasks", [])) != 1:
            raise ValueError(f"expected one task in {path}")
        current = {key: manifest[key] for key in common_keys}
        if common is None:
            common = current
        elif current != common:
            raise ValueError(f"incompatible manifest protocol/backends: {path}")
        task = manifest["tasks"][0]
        if task["id"] in {item["id"] for item in tasks}:
            raise ValueError(f"duplicate task: {task['id']}")
        tasks.append(task)
        sources.append({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
                        "task": task["id"]})
    assert common is not None
    merged = {**common, "tasks": sorted(tasks, key=lambda item: item["id"]),
              "derived_view": True, "source_manifests": sorted(sources, key=lambda item: item["task"])}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("manifests", type=Path, nargs="+")
    args = parser.parse_args()
    merged = merge(args.manifests, args.output)
    print(f"merged {len(merged['tasks'])} final tasks")


if __name__ == "__main__":
    main()
