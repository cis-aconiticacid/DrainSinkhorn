"""Prepare shared-cost local histogram pools from official domain-decomposition data."""

from __future__ import annotations

import argparse
import json
import pickle
import urllib.request
from pathlib import Path

import numpy as np


UPSTREAM_REF = "13f02ea946c6d66ae430be485a9526d6784448fa"
RAW_ROOT = (
    "https://raw.githubusercontent.com/OTGroupGoe/DomainDecomposition/"
    f"{UPSTREAM_REF}/examples/data"
)


def _download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(url, path)


def _load_histogram(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        value = pickle.load(handle)
    shape = tuple(int(item) for item in value["shape"])
    return np.asarray(value["mu"], dtype=np.float64).reshape(shape)


def _local_support(tile_size: int) -> np.ndarray:
    axis = np.linspace(0.0, 1.0, tile_size, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    return np.stack((xx.ravel(), yy.ravel()), axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--tile-sizes", type=int, nargs="+", default=(4, 8, 16))
    parser.add_argument("--targets", type=int, default=9)
    parser.add_argument("--mass-floor", type=float, default=1e-8)
    args = parser.parse_args()

    paths = []
    for index in range(args.targets + 1):
        name = f"f-{index:03d}-{args.image_size}.pickle"
        path = args.cache_dir / name
        _download(f"{RAW_ROOT}/{name}", path)
        paths.append(path)
    images = [_load_histogram(path) for path in paths]
    source = images[0]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for tile_size in args.tile_sizes:
        if source.shape[0] % tile_size or source.shape[1] % tile_size:
            raise ValueError(f"tile size {tile_size} does not divide image shape {source.shape}")
        a_values, b_values, origins = [], [], []
        for target_index, target in enumerate(images[1:], start=1):
            for row in range(0, source.shape[0], tile_size):
                for column in range(0, source.shape[1], tile_size):
                    a = source[row : row + tile_size, column : column + tile_size].ravel()
                    b = target[row : row + tile_size, column : column + tile_size].ravel()
                    if a.sum() <= 0 or b.sum() <= 0:
                        continue
                    a = a + args.mass_floor
                    b = b + args.mass_floor
                    a_values.append((a / a.sum()).astype(np.float32))
                    b_values.append((b / b.sum()).astype(np.float32))
                    origins.append((target_index, row, column))
        provenance = {
            "schema": "drainsinkhorn_prepared_task_v1",
            "task": "domain_decomposition_tile_pool",
            "upstream_repository": "https://github.com/OTGroupGoe/DomainDecomposition",
            "upstream_ref": UPSTREAM_REF,
            "upstream_example": (
                "https://github.com/OTGroupGoe/DomainDecomposition/blob/"
                f"{UPSTREAM_REF}/README.md#examples"
            ),
            "source_files": [f"{RAW_ROOT}/{path.name}" for path in paths],
            "image_size": args.image_size,
            "tile_size": tile_size,
            "mass_floor": args.mass_floor,
            "cost_representation": (
                "shared squared-Euclidean support; C_ij=||support_i-support_j||^2"
            ),
            "scope_note": (
                "Real official histogram values partitioned into local shared-grid OT instances. "
                "This is a controlled tile-pool proxy, not a trace of the upstream solver's "
                "internal domain-decomposition state."
            ),
        }
        output = args.output_dir / f"domain_decomposition_tile_{tile_size:02d}.npz"
        np.savez_compressed(
            output,
            a=np.asarray(a_values, dtype=np.float32),
            b=np.asarray(b_values, dtype=np.float32),
            support_points=_local_support(tile_size),
            origin=np.asarray(origins, dtype=np.int32),
            provenance_json=np.asarray(json.dumps(provenance, sort_keys=True)),
        )


if __name__ == "__main__":
    main()
