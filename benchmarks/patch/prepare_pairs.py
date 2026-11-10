"""Select 3DMatch test pairs and write their fragments in GeoTransformer's input format.

Pairs: the first PER_SCENE pairs of each scene in GeoTransformer's data/3DMatch/metadata/3DMatch.pkl order
(1623 pairs, 8 scenes). Fragments: 3DMatch test fragments from the PREDATOR zip (raw/3dmatch/test/<scene>/
fragments/cloud_bin_<i>.ply), voxel-downsampled at 2.5 cm by voxel centroid, as PREDATOR did for its .pth
files, and saved as float32 numpy arrays with torch.save (the format GeoTransformer's loader reads).
Usage: python prepare_pairs.py OUT_DIR [PER_SCENE]
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

VOXEL = 0.025
HERE = Path(__file__).parent


def read_ply(path):
    data = path.read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode()
    assert "binary_little_endian" in header and "property float x" in header
    count = int(next(l for l in header.splitlines() if l.startswith("element vertex")).split()[-1])
    props = [l for l in header.splitlines() if l.startswith("property")]
    assert props == ["property float x", "property float y", "property float z"], props
    return np.frombuffer(data, dtype="<f4", count=3 * count, offset=end).reshape(count, 3)


def voxel_centroids(points, size):
    keys = np.floor(points / size).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((counts.size, 3))
    np.add.at(sums, inverse.reshape(-1), points)
    return (sums / counts[:, None]).astype(np.float32)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    per_scene = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    source = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE  # holds 3DMatch.pkl and raw/3dmatch/test
    pairs = pickle.load(open(source / "3DMatch.pkl", "rb"))
    chosen, taken = [], {}
    for index, pair in enumerate(pairs):
        scene = pair["scene_name"]
        if taken.get(scene, 0) < per_scene:
            taken[scene] = taken.get(scene, 0) + 1
            chosen.append(index)
    fragments = sorted({pairs[i][k] for i in chosen for k in ("pcd0", "pcd1")})
    sizes = {}
    for name in fragments:
        _, scene, file = name.split("/")
        points = read_ply(source / "raw/3dmatch/test" / scene / "fragments" / file.replace(".pth", ".ply"))
        down = voxel_centroids(points, VOXEL)
        target = out / "data/test" / scene / file
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(down, target)
        sizes[name] = [int(points.shape[0]), int(down.shape[0])]
    manifest = {"source_metadata": "GeoTransformer data/3DMatch/metadata/3DMatch.pkl (1623 pairs)",
                "rule": f"first {per_scene} pairs of each scene in metadata order", "voxel_m": VOXEL,
                "pair_indices": chosen, "fragments": sizes}
    (out / "pairs.json").write_text(json.dumps(manifest, indent=1))
    print(len(chosen), "pairs,", len(fragments), "fragments")
