"""Prepare geometric adjacent-frame OT batches from MOT17 detections."""

from __future__ import annotations

import argparse
import configparser
import csv
import io
import json
import math
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


DATA_URL = "https://motchallenge.net/data/MOT17Labels.zip"


def _download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(url, path)


def _sequence_members(zipped: zipfile.ZipFile) -> list[str]:
    return sorted(
        name
        for name in zipped.namelist()
        if name.endswith("-FRCNN/det/det.txt") and "/train/" in f"/{name}"
    )


def _dimensions(zipped: zipfile.ZipFile, detection_member: str) -> tuple[int, int]:
    prefix = detection_member.rsplit("/det/det.txt", 1)[0]
    member = f"{prefix}/seqinfo.ini"
    parser = configparser.ConfigParser()
    parser.read_string(zipped.read(member).decode("utf-8"))
    return parser.getint("Sequence", "imWidth"), parser.getint("Sequence", "imHeight")


def _frames(
    zipped: zipfile.ZipFile, member: str, width: int, height: int
) -> dict[int, list[tuple[float, np.ndarray]]]:
    frames: dict[int, list[tuple[float, np.ndarray]]] = defaultdict(list)
    stream = io.TextIOWrapper(zipped.open(member), encoding="utf-8")
    for row in csv.reader(stream):
        frame = int(float(row[0]))
        left, top, box_width, box_height = map(float, row[2:6])
        confidence = float(row[6])
        if confidence <= 0 or box_width <= 0 or box_height <= 0:
            continue
        feature = np.asarray(
            (
                (left + 0.5 * box_width) / width,
                (top + 0.5 * box_height) / height,
                0.5 * math.log(box_width / width),
                0.5 * math.log(box_height / height),
            ),
            dtype=np.float32,
        )
        frames[frame].append((confidence, feature))
    return frames


def _marginal(real_size: int, bucket: int, floor: float) -> np.ndarray:
    padding = bucket - real_size
    value = np.full(bucket, floor, dtype=np.float64)
    value[:real_size] = (1.0 - padding * floor) / real_size
    return value.astype(np.float32)


def _padded_points(points: np.ndarray, bucket: int) -> np.ndarray:
    padded = np.empty((bucket, 4), dtype=np.float32)
    padded[: points.shape[0]] = points
    for index in range(points.shape[0], bucket):
        phase = (index + 1.0) / (bucket + 1.0)
        padded[index] = (2.0 + phase, 2.0 - phase, 1.0 + phase, -1.0 - phase)
    return padded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--source-zip", type=Path)
    parser.add_argument("--buckets", type=int, nargs="+", default=(16, 32, 64, 128))
    parser.add_argument("--padding-mass-floor", type=float, default=1e-8)
    parser.add_argument("--max-pairs-per-bucket", type=int, default=8192)
    parser.add_argument("--window-points", type=int, default=1024)
    parser.add_argument("--window-stride", type=int, default=512)
    parser.add_argument("--window-pairs", type=int, default=64)
    args = parser.parse_args()

    archive = args.source_zip or args.cache_dir / "MOT17Labels.zip"
    if args.source_zip is None:
        _download(DATA_URL, archive)
    bucket_data: dict[
        int,
        list[
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                tuple[str, int, int, int],
            ]
        ],
    ] = {
        bucket: [] for bucket in args.buckets
    }
    window_data: list[tuple[np.ndarray, np.ndarray, tuple[str, int]]] = []
    with zipfile.ZipFile(archive) as zipped:
        for member in _sequence_members(zipped):
            width, height = _dimensions(zipped, member)
            frames = _frames(zipped, member, width, height)
            sequence = member.split("/")[-3]
            ordered = np.asarray(
                [
                    item[1]
                    for frame in sorted(frames)
                    for item in sorted(
                        frames[frame], key=lambda value: value[0], reverse=True
                    )
                ],
                dtype=np.float32,
            )
            step = args.window_points
            for start in range(
                0, ordered.shape[0] - 2 * step + 1, args.window_stride
            ):
                if len(window_data) >= args.window_pairs:
                    break
                window_data.append(
                    (
                        ordered[start : start + step],
                        ordered[start + step : start + 2 * step],
                        (sequence, start),
                    )
                )
            for frame in sorted(frames):
                if frame + 1 not in frames:
                    continue
                left = sorted(frames[frame], key=lambda item: item[0], reverse=True)
                right = sorted(frames[frame + 1], key=lambda item: item[0], reverse=True)
                required = max(len(left), len(right))
                bucket = next((value for value in args.buckets if required <= value), None)
                if (
                    bucket is None
                    or len(bucket_data[bucket]) >= args.max_pairs_per_bucket
                ):
                    continue
                x = np.asarray([item[1] for item in left], dtype=np.float32)
                y = np.asarray([item[1] for item in right], dtype=np.float32)
                a = _marginal(len(left), bucket, args.padding_mass_floor)
                b = _marginal(len(right), bucket, args.padding_mass_floor)
                bucket_data[bucket].append(
                    (
                        _padded_points(x, bucket),
                        _padded_points(y, bucket),
                        a,
                        b,
                        (sequence, frame, len(left), len(right)),
                    )
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for bucket, records in bucket_data.items():
        if not records:
            continue
        provenance = {
            "schema": "drainsinkhorn_prepared_task_v1",
            "task": "mot17_adjacent_frame_association",
            "dataset_page": "https://motchallenge.net/data/MOT17/",
            "dataset_url": DATA_URL,
            "detector": "FRCNN",
            "bucket_size": bucket,
            "padding_mass_per_point": args.padding_mass_floor,
            "geometry": (
                "squared Euclidean on [center_x, center_y, 0.5*log_width, "
                "0.5*log_height]"
            ),
            "padding_geometry": (
                "deterministic out-of-range coordinates with the configured mass floor; "
                "padding points are negligible-mass placeholders"
            ),
            "scope_note": (
                "Real MOT17 public detections with a documented geometric association cost; "
                "this is not a dump of the 2025 neural association model's learned scores."
            ),
        }
        output = args.output_dir / f"mot17_association_bucket_{bucket:03d}.npz"
        np.savez_compressed(
            output,
            source_points=np.asarray([item[0] for item in records], dtype=np.float32),
            target_points=np.asarray([item[1] for item in records], dtype=np.float32),
            a=np.asarray([item[2] for item in records], dtype=np.float32),
            b=np.asarray([item[3] for item in records], dtype=np.float32),
            origin=np.asarray([item[4] for item in records]),
            provenance_json=np.asarray(json.dumps(provenance, sort_keys=True)),
        )

    if len(window_data) < args.window_pairs:
        raise ValueError(
            f"MOT17 produced {len(window_data)} detection-window pairs, "
            f"fewer than requested {args.window_pairs}"
        )
    window_provenance = {
        "schema": "drainsinkhorn_prepared_task_v1",
        "task": "mot17_adjacent_detection_windows",
        "dataset_page": "https://motchallenge.net/data/MOT17/",
        "dataset_url": DATA_URL,
        "detector": "FRCNN",
        "instances": args.window_pairs,
        "points_per_window": args.window_points,
        "window_stride": args.window_stride,
        "feature": (
            "normalized center x/y and 0.5 times log normalized width/height"
        ),
        "scope_note": (
            "Each pair contains consecutive non-overlapping detection windows; pair "
            "starts use the configured stride. This distribution-comparison workload "
            "is derived from MOT17; it is not an upstream tracking model's learned "
            "association layer."
        ),
    }
    np.savez_compressed(
        args.output_dir / f"mot17_window_b{args.window_pairs}_n{args.window_points}.npz",
        source_points=np.asarray([item[0] for item in window_data], dtype=np.float32),
        target_points=np.asarray([item[1] for item in window_data], dtype=np.float32),
        origin=np.asarray([item[2] for item in window_data]),
        provenance_json=np.asarray(json.dumps(window_provenance, sort_keys=True)),
    )


if __name__ == "__main__":
    main()
