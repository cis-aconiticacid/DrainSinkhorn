"""
Prepare or capture every input of the benchmarks. Run each step once; the timing scripts read the files.

Steps (writes under --out; the timing scripts take that directory as --data or a path):
    dd             Domain-decomposition cells (dd-t4, dd-t8, dd-t16): the official 64x64 example
                   histograms of OTGroupGoe/DomainDecomposition (13f02ea9), cut into 4x4, 8x8, 16x16
                   tiles; source image 0 against targets 1..9; each tile plus 1e-8, normalized.
    mot17          MOT17 public FRCNN detections of the train sequences (MOT17Labels.zip): adjacent
                   frames as association problems padded to 16, 32, 64, 128 points (padding points
                   far away with mass 1e-8), and 64 pairs of consecutive 1024-detection windows.
                   Point features: center x, y (normalized), 0.5 log width, 0.5 log height.
    regroup        The same instances regrouped by depth: one untimed DrainSinkhorn run gives each
                   instance's depth; a pool of 256 (or 3072) instances spaced over the depth quantiles
                   is cut into groups of 32 (or 1024) three ways: homogeneous (sorted), heterogeneous
                   (a snake over depth bands), random (seed 20260922).
    ota-shapes     OTA problem shapes over all annotated COCO val2017 images (no GPU).
    ota            OTA label-assignment problems: the first 320 usable COCO val2017 images in image-id
                   order, 20 batches of 16, cost and marginals built by the official OTA code
                   (third_party/ota_official.py) from a COCO-trained FCOS (torchvision COCO_V1).
                   --pad-group-size 2 pads images in pairs (a GPU's share of 16 images on 8 GPUs).
    patch-fetch    3DMatch test fragments and poses, read by HTTP range from PREDATOR's 3dmatch.zip.
    patch-pairs    The first 4 pairs of each scene in GeoTransformer's 3DMatch.pkl (32 pairs), voxel
                   downsampled at 2.5 cm, in GeoTransformer's input layout.
    patch-capture  The inputs of GeoTransformer's fine-level Sinkhorn on those pairs (released 3DMatch
                   weights): scores (256, 64, 64), row and column masks, learned dustbin alpha.
    dmcount        80 crops of 512 x 512 (4 per image) of the 20 annotated preview images of
                   UniDataPro/crowd-counting, cut with DM-Count's preprocessing and training transform.
    mhc-tokens     FineWeb-Edu sample-10BT tokens (GPT-2 BPE): row groups 0..N-1 for training, row
                   group 725 held out.
    mhc-select     From the captures of train_mhc_gpt.py: per-step and per-sublayer statistics of the
                   logits (mhc_stats.csv) and the four inputs of Table 1(b) at step 2,500: sublayers 5
                   (hard), 9 (medium), 14 (easy), and all 16 in one call.

What the OTA matrices are, and where they depart from the OTA training run: the costs are OTA's
assignment costs evaluated with a COCO-trained torchvision FCOS R50-FPN, not an OTA model at an
intermediate training step. Points follow torchvision's anchor generator (at P7 its spacing can differ
from OTA's nominal stride 128 when the padded size is not a multiple of it). Preprocessing follows the
cvpods resize rule (short edge 800, max 1333, padding to a multiple of 32), RGB with torchvision's
normalization, no random flip. Crowd annotations are dropped, boxes clipped, empty boxes dropped. The
center-sampling radius is the 2.5 hard-coded in OTA's assignment, and the regression cost is -log IoU.
FP32 throughout, TF32 off.

GeoTransformer: KPConv neighbor limits are calibrated on the selected test fragments, since the official
script calibrates on the training split, which is not downloaded.

Usage (from the DrainSinkhorn root):
    python benchmarks/prepare_inputs.py dd --out data
    python benchmarks/prepare_inputs.py mot17 --out data
    python benchmarks/prepare_inputs.py regroup --out data --workload mot-b16 --group-size 32
    python benchmarks/prepare_inputs.py ota --parquet val-0000*.parquet --weights fcos_resnet50_fpn_coco-99b0c9b7.pth \\
        --out data/ota/capture
    python benchmarks/prepare_inputs.py patch-fetch --out data/patch/raw
    python benchmarks/prepare_inputs.py patch-pairs --out data/patch/prepared --source data/patch
    bash benchmarks/env/setup_geotransformer.sh python GEOTRANSFORMER data/patch
    python benchmarks/prepare_inputs.py patch-capture --geo-repo GEOTRANSFORMER --out data/patch/capture \\
        --dataset-root data/patch/prepared --weights geotransformer-3dmatch.pth.tar
    python benchmarks/prepare_inputs.py dmcount --dmcount DM-Count --out data/dmcount/crops.npz
    python benchmarks/prepare_inputs.py mhc-tokens --out data/mhc_data
    python benchmarks/prepare_inputs.py mhc-select --captures data/mhc_captures --out data/mhc_inputs
"""

from __future__ import annotations

import argparse
import configparser
import csv
import io
import json
import math
import os
import pickle
import struct
import sys
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


# ----------------------------------------------------------------------------
# Domain decomposition cells
# ----------------------------------------------------------------------------
DD_DATA = "https://raw.githubusercontent.com/OTGroupGoe/DomainDecomposition/13f02ea946c6d66ae430be485a9526d6784448fa/examples/data"


def prepare_dd(args):
    images = []
    for index in range(10):  # f-000 is the source, f-001..f-009 the targets
        name = f"f-{index:03d}-64.pickle"
        with download(f"{DD_DATA}/{name}", Path(args.cache) / name).open("rb") as stream:
            value = pickle.load(stream)
        images.append(np.asarray(value["mu"], dtype=np.float64).reshape(tuple(int(v) for v in value["shape"])))
    source, out = images[0], Path(args.out) / "domain_decomposition"
    out.mkdir(parents=True, exist_ok=True)
    for tile in (4, 8, 16):
        a_rows, b_rows = [], []
        for target in images[1:]:
            for row in range(0, 64, tile):
                for column in range(0, 64, tile):
                    a = source[row:row + tile, column:column + tile].ravel()
                    b = target[row:row + tile, column:column + tile].ravel()
                    if a.sum() <= 0 or b.sum() <= 0:
                        continue
                    a, b = a + 1e-8, b + 1e-8
                    a_rows.append(a / a.sum())
                    b_rows.append(b / b.sum())
        axis = np.linspace(0.0, 1.0, tile, dtype=np.float32)
        xx, yy = np.meshgrid(axis, axis, indexing="ij")
        np.savez_compressed(out / f"domain_decomposition_tile_{tile:02d}.npz",
                            a=np.asarray(a_rows, np.float32), b=np.asarray(b_rows, np.float32),
                            support_points=np.stack((xx.ravel(), yy.ravel()), axis=1))
        print(f"dd-t{tile}: {len(a_rows)} cells of {tile * tile} points")


# ----------------------------------------------------------------------------
# MOT17
# ----------------------------------------------------------------------------
def prepare_mot17(args):
    archive = Path(args.mot17_zip) if args.mot17_zip else download(
        "https://motchallenge.net/data/MOT17Labels.zip", Path(args.cache) / "MOT17Labels.zip")
    buckets = {size: [] for size in (16, 32, 64, 128)}
    windows = []
    with zipfile.ZipFile(archive) as zipped:
        members = sorted(n for n in zipped.namelist() if n.endswith("-FRCNN/det/det.txt") and "/train/" in f"/{n}")
        for member in members:
            info = configparser.ConfigParser()
            info.read_string(zipped.read(member.rsplit("/det/det.txt", 1)[0] + "/seqinfo.ini").decode())
            width, height = info.getint("Sequence", "imWidth"), info.getint("Sequence", "imHeight")
            frames = defaultdict(list)
            for row in csv.reader(io.TextIOWrapper(zipped.open(member), encoding="utf-8")):
                left, top, w, h = map(float, row[2:6])
                confidence = float(row[6])
                if confidence <= 0 or w <= 0 or h <= 0:
                    continue
                feature = ((left + 0.5 * w) / width, (top + 0.5 * h) / height,
                           0.5 * math.log(w / width), 0.5 * math.log(h / height))
                frames[int(float(row[0]))].append((confidence, np.asarray(feature, np.float32)))
            by_confidence = {k: sorted(v, key=lambda item: item[0], reverse=True) for k, v in frames.items()}
            ordered = np.asarray([item[1] for k in sorted(frames) for item in by_confidence[k]], np.float32)
            for start in range(0, ordered.shape[0] - 2 * 1024 + 1, 512):  # windows of 1024, stride 512
                if len(windows) < 64:
                    windows.append((ordered[start:start + 1024], ordered[start + 1024:start + 2048]))
            for frame in sorted(frames):
                if frame + 1 not in frames:
                    continue
                left, right = by_confidence[frame], by_confidence[frame + 1]
                size = next((s for s in buckets if max(len(left), len(right)) <= s), None)
                if size is None or len(buckets[size]) >= 8192:
                    continue
                buckets[size].append(tuple(_padded(points, size) for points in (left, right)))
    out = Path(args.out) / "mot17"
    out.mkdir(parents=True, exist_ok=True)
    for size, pairs in buckets.items():
        if pairs:
            np.savez_compressed(out / f"mot17_association_bucket_{size:03d}.npz",
                                source_points=np.stack([p[0][0] for p in pairs]),
                                target_points=np.stack([p[1][0] for p in pairs]),
                                a=np.stack([p[0][1] for p in pairs]), b=np.stack([p[1][1] for p in pairs]))
            print(f"mot-b{size}: {len(pairs)} frame pairs")
    np.savez_compressed(out / "mot17_window_b64_n1024.npz", source_points=np.stack([w[0] for w in windows]),
                        target_points=np.stack([w[1] for w in windows]))
    print(f"mot-win: {len(windows)} window pairs")


def _padded(detections, size, floor=1e-8):
    """Points padded to `size` with far-away placeholders of mass `floor`; the real points share the rest."""
    real = len(detections)
    points = np.empty((size, 4), np.float32)
    points[:real] = [item[1] for item in detections]
    for index in range(real, size):
        phase = (index + 1.0) / (size + 1.0)
        points[index] = (2.0 + phase, 2.0 - phase, 1.0 + phase, -1.0 - phase)
    mass = np.full(size, floor)
    mass[:real] = (1.0 - (size - real) * floor) / real
    return points, mass.astype(np.float32)


# ----------------------------------------------------------------------------
# Regrouped batches
# ----------------------------------------------------------------------------
def prepare_regroup(args):
    sys.path.insert(0, str(HERE))
    import bench_inference as bench
    file, eps, cap = bench.WORKLOADS[args.workload]
    source = Path(args.out) / file
    with np.load(source) as z:
        arrays = {k: z[k] for k in ("a", "b", "source_points", "target_points", "support_points") if k in z.files}
    p = bench.load_npz(source, eps)
    solve = bench.make_drain(p, bench.Settings(cap=cap))
    depth = solve()[2].cpu().numpy()  # iterations each instance needs, from one untimed run
    pool_size = args.pool_size or (8 * args.group_size if args.group_size < 1024 else 3 * args.group_size)
    ordered = sorted(range(len(depth)), key=lambda i: (depth[i], i))
    pool = [ordered[int(i)] for i in np.linspace(0, len(ordered) - 1, pool_size, dtype=int)]
    pool_sorted = sorted(pool, key=lambda i: (depth[i], i))
    count = pool_size // args.group_size
    heterogeneous = [[] for _ in range(count)]
    for position, index in enumerate(pool_sorted):
        band, slot = divmod(position, count)
        heterogeneous[slot if band % 2 == 0 else count - 1 - slot].append(index)
    shuffled = np.random.default_rng(20260922).permutation(pool).tolist()
    groups = {"homogeneous": [pool_sorted[k:k + args.group_size] for k in range(0, pool_size, args.group_size)],
              "heterogeneous": heterogeneous,
              "random": [shuffled[k:k + args.group_size] for k in range(0, pool_size, args.group_size)]}
    out = Path(args.out) / "regroup" / f"{args.workload}_b{args.group_size}"
    out.mkdir(parents=True, exist_ok=True)
    for strategy, batches in groups.items():
        for k, indices in enumerate(batches):
            np.savez_compressed(out / f"{strategy}_{k:02d}.npz",
                                **{key: value[indices] if key != "support_points" else value
                                   for key, value in arrays.items()})
            work = len(indices) * max(depth[indices]) / sum(depth[indices])
            print(f"{strategy}_{k:02d}: depths {int(min(depth[indices]))}..{int(max(depth[indices]))}, R_work {work:.2f}")


# ----------------------------------------------------------------------------
# OTA label assignment (COCO val2017, torchvision FCOS)
# ----------------------------------------------------------------------------
# Official constants: OTA config.py (2c85b4d) and the cvpods FCOSConfig defaults it does not override.
OTA = dict(NUM_CLASSES=80, FPN_STRIDES=[8, 16, 32, 64, 128], BBOX_REG_WEIGHTS=(1.0, 1.0, 1.0, 1.0),
           FOCAL_LOSS_ALPHA=0.25, FOCAL_LOSS_GAMMA=2.0, REG_WEIGHT=1.5, SINKHORN_EPS=0.1, SINKHORN_ITER=50,
           TOP_CANDIDATES=20, IMS_PER_BATCH=16, SHORT_EDGE=800, MAX_SIZE=1333, SIZE_DIVISIBILITY=32)
# Contiguous class c (sorted COCO category ids, as cvpods) -> COCO category id = torchvision logit channel.
COCO80_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32,
              33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
              60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]


def resize_hw(h, w):
    """cvpods ResizeShortestEdge with a fixed short edge."""
    scale = OTA["SHORT_EDGE"] / min(h, w)
    newh, neww = (OTA["SHORT_EDGE"], scale * w) if h < w else (scale * h, OTA["SHORT_EDGE"])
    if max(newh, neww) > OTA["MAX_SIZE"]:
        scale = OTA["MAX_SIZE"] / max(newh, neww)
        newh, neww = newh * scale, neww * scale
    return int(newh + 0.5), int(neww + 0.5)


def pad_to(n):
    return int(math.ceil(n / OTA["SIZE_DIVISIBILITY"]) * OTA["SIZE_DIVISIBILITY"])


def anchors_of(hp, wp):
    """Points over P3..P7 of a padded (hp, wp) input."""
    down = lambda n: (n - 1) // 2 + 1  # 3x3 convolution, stride 2, padding 1
    hs, ws = [hp // 8, hp // 16, hp // 32], [wp // 8, wp // 16, wp // 32]
    for _ in range(2):
        hs.append(down(hs[-1]))
        ws.append(down(ws[-1]))
    return sum(h * w for h, w in zip(hs, ws))


def load_records(args):
    """COCO val2017 images in image-id order: dict(image_id, orig_h, orig_w, objs=[(xyxy, class, crowd)], src).
    Source A: the instances json (images in --image-dir). Source B: the detection-datasets/coco parquet
    shards, which keep the JPEG bytes but drop the crowd flag (third_party/coco_val2017_crowd_ann_ids.txt)."""
    if args.parquet:
        import pyarrow.parquet as pq
        with open(HERE / "third_party" / "coco_val2017_crowd_ann_ids.txt", encoding="utf-8") as stream:
            crowd = {int(s) for s in stream if s.strip() and not s.startswith("#")}
        records = []
        for index, path in enumerate(args.parquet):
            table = pq.read_table(path, columns=["image_id", "width", "height", "objects"])
            for iid, w, h, o in zip(*(table.column(k).to_pylist() for k in ("image_id", "width", "height", "objects"))):
                objs = [(list(b), int(c), int(bid in crowd)) for bid, c, b in zip(o["bbox_id"], o["category"], o["bbox"])]
                records.append(dict(image_id=iid, orig_h=h, orig_w=w, objs=objs, src=index))
        return sorted(records, key=lambda r: r["image_id"])
    data = json.load(open(args.ann_json, encoding="utf-8"))
    contiguous = {c: i for i, c in enumerate(COCO80_IDS)}
    objects = defaultdict(list)
    for a in data["annotations"]:
        x, y, bw, bh = a["bbox"]
        objects[a["image_id"]].append(([x, y, x + bw, y + bh], contiguous[a["category_id"]], int(a.get("iscrowd", 0))))
    return sorted((dict(image_id=im["id"], orig_h=im["height"], orig_w=im["width"], objs=objects.get(im["id"], []),
                        src=im["file_name"]) for im in data["images"]), key=lambda r: r["image_id"])


def usable(records):
    """cvpods COCO mapper: drop crowd boxes, resize, clip to the image, drop empty boxes; keep images with boxes."""
    kept = []
    for r in records:
        nh, nw = resize_hw(r["orig_h"], r["orig_w"])
        boxes, classes = [], []
        for xyxy, c, crowd in r["objs"]:
            if crowd:
                continue
            b = np.array(xyxy, dtype=np.float64)
            b[[0, 2]] *= nw / r["orig_w"]
            b[[1, 3]] *= nh / r["orig_h"]
            boxes.append(np.minimum(b.clip(min=0), [nw, nh, nw, nh]))
            classes.append(c)
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        classes = np.asarray(classes, np.int64)
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        if keep.any():
            kept.append(dict(r, resized_h=nh, resized_w=nw, boxes=boxes[keep], classes=classes[keep]))
    return kept


def iter_images(args, records):
    """Yield (record, JPEG bytes) for the records, in order."""
    if not args.parquet:
        for r in records:
            yield r, (Path(args.image_dir) / r["src"]).read_bytes()
        return
    import pyarrow.parquet as pq
    wanted = defaultdict(dict)
    for r in records:
        wanted[r["src"]][r["image_id"]] = r
    for index, want in sorted(wanted.items()):
        for batch in pq.ParquetFile(args.parquet[index]).iter_batches(batch_size=64, columns=["image_id", "image"]):
            for iid, image in zip(batch.column("image_id").to_pylist(), batch.column("image").to_pylist()):
                if iid in want:
                    yield want.pop(iid), image["bytes"]
            if not want:
                break


def padded_sizes(records, group):
    """(hp, wp) of each record when `group` consecutive images share one padded tensor."""
    out = []
    for start in range(0, len(records), group):
        chunk = records[start:start + group]
        size = (pad_to(max(r["resized_h"] for r in chunk)), pad_to(max(r["resized_w"] for r in chunk)))
        out += [size] * len(chunk)
    return out


def build_fcos(weights, device):
    """torchvision fcos_resnet50_fpn as its builder makes it, loading the COCO_V1 weights file."""
    import torch
    from torchvision.models import resnet50
    from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
    from torchvision.models.detection.fcos import FCOS
    from torchvision.ops import misc
    from torchvision.ops.feature_pyramid_network import LastLevelP6P7
    backbone = resnet50(weights=None, norm_layer=misc.FrozenBatchNorm2d)
    backbone = _resnet_fpn_extractor(backbone, 3, returned_layers=[2, 3, 4], extra_blocks=LastLevelP6P7(256, 256))
    model = FCOS(backbone, 91)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval().to(device)


def load_image(data, nh, nw):
    """cvpods read and resize (PIL bilinear on uint8), RGB, torchvision normalization."""
    import torch
    from PIL import Image
    with Image.open(io.BytesIO(data)) as image:
        array = np.asarray(image.convert("RGB").resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    t = torch.from_numpy(array.copy()).permute(2, 0, 1).float().div_(255.0)
    return (t - torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)) / torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


def ota_head_inputs(model, x, image_sizes, feats, head):
    """Per image (points per level, class logits [A, 80], ltrb [A, 4]) in the layout of OTA's assignment:
    points are torchvision's anchor centers, boxes are decoded by its coder and written as distances."""
    import torch
    from torchvision.models.detection.image_list import ImageList
    counts = [f.shape[-2] * f.shape[-1] for f in feats]
    anchors = model.anchor_generator(ImageList(x, image_sizes), feats)
    channels = torch.tensor(COCO80_IDS, device=x.device)
    out = []
    for i, anchor in enumerate(anchors):
        boxes = model.box_coder.decode(head["bbox_regression"][i].detach(), anchor)
        center = (anchor[:, :2] + anchor[:, 2:]) / 2
        ltrb = torch.cat((center - boxes[:, :2], boxes[:, 2:] - center), dim=-1).contiguous()
        logits = head["cls_logits"][i].detach().index_select(1, channels).contiguous()
        out.append((list(torch.split(center.contiguous(), counts)), logits, ltrb))
    return out


def make_assigner():
    sys.path.insert(0, str(HERE / "third_party"))
    from ota_official import OTAAssigner
    return OTAAssigner(num_classes=OTA["NUM_CLASSES"], fpn_strides=OTA["FPN_STRIDES"],
                       focal_loss_alpha=OTA["FOCAL_LOSS_ALPHA"], focal_loss_gamma=OTA["FOCAL_LOSS_GAMMA"],
                       reg_weight=OTA["REG_WEIGHT"], top_candidates=OTA["TOP_CANDIDATES"],
                       sinkhorn_eps=OTA["SINKHORN_EPS"], sinkhorn_iter=OTA["SINKHORN_ITER"],
                       bbox_reg_weights=OTA["BBOX_REG_WEIGHTS"])


def prepare_ota_shapes(args):
    kept = usable(load_records(args))
    rows = []
    for alone, batch, pair, r in zip(padded_sizes(kept, 1), padded_sizes(kept, 16), padded_sizes(kept, 2), kept):
        rows.append(dict(image_id=r["image_id"], rows=len(r["boxes"]) + 1, anchors_alone=anchors_of(*alone),
                         anchors_batch16=anchors_of(*batch), anchors_pairs=anchors_of(*pair)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "shapes.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for key in ("rows", "anchors_alone", "anchors_batch16", "anchors_pairs"):
        values = np.array([r[key] for r in rows])
        print(f"{key}: min {values.min()} median {np.median(values):g} max {values.max()}")


def prepare_ota(args):
    import torch
    torch.backends.cudnn.allow_tf32 = False  # OTA ran in FP32 (V100); keep FP32 on newer GPUs
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    pool = usable(load_records(args))[:args.num_images]
    pads = padded_sizes(pool, args.pad_group_size)
    model, assigner = build_fcos(args.weights, device), make_assigner()
    out = Path(args.out) / "problems"
    out.mkdir(parents=True, exist_ok=True)
    for b in range(len(pool) // 16):
        records, sizes = pool[b * 16:(b + 1) * 16], pads[b * 16:(b + 1) * 16]
        jpegs = {r["image_id"]: data for r, data in iter_images(args, records)}
        for k, (r, (hp, wp)) in enumerate(zip(records, sizes)):
            nh, nw = r["resized_h"], r["resized_w"]
            x = torch.zeros((1, 3, hp, wp))
            x[0, :, :nh, :nw] = load_image(jpegs[r["image_id"]], nh, nw)
            x = x.to(device)
            with torch.no_grad():
                feats = list(model.backbone(x).values())
                shifts, logits, ltrb = ota_head_inputs(model, x, [(nh, nw)], feats, model.head(feats))[0]
            problem = assigner.build_problem(shifts, torch.from_numpy(r["boxes"]).to(device),
                                             torch.from_numpy(r["classes"]).to(device), logits, ltrb)
            np.savez_compressed(out / f"b{b:02d}_i{k:02d}_{r['image_id']:012d}.npz",
                                C=problem["C"].float().cpu().numpy(), mu=problem["mu"].cpu().numpy(),
                                nu=problem["nu"].cpu().numpy(), image_id=np.int64(r["image_id"]),
                                gt_boxes=r["boxes"], gt_classes=r["classes"],
                                resized_hw=np.array([nh, nw], np.int32), padded_hw=np.array([hp, wp], np.int32))
        print(f"batch {b}: rows {[len(r['boxes']) + 1 for r in records]}, padded {sizes[0]}", flush=True)


# ----------------------------------------------------------------------------
# GeoTransformer on 3DMatch
# ----------------------------------------------------------------------------
PREDATOR_ZIP = "https://share.phys.ethz.ch/~gseg/pairwise_reg/3dmatch.zip"
GEO_EXPERIMENT = "experiments/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn"


def _range(start, length):
    request = urllib.request.Request(PREDATOR_ZIP, headers={"Range": f"bytes={start}-{start + length - 1}"})
    return urllib.request.urlopen(request, timeout=300).read()


class _RemoteFile(io.RawIOBase):
    """Seekable view of the remote zip, so zipfile reads only its directory and the entries asked for."""

    def __init__(self):
        head = urllib.request.Request(PREDATOR_ZIP, method="HEAD")
        self.size, self.position = int(urllib.request.urlopen(head, timeout=60).headers["Content-Length"]), 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        return self.position

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.position)
        if n <= 0:
            return 0
        data = _range(self.position, n)
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def prepare_patch_fetch(args):
    """Only the test entries of the 5.2 GB zip: 433 fragments and poses, about 381 MB."""
    archive = zipfile.ZipFile(io.BufferedReader(_RemoteFile(), buffer_size=1 << 20))
    entries = [i for i in archive.infolist() if "/test/" in i.filename and not i.filename.endswith("/")]

    def fetch(info):
        path = Path(args.out) / info.filename
        if path.exists() and path.stat().st_size == info.file_size:
            return
        name_length, extra_length = struct.unpack("<HH", _range(info.header_offset, 30)[26:30])
        raw = _range(info.header_offset + 30 + name_length + extra_length, info.compress_size)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(zlib.decompressobj(-15).decompress(raw) if info.compress_type == 8 else raw)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, entries))
    print(f"{len(entries)} entries in {args.out}")


def prepare_patch_pairs(args):
    """--source holds 3DMatch.pkl (GeoTransformer data/3DMatch/metadata) and raw/3dmatch/test (patch-fetch)."""
    import torch
    source, out = Path(args.source), Path(args.out)
    pairs = pickle.load(open(source / "3DMatch.pkl", "rb"))
    chosen, taken = [], defaultdict(int)
    for index, pair in enumerate(pairs):
        if taken[pair["scene_name"]] < 4:
            taken[pair["scene_name"]] += 1
            chosen.append(index)
    for name in sorted({pairs[i][k] for i in chosen for k in ("pcd0", "pcd1")}):
        _, scene, file = name.split("/")
        data = (source / "raw/3dmatch/test" / scene / "fragments" / file.replace(".pth", ".ply")).read_bytes()
        end = data.index(b"end_header\n") + len(b"end_header\n")
        count = int(next(l for l in data[:end].decode().splitlines() if l.startswith("element vertex")).split()[-1])
        points = np.frombuffer(data, dtype="<f4", count=3 * count, offset=end).reshape(count, 3)
        # Voxel centroids at 2.5 cm, as PREDATOR made its .pth files.
        _, inverse, counts = np.unique(np.floor(points / 0.025).astype(np.int64), axis=0, return_inverse=True,
                                       return_counts=True)
        sums = np.zeros((counts.size, 3))
        np.add.at(sums, inverse.reshape(-1), points)
        target = out / "data/test" / scene / file
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save((sums / counts[:, None]).astype(np.float32), target)
    (out / "pairs.json").write_text(json.dumps({"pair_indices": chosen}))
    print(f"{len(chosen)} pairs in {out}")


def geo_loader(geo_repo, dataset_root):
    """GeoTransformer's 3DMatch test loader on the pairs of pairs.json, neighbor limits calibrated on them."""
    sys.path[:0] = [geo_repo, os.path.join(geo_repo, GEO_EXPERIMENT)]
    from config import make_cfg
    from geotransformer.datasets.registration.threedmatch.dataset import ThreeDMatchPairDataset
    from geotransformer.utils.data import (build_dataloader_stack_mode, calibrate_neighbors_stack_mode,
                                           registration_collate_fn_stack_mode)
    cfg = make_cfg()
    chosen = json.load(open(Path(dataset_root) / "pairs.json"))["pair_indices"]
    dataset = ThreeDMatchPairDataset(dataset_root, "3DMatch", point_limit=cfg.test.point_limit, use_augmentation=False)
    dataset.metadata_list = [dataset.metadata_list[i] for i in chosen]
    stages, voxel, radius = cfg.backbone.num_stages, cfg.backbone.init_voxel_size, cfg.backbone.init_radius
    limits = calibrate_neighbors_stack_mode(dataset, registration_collate_fn_stack_mode, stages, voxel, radius)
    loader = build_dataloader_stack_mode(dataset, registration_collate_fn_stack_mode, stages, voxel, radius, limits,
                                         batch_size=1, num_workers=1, shuffle=False)
    return cfg, dataset, chosen, loader


def rotation_translation_error(estimate, truth):
    cosine = (np.trace(estimate[:3, :3].T @ truth[:3, :3]) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))), float(np.linalg.norm(estimate[:3, 3] - truth[:3, 3]))


def prepare_patch_capture(args):
    import torch
    cfg, dataset, chosen, loader = geo_loader(args.geo_repo, args.dataset_root)
    from model import create_model
    from geotransformer.utils.torch import to_cuda
    model = create_model(cfg).cuda().eval()
    model.load_state_dict(torch.load(args.weights, map_location="cuda", weights_only=False)["model"])
    captured = {}

    def hook(module, inputs, output):
        scores, row_masks, col_masks = inputs
        captured.update(scores=scores.detach().float().cpu().numpy(), row_masks=row_masks.cpu().numpy(),
                        col_masks=col_masks.cpu().numpy(), alpha=np.float32(module.alpha.detach()))

    model.optimal_transport.register_forward_hook(hook)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    registered = 0
    for position, data in enumerate(loader):
        data = to_cuda(data)
        with torch.no_grad():
            estimate = model(data)["estimated_transform"].cpu().numpy()
        np.savez_compressed(out / f"pair{chosen[position]:04d}.npz", **captured)
        rre, rte = rotation_translation_error(estimate, data["transform"].cpu().numpy())
        registered += rre < 15 and rte < 0.3  # 3DMatch registration recall: RRE < 15 deg, RTE < 0.3 m
        print(f"pair {chosen[position]}: RRE {rre:.2f} deg, RTE {rte:.3f} m", flush=True)
    print(f"registered {registered} of {len(chosen)}")


# ----------------------------------------------------------------------------
# DM-Count crops
# ----------------------------------------------------------------------------
def prepare_dmcount(args):
    import random
    import requests
    from PIL import Image
    sys.path.insert(0, args.dmcount)
    from preprocess.preprocess_dataset_qnrf import cal_new_size
    mirror = "https://huggingface.co/datasets/UniDataPro/crowd-counting"
    tree = requests.get(mirror.replace("/datasets/", "/api/datasets/") + "/tree/main?recursive=true", timeout=60).json()
    images = sorted(x["path"] for x in tree if x["path"].startswith("images/") and x["path"].endswith(".jpg"))
    rng = random.Random(20260925)
    crops, points, discrete = [], [], []
    for path in images:
        image = Image.open(io.BytesIO(requests.get(f"{mirror}/resolve/main/{path}", timeout=120).content)).convert("RGB")
        labels = requests.get(f"{mirror}/resolve/main/{path.replace('images/', 'labels/').replace('.jpg', '.json')}",
                              timeout=120).json()
        pts = np.array([[a["keypoint"]["x"], a["keypoint"]["y"]] for a in labels["annotations"] if "keypoint" in a],
                       dtype=np.float32).reshape(-1, 2)
        w, h = image.size
        pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] <= w) & (pts[:, 1] >= 0) & (pts[:, 1] <= h)]
        nh, nw, ratio = cal_new_size(h, w, 512, 2048)  # DM-Count preprocessing: short side 512..2048
        if ratio != 1.0:
            image, pts = image.resize((nw, nh), Image.BICUBIC), pts * ratio
        for _ in range(4):
            # DM-Count's train transform: a random 512 crop, the points inside, horizontal flip with p = 0.5.
            i, j = rng.randint(0, nh - 512), rng.randint(0, nw - 512)
            crop = np.asarray(image.crop((j, i, j + 512, i + 512)))
            kp = pts - [j, i]
            kp = kp[(kp[:, 0] >= 0) & (kp[:, 0] <= 512) & (kp[:, 1] >= 0) & (kp[:, 1] <= 512)]
            grid = np.zeros((512, 512), np.float32)
            for x, y in np.minimum(kp.round().astype(int), 511):
                grid[y, x] += 1
            grid = grid.reshape(64, 8, 64, 8).sum(axis=(1, 3))
            if rng.random() > 0.5:
                crop, grid, kp = crop[:, ::-1], grid[:, ::-1], kp.copy()
                kp[:, 0] = 512 - kp[:, 0]
            crops.append(np.ascontiguousarray(crop))
            points.append(kp.astype(np.float32))
            discrete.append(np.ascontiguousarray(grid)[None])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, images=np.stack(crops), discrete=np.stack(discrete),
                        **{f"points_{k:03d}": p for k, p in enumerate(points)})
    print(f"{len(crops)} crops from {len(images)} images -> {args.out}")


# ----------------------------------------------------------------------------
# mHC: FineWeb-Edu tokens, statistics and selection of the captured inputs
# ----------------------------------------------------------------------------
def prepare_mhc_tokens(args):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from tokenizers import Tokenizer
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    tokenizer = Tokenizer.from_pretrained("openai-community/gpt2")
    # FineWeb-Edu sample-10BT, first shard, at a fixed Hub revision; only the row groups read are fetched.
    path = ("datasets/HuggingFaceFW/fineweb-edu@87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/"
            "sample/10BT/000_00000.parquet")
    parquet = pq.ParquetFile(HfFileSystem().open(path, "rb", block_size=16 * 2**20))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, groups in (("eval", [725]), ("train", list(range(args.train_groups)))):
        ids = []
        for group in groups:
            texts = parquet.read_row_group(group, columns=["text"]).column("text").to_pylist()
            for encoded in tokenizer.encode_batch(texts):
                ids.extend(encoded.ids)
                ids.append(50256)  # <|endoftext|>
        np.asarray(ids, dtype=np.uint16).tofile(out / f"{name}.bin")
        print(f"{name}.bin: {len(ids):,} tokens")


def prepare_mhc_select(args):
    """Statistics of every captured (step, sublayer) and the four inputs of Table 1(b)."""
    import torch
    captures, out = Path(args.captures), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(captures.glob("step*_layer*.npz")):
        logits = torch.from_numpy(np.load(path)["logits"]).double()
        # Iterations t until r_t = sum |row sums - 1| + sum |column sums - 1| <= 1e-4 (cap 500), with
        # M_0 = exp(logits) and M_t = T_r(T_c(M_{t-1})), in FP64 from the saved FP32 logits.
        m = logits.exp()
        depth = torch.full((m.shape[0],), 500)
        for t in range(501):
            residual = (m.sum(-1) - 1).abs().sum(-1) + (m.sum(-2) - 1).abs().sum(-1)
            depth[(depth == 500) & (residual <= 1e-4)] = t
            if t == 20:
                at_20 = residual.clone()
            m = m / m.sum(-2, keepdim=True)
            m = m / m.sum(-1, keepdim=True)
        step, layer = (int(s[4:]) if s.startswith("step") else int(s[5:]) for s in path.stem.split("_"))
        rows.append(dict(step=step, layer=layer, logit_std=float(logits.std()), logit_max_abs=float(logits.abs().max()),
                         depth_mean=float(depth.float().mean()), depth_median=float(depth.float().median()),
                         depth_p99=float(torch.quantile(depth.float(), 0.99)), depth_max=int(depth.max()),
                         not_converged_at_20=float((at_20 > 1e-4).double().mean()), residual_at_20_max=float(at_20.max())))
    with open(out / "mhc_stats.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def load(layer):
        data = np.load(captures / f"step{args.capture_step:05d}_layer{layer:02d}.npz")
        return data["logits"].astype(np.float32), data["grad_h_res"].astype(np.float32)

    step = args.capture_step
    selections = {f"mhc_step{step}_layer05_hard": [5], f"mhc_step{step}_layer09_medium": [9],
                  f"mhc_step{step}_layer14_easy": [14], f"mhc_step{step}_all16": list(range(16))}
    for name, layers in selections.items():
        parts = [load(layer) for layer in layers]
        np.savez(out / f"{name}.npz", logits=np.concatenate([p[0] for p in parts]),
                 upstream=np.concatenate([p[1] for p in parts]))
    print(f"wrote {out / 'mhc_stats.csv'} and {len(selections)} inputs")


STEPS = {"dd": prepare_dd, "mot17": prepare_mot17, "regroup": prepare_regroup, "ota-shapes": prepare_ota_shapes,
         "ota": prepare_ota, "patch-fetch": prepare_patch_fetch, "patch-pairs": prepare_patch_pairs,
         "patch-capture": prepare_patch_capture, "dmcount": prepare_dmcount, "mhc-tokens": prepare_mhc_tokens,
         "mhc-select": prepare_mhc_select}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=tuple(STEPS))
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", default="data/cache", help="dd, mot17: downloaded source files")
    parser.add_argument("--mot17-zip", help="mot17: a local MOT17Labels.zip instead of downloading it")
    parser.add_argument("--workload", default="mot-b16", help="regroup: dd-t4, mot-b16 or mot-b32")
    parser.add_argument("--group-size", type=int, default=32, help="regroup: 32, or 1024 (mot-b16)")
    parser.add_argument("--pool-size", type=int, help="regroup: default 8 groups of 32 or 3 groups of 1024")
    parser.add_argument("--parquet", nargs="+", help="ota: detection-datasets/coco val-*.parquet shards")
    parser.add_argument("--ann-json", help="ota: instances_val2017.json (with --image-dir) instead of --parquet")
    parser.add_argument("--image-dir")
    parser.add_argument("--weights", help="ota: fcos_resnet50_fpn_coco-99b0c9b7.pth; patch-capture: the GeoTransformer weights")
    parser.add_argument("--num-images", type=int, default=320)
    parser.add_argument("--pad-group-size", type=int, default=16, help="ota: images padded together (16 or 2)")
    parser.add_argument("--source", help="patch-pairs: folder with 3DMatch.pkl and raw/")
    parser.add_argument("--geo-repo", help="patch-capture: GeoTransformer checkout")
    parser.add_argument("--dataset-root", help="patch-capture: output of patch-pairs")
    parser.add_argument("--dmcount", help="dmcount: DM-Count checkout")
    parser.add_argument("--train-groups", type=int, default=40, help="mhc-tokens: training row groups")
    parser.add_argument("--captures", help="mhc-select: capture directory of train_mhc_gpt.py")
    parser.add_argument("--capture-step", type=int, default=2500, help="mhc-select: capture step of Table 1(b)")
    args = parser.parse_args()
    STEPS[args.step](args)


if __name__ == "__main__":
    main()
