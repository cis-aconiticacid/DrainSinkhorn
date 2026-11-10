#!/usr/bin/env python3
"""Capture real OTA label-assignment OT problems from COCO val2017.

Cost matrices are "OTA assignment costs evaluated at a COCO-trained FCOS
checkpoint" (torchvision fcos_resnet50_fpn COCO_V1). They are NOT taken from the
OTA training run. The assignment code itself is the official OTA code; see
ota_official.py and README.md for sources and every deviation.

Modes
  --shape-stats-only : needs only the annotation json (image sizes and boxes come
                       from it; if --image-dir is given, every image header that
                       exists is checked against the json). Writes shapes.csv,
                       batches.csv and shape_summary.json.
  default (capture)  : needs images, weights and a CUDA GPU. Takes the first
                       --num-images annotated images in image-id order, splits them
                       into consecutive batches of --batch-size, and for every image
                       saves C, mu, nu, eps and the official SinkhornDistance output
                       (pi, cost) to problems/*.npz. Also times the official per-image
                       loop per batch (CUDA-synchronized) and writes problems.csv,
                       timing.csv, manifest.json.
Both modes finish by (re)writing STATS.md from whatever outputs are in --out-dir.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# Constants of the official config (OTA config.py @2c85b4d, plus the cvpods
# FCOSConfig/BaseConfig defaults that config.py does not override).
OTA = dict(
    NUM_CLASSES=80,                      # cvpods FCOSConfig
    FPN_STRIDES=[8, 16, 32, 64, 128],    # cvpods FCOSConfig
    BBOX_REG_WEIGHTS=(1.0, 1.0, 1.0, 1.0),
    FOCAL_LOSS_ALPHA=0.25,
    FOCAL_LOSS_GAMMA=2.0,
    REG_WEIGHT=1.5,                      # config.py MODEL.OTA.REG_WEIGHT
    SINKHORN_EPS=0.1,
    SINKHORN_ITER=50,
    TOP_CANDIDATES=20,
    CENTER_SAMPLING_RADIUS_IN_ASSIGNMENT=2.5,  # hard-coded in get_ground_truth
    IMS_PER_BATCH=16,
    SHORT_EDGE=800,
    MAX_SIZE=1333,
    SIZE_DIVISIBILITY=32,                # cvpods FPN: in_strides[-1] of res3..res5
    SHIFT_OFFSET=0.0,                    # cvpods FCOSConfig SHIFT_GENERATOR.OFFSET
)
# Contiguous class c (0..79, the order cvpods/detectron2 use: sorted COCO category
# ids) -> COCO category id. torchvision's 91-way FCOS logits are indexed by the COCO
# category id, so logits for class c are channel COCO80_IDS[c]. The HF parquet
# `objects.category` field is this same contiguous index.
COCO80_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
              22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
              43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
              62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
              85, 86, 87, 88, 89, 90]
# sha256 (= HF LFS oid) of the detection-datasets/coco val shards
# (revision cf0b22332314a937e9dc8a1957b21725430bb41d).
HF_VAL_SHARDS = {
    "val-00000-of-00002-c4f2e391ee4aba11.parquet":
        "dc7a465827eab75e825eb38c9993e6b04fcf918fc2f034504d5760aedfa71d7c",
    "val-00001-of-00002-7af5414a3b178949.parquet":
        "fa7fcf60b688c5555b92778ca9654da9400c72d1612b09f3a094a18266e8d859",
}
TV_MEAN = (0.485, 0.456, 0.406)          # torchvision FCOS defaults (RGB, [0,1])
TV_STD = (0.229, 0.224, 0.225)
WEIGHTS_FILE = "fcos_resnet50_fpn_coco-99b0c9b7.pth"
WEIGHTS_URL = "https://download.pytorch.org/models/" + WEIGHTS_FILE

SOURCES = {
    "ota_repo": "https://github.com/Megvii-BaseDetection/OTA",
    "ota_commit": "2c85b4d0f9031396854aae969330dde2ab5eacbd",
    "ota_files": [
        "playground/detection/coco/ota.res50.fpn.coco.800size.1x/fcos.py",
        "playground/detection/coco/ota.res50.fpn.coco.800size.1x/config.py",
    ],
    "ota_license": "Apache-2.0",
    "cvpods_repo": "https://github.com/Megvii-BaseDetection/cvpods",
    "cvpods_commit": "2deea5dc659371318c8a570c644201d913a83027",
    "cvpods_license": "Apache-2.0",
    "coco_images": "http://images.cocodataset.org/zips/val2017.zip",
    "coco_annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "coco_license": "annotations CC BY 4.0 (COCO Consortium); images: Flickr terms, per-image licenses in the json",
    "coco_parquet_alternative": "https://huggingface.co/datasets/detection-datasets/coco "
                                "(revision cf0b22332314a937e9dc8a1957b21725430bb41d, data/val-*.parquet); "
                                "same JPEG bytes and annotations, crowd flags dropped",
    "weights": WEIGHTS_URL,
    "weights_license": "BSD-3-Clause (torchvision)",
    "paper": "Ge et al., OTA: Optimal Transport Assignment for Object Detection, CVPR 2021, arXiv:2103.14259",
}


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------
def resize_hw(h, w, short=OTA["SHORT_EDGE"], max_size=OTA["MAX_SIZE"]):
    """cvpods ResizeShortestEdge.get_transform (fixed short edge)."""
    scale = short * 1.0 / min(h, w)
    if h < w:
        newh, neww = short, scale * w
    else:
        newh, neww = scale * h, short
    if max(newh, neww) > max_size:
        scale = max_size * 1.0 / max(newh, neww)
        newh = newh * scale
        neww = neww * scale
    return int(newh + 0.5), int(neww + 0.5)


def pad_to(n, d=OTA["SIZE_DIVISIBILITY"]):
    return int(math.ceil(n / d) * d)


def level_sizes(hp, wp):
    """P3..P7 feature sizes of a padded (hp, wp) input (hp, wp divisible by 32)."""
    def down(n):  # 3x3 conv, stride 2, padding 1
        return (n - 1) // 2 + 1
    hs = [hp // 8, hp // 16, hp // 32]
    ws = [wp // 8, wp // 16, wp // 32]
    hs += [down(hs[2])]; ws += [down(ws[2])]
    hs += [down(hs[3])]; ws += [down(ws[3])]
    return list(zip(hs, ws))


def num_anchor(hp, wp):
    return sum(h * w for h, w in level_sizes(hp, wp))


# ----------------------------------------------------------------------------
# COCO
# ----------------------------------------------------------------------------
# Both sources produce the same records:
#   dict(image_id, orig_h, orig_w, objs=[(xyxy float64[4], class 0..79, iscrowd)], src)
# Source A: COCO instances json (+ --image-dir with the JPEGs).
# Source B: HF detection-datasets/coco parquet shards. Verified against the official
#   json on shard val-00000 (2476 images, 18363 objects): `bbox` is absolute xyxy
#   [x, y, x+w, y+h]; `category` is the contiguous index into COCO80_IDS; `bbox_id` is
#   the COCO annotation id; `image.bytes` are the original JPEG bytes. Rows exist only
#   for the 4952 images that have annotations, and crowd annotations are INCLUDED with
#   no iscrowd field, so crowd flags come from coco_val2017_crowd_ann_ids.txt.
def load_json_records(ann_json):
    with open(ann_json, "r", encoding="utf-8") as f:
        d = json.load(f)
    if sorted(c["id"] for c in d["categories"]) != COCO80_IDS:
        raise SystemExit("unexpected COCO category ids")
    contig = {c: i for i, c in enumerate(COCO80_IDS)}
    anns = defaultdict(list)
    for a in d["annotations"]:
        x, y, bw, bh = a["bbox"]
        anns[a["image_id"]].append(([x, y, x + bw, y + bh], contig[a["category_id"]],
                                    int(a.get("iscrowd", 0) != 0)))
    recs = [dict(image_id=im["id"], orig_h=im["height"], orig_w=im["width"],
                 objs=anns.get(im["id"], []), src=im["file_name"]) for im in d["images"]]
    return sorted(recs, key=lambda r: r["image_id"]), len(d["images"])


def load_crowd_ids(path):
    with open(path, encoding="utf-8") as f:
        return {int(s) for s in f if s.strip() and not s.startswith("#")}


def load_parquet_records(files, crowd_ids):
    import pyarrow.parquet as pq
    recs = []
    for fi, p in enumerate(files):
        t = pq.read_table(p, columns=["image_id", "width", "height", "objects"])
        cols = {k: t.column(k).to_pylist() for k in ("image_id", "width", "height", "objects")}
        for iid, w, h, o in zip(cols["image_id"], cols["width"], cols["height"], cols["objects"]):
            objs = [(list(b), int(c), int(bid in crowd_ids))
                    for bid, c, b in zip(o["bbox_id"], o["category"], o["bbox"])]
            recs.append(dict(image_id=iid, orig_h=h, orig_w=w, objs=objs, src=fi))
    return sorted(recs, key=lambda r: r["image_id"]), None


def load_records(args):
    if args.parquet:
        crowd = load_crowd_ids(args.crowd_ids)
        return load_parquet_records(args.parquet, crowd)
    return load_json_records(args.ann_json)


def gt_for_record(rec):
    """cvpods COCO mapper: drop iscrowd, resize, clip to image, drop empty boxes."""
    h, w = rec["orig_h"], rec["orig_w"]
    nh, nw = resize_hw(h, w)
    boxes, classes = [], []
    for xyxy, c, crowd in rec["objs"]:
        if crowd:
            continue
        b = np.array(xyxy, dtype=np.float64)
        b[[0, 2]] *= nw / w
        b[[1, 3]] *= nh / h
        b = b.clip(min=0)
        b = np.minimum(b, [nw, nh, nw, nh])
        boxes.append(b)
        classes.append(c)
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    classes = np.asarray(classes, dtype=np.int64)
    keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])  # Boxes.nonempty(0)
    return boxes[keep], classes[keep], (nh, nw)


def scan_dataset(recs):
    """Image-id-ordered list of usable images and skip counts."""
    kept, skipped = [], {"no_annotations": 0, "crowd_only": 0, "no_valid_box_after_filter": 0}
    for r in recs:
        if not r["objs"]:
            skipped["no_annotations"] += 1
            continue
        if all(crowd for _, _, crowd in r["objs"]):
            skipped["crowd_only"] += 1
            continue
        boxes, classes, (nh, nw) = gt_for_record(r)
        if len(boxes) == 0:
            skipped["no_valid_box_after_filter"] += 1
            continue
        kept.append(dict(r, resized_h=nh, resized_w=nw, boxes=boxes, classes=classes,
                         n_crowd=sum(c for _, _, c in r["objs"])))
    return kept, skipped


def iter_images(args, recs):
    """Yield (record, jpeg bytes) for `recs` (image-id order)."""
    if not args.parquet:
        for r in recs:
            p = Path(args.image_dir) / r["src"]
            yield r, (p.read_bytes() if p.exists() else None)
        return
    import pyarrow.parquet as pq
    by_file = defaultdict(dict)
    for r in recs:
        by_file[r["src"]][r["image_id"]] = r
    for fi, want in sorted(by_file.items()):
        pf = pq.ParquetFile(args.parquet[fi])
        for batch in pf.iter_batches(batch_size=64, columns=["image_id", "image"]):
            for iid, im in zip(batch.column("image_id").to_pylist(),
                               batch.column("image").to_pylist()):
                if iid in want:
                    yield want.pop(iid), im["bytes"]
            if not want:
                break


def input_identity(args):
    if not args.parquet:
        return dict(ann_json=os.path.basename(args.ann_json), ann_json_sha256=sha256_file(args.ann_json))
    out = dict(crowd_ids_file=os.path.basename(args.crowd_ids),
               crowd_ids_sha256=sha256_file(args.crowd_ids), parquet={})
    for p in args.parquet:
        s = sha256_file(p)
        exp = HF_VAL_SHARDS.get(os.path.basename(p))
        if exp is not None and s != exp:
            raise SystemExit(f"{p}: sha256 {s} != HF oid {exp}")
        out["parquet"][os.path.basename(p)] = dict(sha256=s, matches_hf_oid=exp is not None)
    return out


def group_pad(recs, group):
    """Padded (hp, wp) for each record when consecutive `group` images share one tensor."""
    out = []
    for s in range(0, len(recs), group):
        g = recs[s:s + group]
        hp = pad_to(max(r["resized_h"] for r in g))
        wp = pad_to(max(r["resized_w"] for r in g))
        out += [(hp, wp)] * len(g)
    return out


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_array(a):
    return sha256_bytes(np.ascontiguousarray(a).tobytes())


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def q4(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return dict(n=0)
    return dict(n=int(x.size), min=float(x.min()), median=float(np.median(x)),
                p90=float(np.percentile(x, 90)), max=float(x.max()))


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})


def git_info(path):
    def run(*a):
        try:
            return subprocess.run(["git", "-C", str(path), *a], capture_output=True,
                                  text=True, timeout=20).stdout.strip()
        except Exception:
            return None
    return {"head": run("rev-parse", "HEAD"),
            "status_of_script_dir": run("status", "--porcelain", "--", ".")}


# ----------------------------------------------------------------------------
# mode 1: shape statistics
# ----------------------------------------------------------------------------
def run_shape_stats(args):
    recs, n_source_images = load_records(args)
    kept, skipped = scan_dataset(recs)
    if args.num_images:
        kept = kept[:args.num_images]
    bs = args.batch_size
    pad_alone = group_pad(kept, 1)
    pad_batch = group_pad(kept, bs)
    pad_gpu = group_pad(kept, args.images_per_gpu)

    header = {"checked": 0, "missing": 0, "mismatch": 0}
    if args.image_dir or args.parquet:
        import io
        from PIL import Image
        for r, data in iter_images(args, kept):
            if data is None:
                header["missing"] += 1
                continue
            with Image.open(io.BytesIO(data)) as im:
                w, h = im.size
            header["checked"] += 1
            if (h, w) != (r["orig_h"], r["orig_w"]):
                header["mismatch"] += 1

    rows = []
    for i, r in enumerate(kept):
        rows.append(dict(
            image_id=r["image_id"], n_crowd_dropped=r["n_crowd"],
            orig_h=r["orig_h"], orig_w=r["orig_w"],
            resized_h=r["resized_h"], resized_w=r["resized_w"],
            num_gt=len(r["boxes"]),
            num_anchor_alone=num_anchor(*pad_alone[i]),
            batch_index=i // bs,
            padded_h_batch=pad_batch[i][0], padded_w_batch=pad_batch[i][1],
            num_anchor_batch=num_anchor(*pad_batch[i]),
            num_anchor_per_gpu=num_anchor(*pad_gpu[i]),
        ))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    write_csv(out / "shapes.csv", rows, fields)

    brows = []
    for b in range(0, len(rows), bs):
        g = rows[b:b + bs]
        brows.append(dict(
            batch_index=b // bs, n_images=len(g),
            image_ids=" ".join(str(r["image_id"]) for r in g),
            padded_hw=f"{g[0]['padded_h_batch']}x{g[0]['padded_w_batch']}",
            num_anchor_batch=g[0]["num_anchor_batch"],
            rows_list=" ".join(str(r["num_gt"] + 1) for r in g),
            num_anchor_alone_list=" ".join(str(r["num_anchor_alone"]) for r in g),
            num_anchor_per_gpu_list=" ".join(str(r["num_anchor_per_gpu"]) for r in g),
            sum_cells_batch=sum((r["num_gt"] + 1) * r["num_anchor_batch"] for r in g),
        ))
    write_csv(out / "batches.csv", brows, list(brows[0].keys()))

    G = [r["num_gt"] for r in rows]
    summary = dict(
        source="parquet" if args.parquet else "json",
        n_images_in_source=n_source_images if n_source_images is not None else len(recs),
        n_kept=len(rows), skipped=skipped,
        n_crowd_annotations_dropped=int(sum(r["n_crowd_dropped"] for r in rows)),
        header_check=header, batch_size=bs, images_per_gpu=args.images_per_gpu,
        num_gt=q4(G),
        num_anchor_alone=q4([r["num_anchor_alone"] for r in rows]),
        num_anchor_batch=q4([r["num_anchor_batch"] for r in rows]),
        num_anchor_per_gpu=q4([r["num_anchor_per_gpu"] for r in rows]),
        rows_gt_64=int(sum(1 for g in G if g + 1 > 64)),
        total_mass_alone=int(sum(r["num_anchor_alone"] for r in rows)),
        total_mass_batch=int(sum(r["num_anchor_batch"] for r in rows)),
        inputs=input_identity(args),
        command=" ".join(sys.argv),
    )
    with open(out / "shape_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("n_kept", "skipped", "header_check", "num_gt",
                                              "num_anchor_alone", "rows_gt_64")}, indent=1))


# ----------------------------------------------------------------------------
# mode 2: capture
# ----------------------------------------------------------------------------
def ota_head_inputs(model, x, image_sizes, feats, head):
    """Per image (shifts per level, cls logits [A, 80], ltrb [A, 4]) from torchvision FCOS
    outputs, in the layout OTA's get_ground_truth consumes (all detached).

    Points are torchvision's anchor centers; predicted boxes are decoded with its box
    coder and expressed as (l, t, r, b) pixel distances from the point.
    """
    import torch
    from torchvision.models.detection.image_list import ImageList

    counts = [f.shape[-2] * f.shape[-1] for f in feats]
    anchors = model.anchor_generator(ImageList(x, image_sizes), feats)
    cat_index = torch.tensor(COCO80_IDS, device=x.device)
    out = []
    for i, anc in enumerate(anchors):
        pred = model.box_coder.decode(head["bbox_regression"][i].detach(), anc)
        ctr = (anc[:, :2] + anc[:, 2:]) / 2
        ltrb = torch.cat((ctr - pred[:, :2], pred[:, 2:] - ctr), dim=-1).contiguous()
        cls = head["cls_logits"][i].detach().index_select(1, cat_index).contiguous()
        out.append((list(torch.split(ctr.contiguous(), counts)), cls, ltrb))
    return out


def build_model(weights_path, device):
    """torchvision.models.detection.fcos_resnet50_fpn with COCO_V1 weights, built
    exactly as the builder does (FrozenBatchNorm2d, returned_layers [2,3,4],
    LastLevelP6P7(256,256), 91 classes) but loading the local weights file."""
    import torch
    from torchvision.models import resnet50
    from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
    from torchvision.models.detection.fcos import FCOS
    from torchvision.ops import misc as misc_nn_ops
    from torchvision.ops.feature_pyramid_network import LastLevelP6P7

    backbone = resnet50(weights=None, norm_layer=misc_nn_ops.FrozenBatchNorm2d)
    backbone = _resnet_fpn_extractor(backbone, 3, returned_layers=[2, 3, 4],
                                     extra_blocks=LastLevelP6P7(256, 256))
    model = FCOS(backbone, 91)
    sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    return model.eval().to(device)


def load_image(data, nh, nw, orig_hw):
    """cvpods read + ResizeTransform (PIL bilinear on uint8), RGB, torchvision normalization."""
    import io
    import torch
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB")
        if (im.size[1], im.size[0]) != tuple(orig_hw):
            raise RuntimeError(f"image size {im.size} != annotation {orig_hw}")
        im = im.resize((nw, nh), Image.BILINEAR)
        a = np.asarray(im, dtype=np.uint8)
    t = torch.from_numpy(a.copy()).permute(2, 0, 1).float().div_(255.0)
    mean = torch.tensor(TV_MEAN).view(3, 1, 1)
    std = torch.tensor(TV_STD).view(3, 1, 1)
    return (t - mean) / std


def env_info(device):
    import torch
    import torchvision
    import PIL
    info = dict(
        python=sys.version.split()[0], platform=platform.platform(),
        torch=torch.__version__, torchvision=torchvision.__version__,
        numpy=np.__version__, pillow=PIL.__version__,
        cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(device),
        gpu_capability=list(torch.cuda.get_device_capability(device)),
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
    )
    try:
        info["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        info["nvidia_smi"] = None
    return info


def run_capture(args):
    import torch
    from torchvision.models.detection.fcos import FCOS_ResNet50_FPN_Weights
    sys.path.insert(0, str(HERE))
    from ota_official import OTAAssigner

    if not torch.cuda.is_available():
        raise SystemExit("capture mode needs a CUDA GPU")
    device = torch.device(args.device)
    # Official OTA ran in FP32 on V100 (no TF32). Keep FP32 semantics on Ampere/Ada.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    wsha = sha256_file(args.weights)
    if not wsha.startswith("99b0c9b7"):
        raise SystemExit(f"weights sha256 {wsha} does not match torchvision COCO_V1 (99b0c9b7...)")

    tv_cats = FCOS_ResNet50_FPN_Weights.COCO_V1.meta["categories"]
    # torchvision channel index == COCO category id; unused ids are "N/A".
    if len(tv_cats) != 91 or any(tv_cats[i] == "N/A" for i in COCO80_IDS) or \
            sum(n != "N/A" and n != "__background__" for n in tv_cats) != 80:
        raise SystemExit("torchvision COCO category table does not match COCO80_IDS")
    recs, _ = load_records(args)
    kept, skipped = scan_dataset(recs)
    bs = args.batch_size
    if args.num_images % bs:
        raise SystemExit("--num-images must be a multiple of --batch-size")
    pool = kept[:args.num_images]
    if len(pool) < args.num_images:
        raise SystemExit(f"only {len(pool)} usable images")
    pads = group_pad(pool, args.pad_group_size or bs)

    model = build_model(args.weights, device)
    assigner = OTAAssigner(
        num_classes=OTA["NUM_CLASSES"], fpn_strides=OTA["FPN_STRIDES"],
        focal_loss_alpha=OTA["FOCAL_LOSS_ALPHA"], focal_loss_gamma=OTA["FOCAL_LOSS_GAMMA"],
        reg_weight=OTA["REG_WEIGHT"], top_candidates=OTA["TOP_CANDIDATES"],
        sinkhorn_eps=OTA["SINKHORN_EPS"], sinkhorn_iter=OTA["SINKHORN_ITER"],
        bbox_reg_weights=OTA["BBOX_REG_WEIGHTS"])

    out = Path(args.out_dir)
    (out / "problems").mkdir(parents=True, exist_ok=True)
    prob_rows, time_rows, manifest_probs = [], [], []
    shift_mismatch_levels = 0

    for b in range(len(pool) // bs):
        recs = pool[b * bs:(b + 1) * bs]
        rpads = pads[b * bs:(b + 1) * bs]
        inputs = []
        jpegs = {r["image_id"]: data for r, data in iter_images(args, recs)}
        with torch.no_grad():
            for r, (hp, wp) in zip(recs, rpads):
                nh, nw = r["resized_h"], r["resized_w"]
                if jpegs.get(r["image_id"]) is None:
                    raise SystemExit(f"image {r['image_id']} not found in the image source")
                img = load_image(jpegs.pop(r["image_id"]), nh, nw, (r["orig_h"], r["orig_w"]))
                x = torch.zeros((1, 3, hp, wp))
                x[0, :, :nh, :nw] = img
                x = x.to(device)
                feats = list(model.backbone(x).values())
                head = model.head(feats)
                shifts, cls, ltrb = ota_head_inputs(model, x, [(nh, nw)], feats, head)[0]
                sizes = [tuple(f.shape[-2:]) for f in feats]
                if sizes != level_sizes(hp, wp):
                    raise RuntimeError(f"feature sizes {sizes} != {level_sizes(hp, wp)}")
                for (gh, gw), st in zip(sizes, OTA["FPN_STRIDES"]):
                    if (hp // gh, wp // gw) != (st, st):
                        shift_mismatch_levels += 1
                inputs.append(dict(
                    shifts=shifts, cls=cls, ltrb=ltrb,
                    boxes=torch.from_numpy(r["boxes"]).to(device),
                    classes=torch.from_numpy(r["classes"]).to(device),
                    level_hw=sizes, padded=(hp, wp)))
                del feats, head, x

        # capture pass (also warms up the jit-scripted focal loss)
        results = []
        for r, inp in zip(recs, inputs):
            res = assigner.assign_one_image(inp["shifts"], inp["boxes"], inp["classes"],
                                            inp["cls"], inp["ltrb"])
            results.append(res)
        torch.cuda.synchronize()
        for k, (r, inp, res) in enumerate(zip(recs, inputs, results)):
            C = res["C"].float().cpu().numpy()
            mu = res["mu"].cpu().numpy()
            nu = res["nu"].cpu().numpy()
            pi = res["pi"].float().cpu().numpy()
            cost = np.float32(res["cost"].item())
            eps = np.float32(OTA["SINKHORN_EPS"])
            G, A = len(r["boxes"]), C.shape[1]
            assert C.shape == (G + 1, A) and mu.shape == (G + 1,) and nu.shape == (A,)
            mass = float(mu.astype(np.float64).sum())
            pi64 = pi.astype(np.float64)
            row_err = pi64.sum(1) - mu
            col_err = pi64.sum(0) - nu
            ious = res["ious"]; inb = res["is_in_boxes"]
            best_iou = (ious * inb.float()).max(dim=1).values.mean().item()
            name = f"b{b:02d}_i{k:02d}_{r['image_id']:012d}.npz"
            arrays = dict(C=C, mu=mu, nu=nu, eps=np.asarray(eps), pi_ref=pi,
                          cost_ref=np.asarray(cost))
            np.savez_compressed(out / "problems" / name, **arrays,
                                image_id=np.int64(r["image_id"]),
                                gt_boxes=r["boxes"], gt_classes=r["classes"],
                                resized_hw=np.array([r["resized_h"], r["resized_w"]], np.int32),
                                padded_hw=np.array(inp["padded"], np.int32),
                                level_hw=np.array(inp["level_hw"], np.int32))
            row = dict(
                file=f"problems/{name}", image_id=r["image_id"], batch=b, pos=k,
                num_gt=G, rows=G + 1, num_anchor=A,
                resized_hw=f"{r['resized_h']}x{r['resized_w']}",
                padded_hw=f"{inp['padded'][0]}x{inp['padded'][1]}",
                mass=mass, mu_bg=float(mu[-1]), dynamic_k_sum=float(mu[:-1].sum()),
                candidate_anchors=int(inb.any(dim=0).sum().item()),
                mean_best_candidate_iou=best_iou,
                fg_anchors=int((res["gt_classes"] != OTA["NUM_CLASSES"]).sum().item()),
                row_res_l1_rel=float(np.abs(row_err).sum() / mass),
                col_res_l1_rel=float(np.abs(col_err).sum() / mass),
                row_res_max_abs=float(np.abs(row_err).max()),
                col_res_max_abs=float(np.abs(col_err).max()),
                pi_nonfinite=int((~np.isfinite(pi)).sum()),
                cost_ref=float(cost),
                file_bytes=(out / "problems" / name).stat().st_size,
            )
            prob_rows.append(row)
            manifest_probs.append(dict(
                file=row["file"], image_id=r["image_id"], batch=b, pos=k,
                shape_C=[G + 1, A], dtype="float32",
                sha256={n: sha256_array(a) for n, a in arrays.items()}))
        del results

        # timing: official per-image loop (cost build + dynamic k + Sinkhorn + assignment)
        loop_ms, sk_ms = [], []
        for rep in range(args.timing_repeats):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for inp in inputs:
                assigner.assign_one_image(inp["shifts"], inp["boxes"], inp["classes"],
                                          inp["cls"], inp["ltrb"])
            torch.cuda.synchronize(); loop_ms.append((time.perf_counter() - t0) * 1e3)
        # Sinkhorn-only part, on the problems just built
        probs = []
        for inp in inputs:
            res = assigner.assign_one_image(inp["shifts"], inp["boxes"], inp["classes"],
                                            inp["cls"], inp["ltrb"])
            probs.append((res["mu"], res["nu"], res["C"]))
        for rep in range(args.timing_repeats):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for mu_t, nu_t, C_t in probs:
                assigner.sinkhorn(mu_t, nu_t, C_t)
            torch.cuda.synchronize(); sk_ms.append((time.perf_counter() - t0) * 1e3)
        for rep in range(args.timing_repeats):
            time_rows.append(dict(batch=b, rep=rep, loop_ms=loop_ms[rep], sinkhorn_ms=sk_ms[rep]))
        print(f"batch {b}: rows {[len(r['boxes']) + 1 for r in recs]} A {inputs[0]['padded']} "
              f"loop median {np.median(loop_ms):.1f} ms, sinkhorn median {np.median(sk_ms):.1f} ms",
              flush=True)
        del inputs, probs
        torch.cuda.empty_cache()

    write_csv(out / "problems.csv", prob_rows, list(prob_rows[0].keys()))
    write_csv(out / "timing.csv", time_rows, list(time_rows[0].keys()))
    manifest = dict(
        description=("OTA assignment costs evaluated at a COCO-trained FCOS checkpoint "
                     "(torchvision fcos_resnet50_fpn COCO_V1), not from the OTA training run. "
                     "Assignment code: official OTA get_ground_truth + SinkhornDistance."),
        command=" ".join(sys.argv),
        selection=dict(rule="first N usable COCO val2017 images in ascending image id; "
                            "consecutive batches", num_images=args.num_images, batch_size=bs,
                       pad_group_size=args.pad_group_size or bs, skipped_before_pool=skipped,
                       image_ids=[r["image_id"] for r in pool]),
        ota_constants=OTA,
        normalization=dict(mean=TV_MEAN, std=TV_STD, color="RGB", scale="[0,1]"),
        shift_levels_with_non_nominal_stride=shift_mismatch_levels,
        timing_repeats=args.timing_repeats,
        sources=SOURCES,
        inputs=dict(source="parquet" if args.parquet else "json", weights_sha256=wsha,
                    **input_identity(args)),
        class_mapping="contiguous class c -> torchvision logit channel COCO80_IDS[c] (COCO category id)",
        scripts={p.name: sha256_file(p) for p in (HERE / "capture_ota.py", HERE / "ota_official.py")},
        git=git_info(HERE),
        environment=env_info(device),
        npz_keys=dict(C="(G+1,A) float32 cost, last row = background",
                      mu="(G+1,) float32 supply", nu="(A,) float32 demand (ones)",
                      eps="scalar float32", pi_ref="(G+1,A) float32 official Sinkhorn plan (before OTA's row rescale)",
                      cost_ref="scalar float32 sum(pi*C)",
                      extra="image_id, gt_boxes (resized xyxy), gt_classes (0..79), resized_hw, padded_hw, level_hw"),
        problems=manifest_probs,
    )
    with open(out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)


# ----------------------------------------------------------------------------
# STATS.md
# ----------------------------------------------------------------------------
def fmt(d, nd=0):
    if not d or d.get("n", 0) == 0:
        return "n/a"
    f = (lambda v: f"{v:.{nd}f}") if nd else (lambda v: f"{v:g}")
    return f"min {f(d['min'])} / median {f(d['median'])} / p90 {f(d['p90'])} / max {f(d['max'])} (n={d['n']})"


def fmt_e(d):
    return (f"min {d['min']:.3e} / median {d['median']:.3e} / p90 {d['p90']:.3e} / "
            f"max {d['max']:.3e} (n={d['n']})")


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_stats(out_dir):
    out = Path(out_dir)
    L = ["# OTA capture statistics", ""]
    L += ["Matrices are OTA assignment costs evaluated at a COCO-trained FCOS checkpoint "
          "(torchvision fcos_resnet50_fpn COCO_V1), not from the OTA training run. "
          "Generated by capture_ota.py; see README.md there for every deviation.", ""]
    if (out / "shape_summary.json").exists():
        s = json.load(open(out / "shape_summary.json", encoding="utf-8"))
        L += ["## Shape distribution over the scanned images (`shapes.csv`, `batches.csv`)", "",
              f"- Command: `{s['command']}`",
              f"- Source: {s['source']}; images in source: {s['n_images_in_source']}; kept: {s['n_kept']}; "
              f"skipped: {s['skipped']}; crowd annotations dropped from kept images: {s['n_crowd_annotations_dropped']}",
              f"- Image header check against json: {s['header_check']}",
              f"- G (num_gt): {fmt(s['num_gt'])}",
              f"- A, image padded alone to /32: {fmt(s['num_anchor_alone'])}",
              f"- A, padded with its consecutive batch of {s['batch_size']}: {fmt(s['num_anchor_batch'])}",
              f"- A, padded with consecutive groups of {s['images_per_gpu']} (per-GPU share of IMS_PER_BATCH=16 on 8 GPUs): {fmt(s['num_anchor_per_gpu'])}",
              f"- Problems with G+1 > 64: {s['rows_gt_64']} of {s['n_kept']}",
              f"- Total mass (sum of A): alone {s['total_mass_alone']:,}; batch-padded {s['total_mass_batch']:,}", ""]
        b = read_csv(out / "batches.csv")[0]
        L += [f"Example batch {b['batch_index']} ({b['n_images']} images, padded {b['padded_hw']}, A={b['num_anchor_batch']}):", "",
              f"- rows (G+1): {b['rows_list']}",
              f"- A if each image were padded alone: {b['num_anchor_alone_list']}",
              f"- A with per-GPU pairs: {b['num_anchor_per_gpu_list']}", ""]
    if (out / "problems.csv").exists():
        P = read_csv(out / "problems.csv")
        T = read_csv(out / "timing.csv")
        m = json.load(open(out / "manifest.json", encoding="utf-8"))
        e = m["environment"]
        G = [int(r["num_gt"]) for r in P]
        A = [int(r["num_anchor"]) for r in P]
        per_batch_loop = defaultdict(list); per_batch_sk = defaultdict(list)
        for t in T:
            per_batch_loop[t["batch"]].append(float(t["loop_ms"]))
            per_batch_sk[t["batch"]].append(float(t["sinkhorn_ms"]))
        bl = [float(np.median(v)) for v in per_batch_loop.values()]
        bsk = [float(np.median(v)) for v in per_batch_sk.values()]
        L += ["## Captured pool (`problems/*.npz`, `problems.csv`, `manifest.json`)", "",
              f"- Command: `{m['command']}`",
              f"- Device: {e['gpu']} (cc {e['gpu_capability']}); torch {e['torch']}, CUDA {e['cuda_runtime']}, "
              f"cuDNN {e['cudnn']}, torchvision {e['torchvision']}; TF32 off; nvidia-smi: {e['nvidia_smi']}",
              f"- Git HEAD of script repo: {m['git']['head']}; script dir status: `{m['git']['status_of_script_dir'] or 'clean'}`",
              f"- Input source: {m['inputs']['source']}; skipped before pool: {m['selection']['skipped_before_pool']}",
              f"- Problems: {len(P)} ({len(bl)} batches x {m['selection']['batch_size']}), pad group {m['selection']['pad_group_size']}",
              f"- G: {fmt(q4(G))}",
              f"- A: {fmt(q4(A))}",
              f"- G+1 > 64: {sum(1 for g in G if g + 1 > 64)}",
              f"- Total mass (sum over problems of sum(mu) = A): {sum(float(r['mass']) for r in P):,.0f}",
              f"- Background supply mu[-1]: {fmt(q4([float(r['mu_bg']) for r in P]))}",
              f"- Dynamic-k sum (sum of mu[:-1]): {fmt(q4([float(r['dynamic_k_sum']) for r in P]))}",
              f"- Mean best candidate IoU per image (prediction quality sanity): {fmt(q4([float(r['mean_best_candidate_iou']) for r in P]), 3)}",
              f"- Non-finite entries in pi: {sum(int(r['pi_nonfinite']) for r in P)}", "",
              "### Official solver marginal residuals after 50 iterations (float32 plan, sums in float64)", "",
              f"- Row side  sum_i |pi 1 - mu|_i / mass: {fmt_e(q4([float(r['row_res_l1_rel']) for r in P]))}",
              f"- Column side sum_j |pi^T 1 - nu|_j / mass: {fmt_e(q4([float(r['col_res_l1_rel']) for r in P]))}",
              f"- Row max abs error: {fmt_e(q4([float(r['row_res_max_abs']) for r in P]))}",
              f"- Column max abs error: {fmt_e(q4([float(r['col_res_max_abs']) for r in P]))}", "",
              f"### Timing of the official per-image loop per batch ({m['timing_repeats']} repeats per batch, CUDA-synchronized)", "",
              "Per batch value = median of repeats; the table reports the distribution over batches.", "",
              f"- Full loop (cost construction + dynamic k + SinkhornDistance + assignment), ms/batch: {fmt(q4(bl), 1)}",
              f"- SinkhornDistance calls only, ms/batch: {fmt(q4(bsk), 1)}", ""]
        if "RTX" in e["gpu"] or "Laptop" in e["gpu"]:
            L += ["These numbers come from a local development run on a laptop GPU. They are not "
                  "A100 performance evidence.", ""]
    with open(out / "STATS.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ann-json", help="instances_val2017.json (source A; images from --image-dir)")
    src.add_argument("--parquet", nargs="+",
                     help="HF detection-datasets/coco val-*.parquet shards (source B; images inside)")
    ap.add_argument("--image-dir", default=None, help="directory with val2017 *.jpg (source A)")
    ap.add_argument("--crowd-ids", default=str(HERE / "coco_val2017_crowd_ann_ids.txt"),
                    help="crowd annotation ids for source B")
    ap.add_argument("--weights", default=None, help=f"path to {WEIGHTS_FILE}")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-images", type=int, default=None,
                    help="capture: pool size (default 320); shape stats: limit (default all)")
    ap.add_argument("--batch-size", type=int, default=OTA["IMS_PER_BATCH"])
    ap.add_argument("--pad-group-size", type=int, default=None,
                    help="capture: images padded together (default = batch size, i.e. one device "
                         "holding the whole batch; 2 = per-GPU share on 8 GPUs; 1 = no cross-image padding)")
    ap.add_argument("--images-per-gpu", type=int, default=2,
                    help="shape stats: group size for the per-GPU padding column")
    ap.add_argument("--timing-repeats", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shape-stats-only", action="store_true")
    args = ap.parse_args()
    if args.shape_stats_only:
        run_shape_stats(args)
    else:
        if not args.weights or not (args.parquet or args.image_dir):
            ap.error("capture mode needs --weights and an image source (--image-dir or --parquet)")
        args.num_images = args.num_images or 320
        run_capture(args)
    write_stats(args.out_dir)


if __name__ == "__main__":
    main()
