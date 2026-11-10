# OTA label-assignment OT problems (COCO val2017)

This folder captures the optimal-transport problems that OTA (Ge et al., CVPR 2021,
arXiv:2103.14259) solves in every training step, using real COCO val2017 images and
a real trained detector. The saved problems feed the batched OT solver benchmark.

**What the matrices are:** OTA assignment costs evaluated at a COCO-trained FCOS
checkpoint (torchvision `fcos_resnet50_fpn`, weights `COCO_V1`). They are not taken
from the OTA training run. The assignment code is the official OTA code, copied
verbatim into `ota_official.py`.

## Files

| File | Purpose |
|---|---|
| `capture_ota.py` | The entry point. Shape statistics (`--shape-stats-only`) and capture (the default mode). Also writes `STATS.md`. |
| `ota_official.py` | Verbatim copies of OTA `get_ious_and_iou_loss`, `SinkhornDistance`, the `get_ground_truth` loop body, and the cvpods focal loss and `Shift2BoxTransform`. Edits are marked `ADAPTED`. The loop body is split at the Sinkhorn call (`build_problem`, `assign_from_plan`, recombined in `assign_one_image`) so that `benchmarks/ota/layer.py step-share` can put another solver in its place. |
| `layer.py` | Table 1(a) driver (`bench_layer ota`, `bench_step ota`): reads `problems/*.npz` and times the official loop against the other solvers on the same map. |
| `coco_val2017_crowd_ann_ids.txt` | The 446 val2017 annotation ids with `iscrowd=1`, taken from `instances_val2017.json`. The parquet source needs this list because it drops the crowd flag. |

## Inputs to fetch

Use either source. On all 32 test images both sources produced bit-identical arrays.

**Source B: Hugging Face parquet** (images are embedded; no COCO json needed)
- `detection-datasets/coco`, revision `cf0b22332314a937e9dc8a1957b21725430bb41d`:
  - `data/val-00000-of-00002-c4f2e391ee4aba11.parquet` (403,698,375 B, sha256 `dc7a465827eab75e825eb38c9993e6b04fcf918fc2f034504d5760aedfa71d7c`)
  - `data/val-00001-of-00002-7af5414a3b178949.parquet` (403,728,505 B, sha256 `fa7fcf60b688c5555b92778ca9654da9400c72d1612b09f3a094a18266e8d859`)
  - URL: `https://huggingface.co/datasets/detection-datasets/coco/resolve/<revision>/data/<file>`
- The script checks each shard's sha256 against the HF LFS oid and records it.

**Source A: official COCO**
- `http://images.cocodataset.org/zips/val2017.zip` (unzip to `val2017/`)
- `http://images.cocodataset.org/annotations/annotations_trainval2017.zip` (only `annotations/instances_val2017.json` is used)

**Weights**
- `https://download.pytorch.org/models/fcos_resnet50_fpn_coco-99b0c9b7.pth` (the script checks the sha256 prefix `99b0c9b7`)

**Python packages:** `torch` with CUDA, a matching `torchvision`, `numpy`, `pillow`, and `pyarrow` (needed for source B). No GPU torchvision ops are used, so a CPU build of torchvision also works.

## Reproduce

```bash
OUT=/path/to/inloop_capture/ota
PQ="val-00000-of-00002-c4f2e391ee4aba11.parquet val-00001-of-00002-7af5414a3b178949.parquet"
# 1) shape distribution over all annotated val images (no GPU, no weights)
python capture_ota.py --shape-stats-only --parquet $PQ --out-dir $OUT
# 2) 320-image pool = 20 consecutive batches of 16 in image-id order, plus reference and timing
python capture_ota.py --parquet $PQ --weights fcos_resnet50_fpn_coco-99b0c9b7.pth \
    --out-dir $OUT --num-images 320
# Source A instead: replace "--parquet $PQ" with
#   --ann-json annotations/instances_val2017.json --image-dir val2017
```

Both steps write to the same `--out-dir`. `STATS.md` is rebuilt from everything there.
Other options: `--batch-size` (default 16), `--pad-group-size` (default = batch size;
see deviation 6), `--timing-repeats` (default 3), `--device`.

## Outputs

- `shapes.csv`: one row per usable image. Columns: G, resized size, and A under three padding
  rules (image alone, the whole batch of 16, consecutive pairs). `batches.csv`: the per-batch
  lists of rows G+1 and A. `shape_summary.json`: the distribution summary.
- `problems/bBB_iII_<image_id>.npz` holds `C` ((G+1)×A float32, the last row is background), `mu`, `nu`,
  `eps`, `pi_ref` (the official `SinkhornDistance` plan before OTA's per-row rescale), and `cost_ref`
  (sum(pi·C)). Provenance fields: `image_id`, `gt_boxes` (resized xyxy), `gt_classes` (0..79),
  `resized_hw`, `padded_hw`, `level_hw`.
- `problems.csv`: per-problem shape, mass, dynamic k, marginal residuals, and file size.
  `timing.csv`: per batch and repeat, the time of the full loop and of the Sinkhorn calls alone.
- `manifest.json`: image ids, shapes, sha256 of every saved array, input hashes, sources,
  licenses, versions, GPU, git HEAD, and the command.

## Official constants used

These come from `config.py` @2c85b4d plus the cvpods `FCOSConfig` defaults that it does not override:
REG_WEIGHT 1.5, SINKHORN_EPS 0.1, SINKHORN_ITER 50, TOP_CANDIDATES 20, focal alpha 0.25
and gamma 2.0, 80 classes, strides 8/16/32/64/128, IMS_PER_BATCH 16, short edge 800, max 1333,
size divisibility 32 (the cvpods FPN uses `in_strides[-1]`), shift offset 0.0.

- The center-sampling radius in the assignment is the value `2.5` hard-coded in
  `get_ground_truth`. `config.py`'s `CENTER_SAMPLING_RADIUS=1.5` is not read there.
- The regression term of the cost uses `loss_type='iou'`, i.e. −log IoU. It does not use the
  config's `IOU_LOSS_TYPE="giou"`, which only applies to the training loss.

## Deviations from the official OTA pipeline

1. **Network and checkpoint.** Predictions come from torchvision FCOS R50-FPN trained on COCO, evaluated
   on val images. They do not come from an OTA model at an intermediate training step.
   - The cost therefore reflects a converged detector. Candidate IoUs are high: in the local 32-image run,
     the per-image mean of each GT's best candidate IoU had a median of 0.90.
   - OTA's head has an IoU branch on the regression tower, while torchvision has a centerness
     branch. Neither enters `get_ground_truth`, so the difference does not change how C is built.
   - Box regression: OTA uses `relu(Scale_l(x)) * stride` (NORM_REG_TARGETS). torchvision uses
     `relu(x)` times the anchor size (8…128) through `BoxLinearCoder`, with no learnable per-level
     scale. We decode with torchvision's coder and convert to ltrb pixel distances from the anchor
     point, which is the quantity OTA feeds to `get_ious_and_iou_loss`.
   - Backbone: OTA uses the cvpods ResNet-50 with MSRA weights and BGR 0–255 input. torchvision
     uses its own ResNet-50 with RGB input normalized by ImageNet mean and std. We use the
     torchvision normalization, because the weights require it.
   - FPN: both build P6 and P7 from P5.
   - Classes: torchvision's logits are 91-way and indexed by COCO category id. We keep the 80
     channels `COCO80_IDS[c]` for contiguous class c, in the sorted-id order that cvpods uses.
2. **Point locations at P6/P7.** Points follow torchvision's `AnchorGenerator`, whose spacing is
   `padded_size // feature_size` per axis. This equals OTA's fixed 64 and 128 only when the padded
   size is divisible by them.
   - In the local run (padded 1216×1344), only P7 differed: spacing 121/122 instead of 128, on 110
     of 34025 points.
   - `manifest.json` counts the affected levels.
   - P3–P5 are identical, and the center-sampling radius still uses OTA's nominal strides.
3. **Preprocessing.** The resize follows cvpods `ResizeShortestEdge` (PIL bilinear on uint8), not
   torchvision's `GeneralizedRCNNTransform`. Train-time `RandomFlip` is not applied.
4. **Ground truth.** As in the cvpods COCO mapper, the script drops crowd annotations, clips boxes
   to the image, and drops empty boxes. The detectron2-style mask-emptiness filter is not
   replicated; whether cvpods applies it without MASK_ON is unverified.
5. **`torch.arange(num_anchor)[fg_mask]`** becomes `[fg_mask.cpu()]`, because torch ≥ 2 rejects a
   CUDA mask on a CPU tensor. The values and the device-to-host copy are unchanged.
6. **Padding.** By default all 16 images of a batch share one padded tensor, as if one device held
   IMS_PER_BATCH=16, so every problem in a batch has the same A.
   - OTA's config gives only the total batch of 16. Its GPU count is not in `config.py`
     (unverified; a typical setup is 8 GPUs × 2 images).
   - `shapes.csv` also reports A for per-pair padding and for no cross-image padding.
     `--pad-group-size 2` or `1` captures those variants.
   - Padded points outside every GT box cost 1e6 in all GT rows.
7. **Numerics and timing.** FP32 throughout, with TF32 disabled for cuDNN and matmul, matching
   OTA's FP32 V100 setting. The timing covers only the per-image loop body of `get_ground_truth`,
   CUDA-synchronized around each batch. It excludes the network forward pass and the
   head-output permute/concat.
8. **cvpods version.** OTA does not pin a cvpods commit. We used cvpods master `2deea5d` for the
   focal loss, `Shift2BoxTransform`, the resize rule, and the config defaults.

## Licenses

- OTA code (Megvii-BaseDetection/OTA, commit 2c85b4d0f9031396854aae969330dde2ab5eacbd) and cvpods (Megvii-BaseDetection/cvpods): Apache-2.0.
- torchvision FCOS weights: BSD-3-Clause.
- COCO annotations: CC BY 4.0, © COCO Consortium. This covers `coco_val2017_crowd_ann_ids.txt`, which is derived from them.
- COCO images: Flickr terms of use, with a license per image in the json.
- The HF parquet repackages the same images and annotations. Its dataset card declares no separate license.
