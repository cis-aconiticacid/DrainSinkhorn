# Benchmarks

These scripts are a cleaned-up repackaging of the scripts behind the paper's numbers: the same workloads,
parameters, accuracy gates, timing boundaries and protocol, written so that each use case reads in one file.
Numbers differ across CPUs and GPUs. To reproduce the paper exactly, the original scripts are available from
the authors on request.

Run every command from the DrainSinkhorn root (the folder with `src/` and `benchmarks/`), as
`python benchmarks/<script>.py ...`. The scripts import the solver from `src/`.

| Script | Contents |
|---|---|
| `bench_inference.py` | Batches of independent problems solved to a tolerance: Table 2, Table 3 and the appendix inference experiments, one mode each. |
| `inference_checks.py` | Checks behind the inference tables: GeomLoss step counts, OTT-JAX `n_iters`, the Nsight profile, resident capacity. |
| `bench_training_layers.py` | Fixed-iteration training layers timed alone: Table 1(a) OTA, (b) mHC, (c) GeoTransformer; layer memory. |
| `bench_training_step.py` | Whole training steps with the OT layer inside the model: mHC GPT, DM-Count, OTA, GeoTransformer. |
| `train_mhc_gpt.py` | The mHC GPT: capture of its Sinkhorn inputs, 2,500-step training with one Sinkhorn implementation. |
| `prepare_inputs.py` | Preparation and capture of every input. |
| `analyze.py` | Ratios paired per outer block, medians, ranges and bootstrap intervals; the rows of the tables. |
| `third_party/` | `ota_official.py`: the official OTA assignment code (Megvii-BaseDetection/OTA `2c85b4d`, cvpods `2deea5d`, Apache-2.0), split at the Sinkhorn call so another solver can take its place; edits are marked `ADAPTED`. `coco_val2017_crowd_ann_ids.txt`: the crowd annotation ids of COCO val2017 (CC BY 4.0). |
| `env/` | Container recipes, the LogSinkhornGPU build, the cuDNN preload for OTT-JAX, the GeoTransformer setup. |

Each script's docstring gives its use case, the compared methods, the cost convention, the accuracy gate,
the timing boundary and usage examples (`python benchmarks/<script>.py --help`).

## Protocol

- Every method runs in its own fresh process. Outer blocks rotate the order of the methods on one GPU. In
  each block a method runs untimed warm-up calls, then timed calls; the block keeps their median.
  `analyze.py` pairs the methods within each block and reports the median and range of the per-block
  ratios and a 95% bootstrap interval over blocks.
- Inference (tolerance) runs: tolerance 1e-4 on each instance's marginal residual, checked every 5
  iterations, up to the workload's cap. A timed call runs from the inputs on the device to the output of the
  common FP32 consumer, including each method's own preparation. Gate: every instance's two-sided marginal
  L1 residual at most 2e-3, on every timed call; `audit` re-evaluates the returned solutions in FP64.
- Fixed-iteration (training) runs: every method computes the same K-step map. Gate, untimed, in block 0:
  forward within 1e-4 of the map evaluated in FP64 (maximum absolute error), input gradient within 1e-3
  (relative L2) where there is a backward.
- A method that fails a gate is marked and gets no ratio; it is not counted as a loss.
- Settings a method needs to be measured fairly are kept and commented in the code: OTT-JAX runs with
  `jax_default_matmul_precision="highest"`, `min_iterations=0` in tolerance runs and `min_iterations =
  max_iterations` in fixed runs, and its timed fixed-iteration call returns only the plan; TF32 is off for
  every method; POT's L2 stop is set to tau / sqrt(n); GeomLoss uses the smallest annealing step count that
  passes the gate; methods that update the other potential first run on transposed views (OTA's
  column-first order); padded entries get OTA's mask cost 1e6 in POT and OTT-JAX; OTT-JAX runs with the
  environment's cuDNN preloaded (`source benchmarks/env/cudnn_preload.sh`).

## Paper place to command

`D=data`, `O=results`. `OPP` holds the opponents' code (`triton-sinkhorn/`, `mhc-proj/`, `geotransformer/`,
`DM-Count/`). `ENV` is the per-method `PYTHONPATH` map of the paper runs, for example
`'{"default": "envs/triton-3.7.1", "pytorch": "", "pytorch_compiled": "", "pytorch_graphs": "", "official": "", "tilelang": "OPP/tilelang-overlay", "tilelang_graph": "OPP/tilelang-overlay"}'`:
Triton 3.7.1 for DrainSinkhorn and the Triton opponents, the bundled Triton for the PyTorch loops, TileLang
in its own overlay. Each timing command is followed by `python benchmarks/analyze.py <its CSV>`; the script
names below stand for `python benchmarks/<script>`.

| Paper place | Command |
|---|---|
| Table 1(a), OTA layer, 2 and 16 images per call | `prepare_inputs.py ota --parquet ... --weights ... --out $D/ota/capture_pg2 --pad-group-size 2`, and `--out $D/ota/capture`; `bench_training_layers.py ota --problems $D/ota/capture_pg2/problems --call-size 2 --arm-env ENV`, and `--problems $D/ota/capture/problems` |
| Table 1(a), OTT-JAX padded to one shape (Section 5.2, appendix) | `bench_training_layers.py ota ... --arms drain,ott_jax,ott_jax_bucketed` |
| Table 1(a), last column, share of the step | `bench_training_step.py ota --problems $D/ota/capture_pg2/problems --parquet ... --weights ... --steps 0-19 --offsets 0,2,4,6,8,10,12,14 --images 2`; `--problems $D/ota/capture/problems --steps 0-19 --images 16` |
| Table 1(b), captured mHC inputs | `prepare_inputs.py mhc-tokens --out $D/mhc_data`; `train_mhc_gpt.py --arm pytorch --seed 1337 --data $D/mhc_data --capture-steps 0,100,500,1250,2500 --capture-dir $D/mhc_captures --eval-every 2500 --eval-batches 8 --output $D/mhc_captures/train_log.json`; `prepare_inputs.py mhc-select --captures $D/mhc_captures --out $D/mhc_inputs`; `bench_training_layers.py mhc --logits $D/mhc_inputs/I.npz --opponents OPP --arm-env ENV` for I = `mhc_step2500_all16`, `mhc_step2500_layer05_hard`, `mhc_step2500_layer09_medium`, `mhc_step2500_layer14_easy` |
| Table 1(b), appendix sigma = 1 and sigma = 10 tables | `bench_training_layers.py mhc --n 4 --batch B --sigma S` for B = 16384, 131072, 1048576 and S = 1, 10; `--n 8` for B = 16384, 131072 |
| Table 1(c), patch layer alone | `prepare_inputs.py patch-fetch --out $D/patch/raw`; `patch-pairs --source $D/patch --out $D/patch/prepared` (with `3DMatch.pkl` from GeoTransformer in `$D/patch`); `bash benchmarks/env/setup_geotransformer.sh python OPP/geotransformer $D/patch`; `patch-capture --geo-repo OPP/geotransformer --dataset-root $D/patch/prepared --weights geotransformer-3dmatch.pth.tar --out $D/patch/capture`; `bench_training_layers.py patch --problems $D/patch/capture --geo-repo OPP/geotransformer --arm-env ENV` |
| Table 1(c), in the model | `bench_training_step.py patch --geo-repo OPP/geotransformer --dataset-root $D/patch/prepared --weights geotransformer-3dmatch.pth.tar` (with `$D/patch/shim` and `$D/patch/pydeps` on `PYTHONPATH`) |
| Table 2 | `prepare_inputs.py dd --out $D`; `prepare_inputs.py mot17 --out $D`; `bench_inference.py table2 --data $D --out $O/table2` |
| Table 2, GeomLoss step counts; OTT-JAX `n_iters` | `inference_checks.py geomloss-steps --data $D`; `inference_checks.py ott-niters --data $D` |
| Table 3, execution paths | `bench_inference.py paths --data $D --out $O/paths`; `analyze.py $O/paths/results.csv --reference resident-release indexed-release` |
| Whole training steps, mHC GPT | `bench_training_step.py mhc --mode eager --data $D/mhc_data --opponents OPP --arm-env ENV --blocks 15`; `--mode graph --blocks 5`; `analyze.py ... --reference pytorch` |
| Whole training steps, DM-Count; appendix DM-Count | `prepare_inputs.py dmcount --dmcount OPP/DM-Count --out $D/dmcount/crops.npz`; `bench_training_step.py dmcount --dmcount OPP/DM-Count --crops $D/dmcount/crops.npz --arm-env ENV`; `bench_training_step.py dmcount-iterations --dmcount OPP/DM-Count --crops $D/dmcount/crops.npz` |
| Appendix, 2,500 training steps | `train_mhc_gpt.py --arm A --seed S --data $D/mhc_data --opponents OPP --output $O/long/A_sS.json` for A = pytorch, drain, tilelang and S = 0, 1, 2 (`PYTHONPATH` as in ENV) |
| Appendix, first call | `bench_inference.py first-call --data $D --out $O/first_call` (block 0 starts from empty compile caches, blocks 1 to 5 keep them) |
| Appendix, launches (Nsight Systems) | `nsys profile --capture-range=nvtx --nvtx-capture=profiled_solve -o T python benchmarks/inference_checks.py profile --method M --data $D` for M = drain, ott, pot; `nsys export --type sqlite T.nsys-rep`; `analyze.py nsys T.sqlite` |
| Appendix, single large problems | `bench_inference.py large --out $O/large` |
| Appendix, regular grids | `bash benchmarks/env/install_logsinkhorn_gpu.sh python build`; `bench_inference.py grids --data $D --out $O/grids`; `analyze.py $O/grids/results.csv --reference logsinkhorn` |
| Appendix, iteration budget | `bench_inference.py cap --data $D --out $O/cap`; `analyze.py $O/cap/results.csv --ignore-gate` |
| Appendix, tolerance table | `bench_inference.py tolerance --data $D --out $O/tolerance`; `bench_inference.py check-every --data $D --out $O/check_every` |
| Appendix, depth heterogeneity | `prepare_inputs.py regroup --out $D --workload W --group-size 32` for W = dd-t4, mot-b16, mot-b32, and `--workload mot-b16 --group-size 1024`; `bench_inference.py regroup --data $D --out $O/regroup`, and `--workloads mot-b16 --group-size 1024`; `analyze.py ... --reference resident-release --sum-groups` |
| Point-cloud sweep | `bench_inference.py point-clouds --out $O/point_clouds` |
| Appendix, FP64 audit | `bench_inference.py audit --data $D --with-grids --out $O/audit` |
| Section 3.3 and appendix, memory | `bench_training_layers.py memory --arms drain,pytorch --geo-repo OPP/geotransformer --pairs $D/patch/capture/pair0000.npz $D/patch/capture/pair0506.npz $D/patch/capture/pair0870.npz $D/patch/capture/pair1546.npz`; `bench_training_layers.py memory --arms pytorch_compiled` in a process without the Triton 3.7.1 path |
| Section 4, resident capacity | `inference_checks.py occupancy` |
| Appendix, captured inputs | `prepare_inputs.py mhc-select` (writes `mhc_stats.csv`); `prepare_inputs.py ota-shapes`; `prepare_inputs.py patch-capture` (prints the registration errors) |
| H100 and L40S runs | On each GPU: `bench_training_layers.py mhc --n 4 --batch B --sigma S --arms drain,drain_unchecked,drain_graph,pytorch,pytorch_compiled,pytorch_graphs,triton_sinkhorn,triton_sinkhorn_graph,tilelang,tilelang_graph` for B = 16384, 131072, 1048576 and S = 1, 10; the OTA layer and step-share commands of Table 1(a); the patch commands of Table 1(c); `bench_training_step.py dmcount` |
| Appendix, replay of flow-matching OT batches | Not part of this package; available from the authors on request. |

## Inputs

| Workload | Source |
|---|---|
| dd-t4, dd-t8, dd-t16 | DomainDecomposition example histograms, github.com/OTGroupGoe/DomainDecomposition `13f02ea9` |
| mot-b16, mot-b32, mot-b64, mot-win | MOT17 public detections, motchallenge.net/data/MOT17Labels.zip |
| OTA | COCO val2017 from the detection-datasets/coco parquet shards (revision `cf0b2233`) or the official images and `instances_val2017.json`; torchvision `fcos_resnet50_fpn_coco-99b0c9b7.pth` |
| mHC | FineWeb-Edu `sample-10BT`, revision `87f09149` (ODC-By 1.0); GPT-2 tokenizer |
| GeoTransformer | 3DMatch test split from PREDATOR's `3dmatch.zip`; GeoTransformer `data/3DMatch/metadata`; its weights release 1.0.0 |
| DM-Count | the 20 annotated preview images of huggingface.co/datasets/UniDataPro/crowd-counting (CC BY-NC-ND 4.0, not redistributed) |

## Environment

`env/benchmark.def` builds the environment of the paper runs: PyTorch 2.5.1 (CUDA 12.4), Triton 3.7.1 in its own
folder, OTT-JAX 0.6.0 with JAX 0.10.0, POT 0.9.6.post1, GeomLoss 0.3.1 with PyKeOps 2.3, FlashSinkhorn.
`env/training_layers.def` adds the mHC opponents (TileLang 0.1.14 in an overlay used only by the TileLang
methods). The OTA inputs also need `pyarrow` and `torchvision`. `env/install_logsinkhorn_gpu.sh` builds
LogSinkhornGPU for the grids mode.

Compared code, at the revisions used, each run as released:

| Method | Source |
|---|---|
| OTT-JAX | `ott-jax==0.6.0` |
| POT | `POT==0.9.6.post1` |
| GeomLoss | `geomloss==0.3.1` |
| FlashSinkhorn | github.com/ot-triton-lab/flash-sinkhorn `cdd5b68b` |
| LogSinkhornGPU, DomainDecomposition | github.com/OTGroupGoe/LogSinkhornGPU `58ac43cc`, github.com/OTGroupGoe/DomainDecomposition `13f02ea9` |
| OTA (official assignment) | github.com/Megvii-BaseDetection/OTA `2c85b4d`, cvpods `2deea5d`; copied in `third_party/ota_official.py` |
| GeoTransformer | github.com/qinzheng93/GeoTransformer `e7a135a`, 3DMatch weights release 1.0.0 |
| DM-Count | github.com/cvlab-stonybrook/DM-Count `cc5f2132`, with its QNRF weights |
| mHC-proj and TileLang-mHC | github.com/yixuan/mHC-proj `b85c9ab` (TileLang-mHC is its `benchmark/mhc/tilelang/tileexamples`) |
| triton-sinkhorn | github.com/LottoLottoLotto/triton-sinkhorn `c5bd2f6` |
