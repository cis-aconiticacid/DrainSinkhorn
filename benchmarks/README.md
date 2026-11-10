# Benchmarks

Everything needed to rerun the tables and figures of the paper: the measurement scripts, the wrappers of the
compared solvers, the scripts that prepare or capture the inputs, the manifests of the inference runs, and the
command lists of the other runs. Run every command from the repository root (the directory that holds
`src/` and `benchmarks/`), so that `benchmarks` is importable.

## Layout

| Path | Contents |
|---|---|
| `bench_solve.py` | Inference workloads from a manifest (Table 2, the release ablation and execution-path runs, the structured DD comparison, the FP64 audit, the cap and regrouping sweeps, the point-cloud sweep, first calls). |
| `bench_layer.py` | A fixed-iteration training layer alone: `mhc`, `ota`, `patch` (Table 1). |
| `bench_step.py` | Whole training steps with the OT inside the model: `mhc`, `ota`, `patch`, `dmcount`. |
| `train.py` | The mHC GPT trained with one Sinkhorn implementation; optional capture of the Sinkhorn inputs. |
| `bench_memory.py` | Peak memory of one forward and backward of the fixed-iteration layers. |
| `bench_large_coupling.py` | One large coupling (FlashSinkhorn, OTT-JAX, POT, DrainSinkhorn). |
| `analyze_solve.py` | Paired ratios with bootstrap intervals over the outer blocks of a `bench_solve` run. |
| `analyze.py` | One CSV of per-block paired ratios from layer, step and `bench_solve` results. |
| `core/` | Request and result types, the one-arm process runner, memory sampling. |
| `backends/` | Solver wrappers used by `bench_solve`: DrainSinkhorn (with its execution variants), OTT-JAX, POT, GeomLoss, LogSinkhornGPU, FlashSinkhorn. |
| `workloads/` | Inference workloads: domain-decomposition tiles, MOT17 association buckets, MOT17 windows, prepared and synthetic point clouds, and the common consumer that checks every returned solution. |
| `mhc/`, `ota/`, `patch/`, `dmcount/` | One directory per training workload: model or official code, input capture, and the layer and step drivers. Each has a README. |
| `data/` | Input preparation for the inference workloads and the scripts that design the cap and regrouping sweeps. |
| `diagnostics/` | Checks cited in the paper: OTT-JAX `n_iters` cost, GeomLoss step counts, the Nsight profile, resident capacity. |
| `export/` | Raw results to the CSV files the tables and figures are drawn from. |
| `manifests/` | One manifest per workload and paper place (see `manifests/README.md`). |
| `jobs/` | The command lists of the runs that are not manifest driven (see `jobs/README.md`). |
| `env/` | Container recipes, the LogSinkhornGPU build, and the cuDNN preload that OTT-JAX needs. |

## Environment

`env/benchmark.def` builds the inference environment: PyTorch 2.5.1 (CUDA 12.4), Triton 3.7.1 in its own
directory, OTT-JAX 0.6.0 with JAX 0.10.0, POT 0.9.6.post1, GeomLoss 0.3.1 with PyKeOps 2.3, FlashSinkhorn, Ray.
`env/training_layers.def` adds the mHC opponents (TileLang 0.1.14 in an overlay used only by the TileLang arms).
`env/install_logsinkhorn_gpu.sh` builds LogSinkhornGPU for the structured DD comparison. Before a manifest with
OTT-JAX arms, `source benchmarks/env/configure_cudnn_env.sh MANIFEST`.

Compared code, at the revisions used:

| Method | Source |
|---|---|
| OTT-JAX | `ott-jax==0.6.0` |
| POT | `POT==0.9.6.post1` |
| GeomLoss | `geomloss==0.3.1` |
| FlashSinkhorn | github.com/ot-triton-lab/flash-sinkhorn `cdd5b68b` |
| LogSinkhornGPU, DomainDecomposition | github.com/OTGroupGoe/LogSinkhornGPU `58ac43cc`, github.com/OTGroupGoe/DomainDecomposition `13f02ea9` |
| OTA (official assignment) | github.com/Megvii-BaseDetection/OTA `2c85b4d`, cvpods `2deea5d`; the assignment code is copied in `ota/ota_official.py` |
| GeoTransformer | github.com/qinzheng93/GeoTransformer `e7a135a`, 3DMatch weights release 1.0.0 |
| DM-Count | github.com/cvlab-stonybrook/DM-Count `cc5f2132`, with its QNRF weights |
| mHC-proj and TileLang-mHC | github.com/yixuan/mHC-proj `b85c9ab` (TileLang-mHC is its `benchmark/mhc/tilelang/tileexamples`) |
| triton-sinkhorn | github.com/LottoLottoLotto/triton-sinkhorn `c5bd2f6` |

The layer and step drivers find mHC-proj and triton-sinkhorn under `--opponents` (`mhc-proj/`, `triton-sinkhorn/`);
the GeoTransformer and DM-Count repositories are passed with `--geo-repo` / `--repo` and `--dmcount`. Every
opponent runs as released.

## Inputs

| Workload | Command |
|---|---|
| Domain decomposition tiles | `python -m benchmarks.data.domain_decomposition --cache-dir data/cache/domain_decomposition --output-dir data/domain_decomposition --image-size 64 --tile-sizes 4 8 16` |
| MOT17 | `python -m benchmarks.data.mot17 --cache-dir data/cache/mot17 --output-dir data/mot17` |
| mHC | `mhc/README.md` (FineWeb-Edu tokens, the capture run, the four inputs of Table 1(b)) |
| OTA | `ota/README.md` (COCO val2017, FCOS weights, the official cost) |
| GeoTransformer | `patch/README.md` (3DMatch test pairs, capture) |
| DM-Count | `python -m benchmarks.dmcount.step prepare ...` (20 annotated images, 80 crops) |

## Protocol

- Every method runs in its own process. Outer blocks rotate the order of the methods on one GPU; each block
  warms up until nothing compiles, then times its calls. Ratios are paired within an outer block and reported
  as the median and range over blocks (`bench_solve` runs: bootstrap intervals from `analyze_solve`).
- A timed inference call runs from the inputs on the device to the output checked by the workload's common
  consumer, including each method's own preparation.
- Accuracy gates. Tolerance runs: every returned solution passes the same consumer, two-sided marginal L1 at
  most 2e-3 per instance, and an untimed FP64 audit (`execution_mode: audit_only`). Fixed-iteration runs: every
  method must return the same K-step map, forward within 1e-4 of the FP64 map (maximum absolute error) and
  input gradient within 1e-3 (relative L2). A method that fails a gate is marked, not counted as a loss.
- First calls are timed in fresh processes (`record_first_call`), once with empty compile caches and once with
  the on-disk caches kept.

## Paper place to command

- Inference results: `manifests/README.md` gives the manifest of each table and figure;
  `python -m benchmarks.bench_solve --manifest M --output-root OUT --data-root data --solver-root .`, then
  `python -m benchmarks.analyze_solve OUT --reference drainsinkhorn_after --json-out OUT/analysis.json`
  (`--reference resident_active` or `geometry_active` for the execution-path ratios).
- Training layers, whole steps, the 2,500-step training, memory, the single large coupling and the
  diagnostics: `jobs/README.md`.
- From raw results to the CSV files of the tables and figures: `analyze.py` for layer and step runs;
  `export/export_main.py` (Table 2), `export/export_structured.py`, `export/export_fp64_audit.py`,
  `export/summarize_design.py` (cap sweep and regrouping), `export/summarize_tolq.py` (tolerance table),
  `export/export_nsys.py`, `export/export_large_coupling.py`, `export/export_panels.py` (Fig. 1(c), 3, 4(b)).
