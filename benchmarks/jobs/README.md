# Paper runs that are not driven by a manifest

Each script lists the runs behind one place in the paper, with the arguments those runs used. Run a script
from the release root (the folder that holds `src/` and `benchmarks/`), for example
`OPPONENTS=/path/to/opponents bash benchmarks/jobs/table1a_ota.sh`. The inference tables driven by a manifest
(`benchmarks/manifests/`, `python -m benchmarks.bench_solve`) are not repeated here.

| script | paper place | GPU time of the paper runs (sum of job wall times) |
|---|---|---|
| `table1a_ota.sh` | Table 1(a), OTA label assignment: inputs, layer alone (2 and 16 images per call), padded OTT-JAX arm (Section 5.2, appendix on padded shapes), share of the training step (last column) | A100: 80 min |
| `table1b_mhc.sh` | Table 1(b), mHC: captured inputs (data, training run with capture, selection) and cells; synthetic cells n = 4 and n = 8 (also the appendix sigma = 1 and sigma = 10 tables) | A100: 57 min for the cells; the capture training run is not in the job records |
| `table1c_patch.sh` | Table 1(c), GeoTransformer patch matching: 3DMatch pairs, capture, layer alone, inference and training steps in the model | A100: 9 min (capture and timing; input download not counted) |
| `whole_steps.sh` | Table "Whole training steps": mHC GPT step run eagerly, DM-Count step; appendix DM-Count (iterations of the official solver) | A100: 13 min |
| `memory.sh` | Section 3.3 and appendix memory: peak memory of the mHC and patch layers | A100: under 1 min |
| `large_coupling.sh` | Appendix additional inference results, large couplings (n = 1024, 4096, 16384; d = 3, 64, 3072) | A100: 26 min |
| `checks.sh` | Table 2 checks: OTT-JAX tolerance mode with and without returning n_iters; smallest passing GeomLoss step count per workload | A100: 47 min |
| `rebuttal_gpus.sh` | Rebuttal runs: mHC cells on each GPU; on the A100 the mHC GPT step eagerly (15 blocks) and as one CUDA graph (5 blocks) and the 2,500-step training (3 methods x 3 seeds); training layers OTA, patch matching, DM-Count on each GPU | A100-SXM4-80GB: 215 min, H100 80GB HBM3: 81 min, L40S: 75 min |

Order: `table1a_ota.sh`, `table1b_mhc.sh`, `table1c_patch.sh` and `whole_steps.sh` write the inputs that
`memory.sh` (patch capture) and `rebuttal_gpus.sh` (OTA and patch captures, mHC tokens, DM-Count crops) read.
`checks.sh` reads the Table 2 inputs prepared for the manifest runs.

## Variables

Each script sets the ones it uses, with the default shown.

| variable | default | meaning |
|---|---|---|
| `SOLVER` | `.` | DrainSinkhorn source root (the release root, with `src/` and `benchmarks/`) |
| `SOLVER_REF` | `git rev-parse HEAD` of `SOLVER` | source revision written into the results |
| `OPPONENTS` | `opponents` | the opponents' code. Subfolders used: `triton-sinkhorn`, `mhc-proj`, `tilelang-overlay` (TileLang installed with `pip --target`), `geotransformer` (GeoTransformer checkout; `table1c_patch.sh` builds its extension and puts the 3DMatch weights in `weights/`), `DM-Count` (checkout with `pretrained_models/model_qnrf.pth`) |
| `ENVS` | `envs` | package folders put on `PYTHONPATH` per method: `triton-3.7.1` (Triton 3.7.1 installed with `pip --target`, first on the path for DrainSinkhorn and the Triton opponents), `ota-pydeps` (pyarrow 25.0.1, installed by `table1a_ota.sh`) |
| `DATA` | `data` | prepared inputs: `ota/`, `mhc_data/`, `mhc_data_2groups/`, `mhc_captures/`, `mhc_inputs/`, `patch/`, `dmcount/`, and the Table 2 inputs |
| `OUT` | `results` | results, one folder per script |
| `CUDNN` | `nvidia/cudnn/lib` of the Python environment | cuDNN preloaded (`LD_PRELOAD`) for the runs that load OTT-JAX next to PyTorch, and for DM-Count, as in the paper runs |
| `MANIFESTS` | `benchmarks/manifests/table2` | Table 2 manifests (`checks.sh`) |
| `GPU` | `a100` | GPU model of the run, used in the output folder (`rebuttal_gpus.sh`; the A100-only groups run when it is `a100`) |
