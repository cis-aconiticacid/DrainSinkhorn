# GeoTransformer patch matching on 3DMatch (Table 1(c))

GeoTransformer's fine-level matching solves, per scan pair, 256 patch problems of 64 x 64 scores plus a dustbin
row and column with its `LearnableLogOptimalTransport` (100 iterations, learned dustbin score alpha). These
scripts capture those problems from the released 3DMatch model and time the OT inside and outside the model.

| Step | Script | What it does |
|---|---|---|
| 1. Test split | `fetch_3dmatch_test.py` | Reads only the test fragments and poses (433 fragments, 381 MB) from PREDATOR's `3dmatch.zip` (https://share.phys.ethz.ch/~gseg/pairwise_reg/3dmatch.zip) with HTTP range requests. |
| 2. Pairs | `prepare_pairs.py` | Takes the first 4 pairs of each scene in GeoTransformer's `data/3DMatch/metadata/3DMatch.pkl` (32 pairs, 40 fragments; list in `pairs.json`) and voxel-downsamples them at 2.5 cm as PREDATOR does, into GeoTransformer's `.pth` layout. |
| 3. Environment | `setup_host.sh`, `open3d_shim.py` | Installs GeoTransformer's pure-Python dependencies into a separate directory and builds its CPU extension. open3d is replaced by a shim that only reads and writes the KPConv kernel-point cache; the kernel points are overwritten by the checkpoint. |
| 4. Capture | `capture_geotransformer.py` | Runs the official 3DMatch weights (release 1.0.0, `geotransformer-3dmatch.pth.tar`) and saves, per pair, the scores, the row and column masks and alpha (`pairNNNN.npz`, plus `capture.json` with valid sizes and registration errors). |
| 5. In the model | `e2e_geotransformer.py` (`python -m benchmarks.bench_step patch`) | The official test forward and a training step (forward, official `OverallLoss`, backward) with the official OT module and with DrainSinkhorn (`drain_ot.py`: each problem compacted to its valid rows and columns plus the dustbin, then put back in the official layout). OT forward and backward are timed with CUDA events; 3 outer blocks rotate the order. |
| 6. Alone | `layer.py` (`python -m benchmarks.bench_layer patch`) | The official module, DrainSinkhorn, POT and OTT-JAX on the captured problems, forward only, one call per scan pair, against the FP64 100-step map. |

One departure from the official test script: KPConv's neighbor limits are calibrated on the selected test
fragments (the official script uses the training split, which is not downloaded); the result is [36, 36, 37, 38].
