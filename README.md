# DrainSinkhorn

Solver source and benchmark for the paper "DrainSinkhorn: Instance-Resident Batched
Entropic Optimal Transport on GPUs" ([arXiv:2607.24741](https://arxiv.org/abs/2607.24741)). The solver is the final commit used for the paper's
training-layer tables. All kernels are written in Triton. The paper is under review at ICLR 2027.

## Install

Requires an NVIDIA GPU with CUDA, PyTorch >= 2.5, and Triton >= 3.1 (the paper uses
Triton 3.7.1 on an A100). The optional `FlashSinkhornPackedBackend` also needs
`flash-sinkhorn==0.3.3.post1`.

```bash
pip install dist/drain_sinkhorn-0.1.0-py3-none-any.whl   # prebuilt wheel
# or, from source:
pip install -e .
```

## Where the paper's paths live

| Paper section | File |
|---|---|
| 3.1 Resident solves with release | `src/drainsinkhorn/_resident_triton.py` |
| 3.1 Low-dimensional resident path and tiling search | `src/drainsinkhorn/_geometry_triton.py`, `_geometry_execution.py` |
| 3.2 Separable grids | `src/drainsinkhorn/_separable_triton.py` |
| 3.3 Packed fixed-iteration forward and backward | `src/drainsinkhorn/_resident_triton.py` |
| 3.4 Short-by-long instances | `src/drainsinkhorn/_wide_triton.py` |
| 3.5 Indexed active execution and screen | `src/drainsinkhorn/_geometry_triton.py` (geometry), `batch.py` with `_dense_triton.py` (dense costs) |
| Input checks | `src/drainsinkhorn/_validation_triton.py` |
| Public entry points | `src/drainsinkhorn/api.py` (`solve`, `DrainSinkhorn`), `batch.py` (`solve_batch`) |

## Tests

`python -m pytest -m cuda tests` on a CUDA host.

## Benchmark

`benchmarks/` holds one script per use case (inference, training layers, whole training steps,
mHC GPT training, input preparation, analysis) for every table of the paper. Start at
`benchmarks/README.md`.

## Citation

```bibtex
@article{wen2026drainsinkhorn,
  title   = {DrainSinkhorn: Instance-Resident Batched Entropic Optimal Transport on GPUs},
  author  = {Wen, Xinyang},
  journal = {arXiv preprint arXiv:2607.24741},
  year    = {2026}
}
```
