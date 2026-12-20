# DrainSinkhorn

A GPU solver for batches of small, independent entropic optimal transport problems, written in
Triton. Each problem of the batch is the unit of GPU execution: where a problem fits on chip, one
thread block solves it from start to finish and exits as soon as it converges, so the GPU starts the
next pending problem in its place. With a fixed iteration count, several problems share a thread
block, and the forward map and its exact gradient take one launch each.

The method is described in the ICLR 2027 paper *DrainSinkhorn: Instance-Resident Batched Entropic Optimal Transport on GPUs* ([arXiv:2607.24741](https://arxiv.org/abs/2607.24741)).

## Install

Requires an NVIDIA GPU with CUDA, PyTorch >= 2.5 and Triton >= 3.1.

```bash
pip install git+https://github.com/cis-aconiticacid/DrainSinkhorn.git
```

or, from a clone, `pip install -e .`.

## Usage

Solve a batch to a tolerance:

```python
import torch
import drainsinkhorn as ds

C = torch.rand(64, 32, 48, device="cuda")            # 64 problems, 32 x 48 costs
a = torch.full((64, 32), 1 / 32, device="cuda")
b = torch.full((64, 48), 1 / 48, device="cuda")

result = ds.solve(C, a, b, reg=0.05, tol=1e-4)
result.f, result.g                 # potentials, one row per problem
result.iterations_per_problem      # each problem stops at its own depth
P = result.materialize_plan()      # (64, 32, 48)
```

Use it as a layer with a fixed number of iterations and the exact gradient of that map:

```python
C = torch.rand(1024, 4, 4, device="cuda", requires_grad=True)
u = torch.full((1024, 4), 0.25, device="cuda")
P = ds.solve(C, u, u, reg=0.1, iterations=20, output="plan", grad="unroll").plan
P.sum().backward()
```

`solve` picks the execution path from the stopping rule and the problem shape. With
`validate=False`, fixed-iteration dense solves need no host synchronization and can be captured in a
CUDA graph. Squared-Euclidean point clouds can be passed as `SquaredEuclideanGeometry` instead of a
dense cost. See the docstring of `solve` for all options.

## Execution paths

| Inputs | Path | File |
|---|---|---|
| Tolerance, dense, up to 64 points per side | one thread block per problem, exits on convergence | `_resident_triton.py` |
| Tolerance, point clouds in d <= 4, up to 512 points per side | resident, distances recomputed on chip | `_geometry_triton.py`, `_geometry_execution.py` |
| Tolerance, regular grids with up to 16 points per axis | separable resident solve | `_separable_triton.py` |
| Fixed iterations, dense, up to 128 points per side | several problems per thread block, forward and backward in one launch each | `_resident_triton.py` |
| Fixed iterations, one side up to 128 and the other over 4096 | chunked along the long side | `_wide_triton.py` |
| Everything else | one launch per half-step over the problems that have not converged | `_geometry_triton.py`, `batch.py`, `_dense_triton.py` |

## Tests

```bash
python -m pytest -m cuda tests
```

on a CUDA host.

## Citation

```bibtex
@inproceedings{wen2027drainsinkhorn,
  title     = {DrainSinkhorn: Instance-Resident Batched Entropic Optimal Transport on GPUs},
  author    = {Wen, Xinyang},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2607.24741}
}
```

## License

[MITNC-1.0, modified](LICENSE) (MIT with an Anthropic exclusion; use through Claude is permitted). Code derived from FlashSinkhorn keeps its MIT notice; see `NOTICE`.
