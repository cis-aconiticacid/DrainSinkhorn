"""Peak GPU memory of one forward+backward of the fixed-iteration layers (diagnostic for Section 3.3).

The packed path keeps K(N+M) potentials per instance for the backward instead of K plans of NM entries.
This measures the peak allocated memory above the inputs for one forward and one backward:
  mHC   n=4, 20 iterations, synthetic logits ~ N(0,1) (memory depends only on the shape), arms of
        benchmarks/mhc/layer.py: drain, pytorch (reference loop under autograd), pytorch_compiled;
  patch GeoTransformer, 100 iterations, captured 3DMatch pairs: the official module and DrainSinkhorn
        behind the same interface (benchmarks/patch/drain_ot.py).
Usage: python -m benchmarks.bench_memory --solver SOLVER --output out.json
       [--mhc-arms drain,pytorch] [--geo-repo GEO --pairs capture/pair0000.npz ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace


def _peak(fn, torch):
    """Peak allocated bytes above the current allocation during fn(); fn runs forward and backward."""
    fn()  # warm-up: compilation and caches
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def mhc_rows(args, torch):
    from benchmarks.mhc import layer as mhc
    rows = []
    for batch in (4096, 65536, 1048576):
        gen = torch.Generator(device="cuda").manual_seed(0)
        logits = torch.randn(batch, 4, 4, device="cuda", generator=gen)
        upstream = torch.randn(batch, 4, 4, device="cuda", generator=gen)
        for arm in args.mhc_arms.split(","):
            run = mhc._build(arm, SimpleNamespace(n=4, solver=args.solver, opponents=None), torch)
            try:
                peak = _peak(lambda: run(logits, upstream), torch)
                rows.append({"layer": "mhc", "batch": batch, "iterations": 20, "arm": arm, "peak_bytes": peak})
            except torch.OutOfMemoryError as exc:
                rows.append({"layer": "mhc", "batch": batch, "iterations": 20, "arm": arm, "error": str(exc)[:200]})
                torch.cuda.empty_cache()
            print(rows[-1], flush=True)
    return rows


def patch_rows(args, torch):
    import numpy as np
    sys.path[:0] = [str(Path(args.solver) / "src"), str(Path(__file__).resolve().parent / "patch"),
                    args.geo_repo]
    import drainsinkhorn
    from drain_ot import DrainLogOptimalTransport
    from geotransformer.modules.sinkhorn.learnable_sinkhorn import LearnableLogOptimalTransport
    rows = []
    for path in args.pairs:
        z = np.load(path)
        scores = torch.from_numpy(z["scores"]).cuda()
        rm, cm = torch.from_numpy(z["row_masks"]).cuda(), torch.from_numpy(z["col_masks"]).cuda()
        official = LearnableLogOptimalTransport(100).cuda()
        with torch.no_grad():
            official.alpha.fill_(float(z["alpha"]))
        modules = {"geo_official": official,
                   "drain": DrainLogOptimalTransport(drainsinkhorn, 100, alpha=official.alpha)}
        up = torch.randn(scores.shape[0], scores.shape[1] + 1, scores.shape[2] + 1, device="cuda")
        for arm, module in modules.items():
            def fb():
                s = scores.clone().requires_grad_()
                out = module(s, rm, cm)
                torch.autograd.grad((out.exp() * (out > -1e11) * up).sum(), s)
            rows.append({"layer": "patch", "pair": Path(path).stem, "batch": int(scores.shape[0]), "iterations": 100,
                         "arm": arm, "peak_bytes": _peak(fb, torch)})
            print(rows[-1], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solver", required=True)
    parser.add_argument("--geo-repo")
    parser.add_argument("--pairs", nargs="*", default=[])
    parser.add_argument("--mhc-arms", default="drain,pytorch,pytorch_compiled",
                        help="run pytorch_compiled in a process without the Triton override, as the mHC cells do")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = mhc_rows(args, torch)
    if args.pairs:
        rows += patch_rows(args, torch)
    json.dump({"schema": "fixed_iteration_memory_v1", "rows": rows, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0), "solver": args.solver, "command": sys.argv},
              open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()
