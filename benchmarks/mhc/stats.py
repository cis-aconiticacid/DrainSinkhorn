"""Per-checkpoint, per-layer statistics of captured mHC Sinkhorn inputs.

Residual after t iterations (t=0 is exp(logits) itself), with M_t = T_r(T_c(M_{t-1})):
    r_t = sum_i |rowsum_i(M_t) - 1| + sum_j |colsum_j(M_t) - 1|      (two-sided marginal L1)
iters_to_tol = smallest t with r_t <= tol (tol 1e-4, cap 500; problems never reaching tol are
counted as 500 and reported separately). Computed in float64 from the saved float32 logits,
so it measures the algorithm's convergence rather than float32 rounding.

Writes STATS.csv and STATS.md into the capture directory.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


def convergence(logits, tol, cap, at):
    m = torch.exp(logits)
    n_prob = m.shape[0]
    iters = torch.full((n_prob,), cap, dtype=torch.int64, device=m.device)
    done = torch.zeros(n_prob, dtype=torch.bool, device=m.device)
    res_at = None
    for t in range(cap + 1):
        r = (m.sum(-1) - 1).abs().sum(-1) + (m.sum(-2) - 1).abs().sum(-1)
        new = (r <= tol) & ~done
        iters[new] = t
        done |= new
        if t == at:
            res_at = r.clone()
        if t >= at and bool(done.all()):
            break
        m = m / m.sum(-2, keepdim=True)
        m = m / m.sum(-1, keepdim=True)
    return iters, done, res_at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--cap", type=int, default=500)
    ap.add_argument("--at", type=int, default=20)
    args = ap.parse_args()
    cap_dir, out = Path(args.captures), Path(args.out)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    rows = []
    for js in sorted(cap_dir.glob("step*_layer*.json")):
        man = json.loads(js.read_text())
        d = np.load(cap_dir / man["file"])
        L = d["logits"].astype(np.float64)
        rng = np.ptp(L.reshape(len(L), -1), axis=1)
        iters, done, r20 = convergence(torch.from_numpy(L).to(dev), args.tol, args.cap, args.at)
        it, r20 = iters.cpu().numpy(), r20.cpu().numpy()
        rows.append({
            "step": man["step"], "layer": man["layer_index"], "name": man["layer_name"], "tokens": len(L),
            "logit_mean": L.mean(), "logit_std": L.std(), "logit_min": L.min(), "logit_max": L.max(),
            "per_matrix_range_mean": rng.mean(), "per_matrix_range_max": rng.max(),
            "alpha_res": man["alpha_res"],
            "iters_mean": it.mean(), "iters_median": float(np.median(it)), "iters_p99": float(np.percentile(it, 99)),
            "iters_max": int(it.max()), "n_not_converged_by_cap": int((~done.cpu().numpy()).sum()),
            "frac_not_converged_at_20": float((r20 > args.tol).mean()),
            "res20_mean": r20.mean(), "res20_median": float(np.median(r20)),
            "res20_p99": float(np.percentile(r20, 99)), "res20_max": r20.max(),
            "grad_h_res_absmean": float(np.abs(d["grad_h_res"]).mean()),
            "capture_loss": man["capture_loss"],
        })

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "STATS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    g = lambda v: f"{v:.3g}"
    md = [f"# mHC Sinkhorn input statistics\n",
          f"Source: `{cap_dir}` (one fixed held-out micro-batch, {rows[0]['tokens']} tokens, per step and mHC sublayer).",
          f"Residual r_t = sum|rowsum-1| + sum|colsum-1| after t iterations (column then row normalization, "
          f"t=0 is exp(logits)); tol {args.tol:g}, cap {args.cap}; float64 recomputation from the saved float32 logits.\n",
          "## Per checkpoint (all 16 sublayers pooled)\n",
          "| step | capture loss | logit std (min..max over layers) | max abs logit | iters to tol, mean / max | frac not conv. @20 | r_20 max |",
          "|---|---|---|---|---|---|---|"]
    for s in sorted({r["step"] for r in rows}):
        rs = [r for r in rows if r["step"] == s]
        md.append(f"| {s} | {rs[0]['capture_loss']:.3f} | {g(min(r['logit_std'] for r in rs))}..{g(max(r['logit_std'] for r in rs))} "
                  f"| {g(max(max(abs(r['logit_min']), abs(r['logit_max'])) for r in rs))} "
                  f"| {g(np.mean([r['iters_mean'] for r in rs]))} / {max(r['iters_max'] for r in rs)} "
                  f"| {g(np.mean([r['frac_not_converged_at_20'] for r in rs]))} | {g(max(r['res20_max'] for r in rs))} |")
    md += ["\n## Per checkpoint and layer\n",
           "| step | layer | name | alpha_res | logit mean | std | min | max | matrix range mean | iters mean | median | p99 | max | not conv. @cap | frac not conv. @20 | r_20 mean | r_20 p99 | r_20 max |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| " + " | ".join([str(r["step"]), str(r["layer"]), r["name"], g(r["alpha_res"]), g(r["logit_mean"]),
                                     g(r["logit_std"]), g(r["logit_min"]), g(r["logit_max"]), g(r["per_matrix_range_mean"]),
                                     g(r["iters_mean"]), g(r["iters_median"]), g(r["iters_p99"]), str(r["iters_max"]),
                                     str(r["n_not_converged_by_cap"]), g(r["frac_not_converged_at_20"]),
                                     g(r["res20_mean"]), g(r["res20_p99"]), g(r["res20_max"])]) + " |")
    (out / "STATS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:12 + len({r['step'] for r in rows})]))


if __name__ == "__main__":
    main()
