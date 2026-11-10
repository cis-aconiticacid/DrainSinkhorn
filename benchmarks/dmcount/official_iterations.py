"""Diagnostic: iterations the official DM-Count solver actually runs on the captured batches.

bregman_pytorch.sinkhorn_knopp stops when the squared L2 error of the density marginal, checked every 10
iterations, is at most 1e-9, and breaks (reverting one step) on NaN or inf. For every image with points this
records the number of error checks, the last error, and whether the numerical-error branch fired.
Usage: python -m benchmarks.dmcount.official_iterations --dmcount D --crops C --output O
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dmcount", required=True)
    parser.add_argument("--crops", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    import torch
    from benchmarks.dmcount import step as dmcount
    model, ot, batches = dmcount._load(SimpleNamespace(dmcount=args.dmcount, crops=args.crops, batch_size=10,
                                                       iterations=100, reg=10.0), torch)
    from losses.bregman_pytorch import sinkhorn
    rows = []
    with torch.no_grad():
        for images, pts, _ in batches:
            _, normed = model(images)
            for k, p in enumerate(pts):
                if len(p) == 0:
                    continue
                x, y = p[:, 0:1], p[:, 1:2]
                xd = -2 * x @ ot.cood + x * x + ot.cood * ot.cood
                yd = -2 * y @ ot.cood + y * y + ot.cood * ot.cood
                dis = (yd.unsqueeze(2) + xd.unsqueeze(1)).view(len(p), -1)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    _, log = sinkhorn(torch.ones(len(p), device="cuda") / len(p), normed[k, 0].view(-1), dis, ot.reg,
                                      maxIter=100, log=True)
                rows.append({"points": len(p), "checks": len(log["err"]), "last_error": log["err"][-1] if log["err"] else None,
                             "numerical_error_break": "numerical errors" in out.getvalue(), "stdout": out.getvalue()[:200]})
    summary = {"images": len(rows), "stopped_before_100": sum(r["checks"] < 10 for r in rows),
               "numerical_error_breaks": sum(r["numerical_error_break"] for r in rows)}
    print(summary)
    Path(args.output).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
