"""Write the four captured mHC inputs of Table 1(b) from the step-2,500 capture.

Each file holds ``logits`` [T, 4, 4] (the Sinkhorn input) and ``upstream`` [T, 4, 4] (grad_h_res, the gradient
reaching the Sinkhorn output), the arrays benchmarks/mhc/layer.py reads with --logits:
  mhc_step2500_layer05_hard.npz    sublayer 5, logit std 4.2
  mhc_step2500_layer09_medium.npz  sublayer 9, logit std 1.6
  mhc_step2500_layer14_easy.npz    sublayer 14, logit std 0.3
  mhc_step2500_all16.npz           all 16 sublayers in order, one call
Usage: python -m benchmarks.mhc.select_inputs --captures CAPTURE_DIR --out OUT_DIR [--step 2500]
"""

import argparse
import json
from pathlib import Path

import numpy as np

SINGLE = {"hard": 5, "medium": 9, "easy": 14}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--captures", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--step", type=int, default=2500)
    parser.add_argument("--layers", type=int, default=16)
    args = parser.parse_args()
    captures, out = Path(args.captures), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def load(layer):
        data = np.load(captures / f"step{args.step:05d}_layer{layer:02d}.npz")
        return data["logits"].astype(np.float32), data["grad_h_res"].astype(np.float32)

    files = []
    selections = [(f"mhc_step{args.step}_layer{layer:02d}_{name}.npz", [layer]) for name, layer in SINGLE.items()]
    selections.append((f"mhc_step{args.step}_all{args.layers}.npz", list(range(args.layers))))
    for name, layers in selections:
        parts = [load(layer) for layer in layers]
        logits = np.concatenate([p[0] for p in parts])
        upstream = np.concatenate([p[1] for p in parts])
        np.savez(out / name, logits=logits, upstream=upstream)
        files.append({"file": name, "shape": list(logits.shape),
                      "sources": [f"step{args.step:05d}_layer{layer:02d}.npz" for layer in layers]})
    (out / "inputs_manifest.json").write_text(json.dumps({"files": files}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
