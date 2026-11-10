"""Train the mHC GPT with one Sinkhorn implementation; optionally capture the Sinkhorn inputs on the way.

Model: benchmarks/mhc/model.py (8 blocks, width 384, 34M parameters, 16 mHC sublayers, n = 4, 20 Sinkhorn
iterations). Data: train.bin / eval.bin of benchmarks/mhc/prepare_data.py (FineWeb-Edu, GPT-2 tokens).
Training: AdamW (0.9, 0.95), lr 1e-3, 100 warmup steps, cosine to 1e-4, weight decay 0.1 on matrices only,
gradient clipping 1.0, 4 accumulated micro-batches of 8 x 512 tokens per step, bf16 autocast for attention and
MLP, the residual streams and the mHC path in FP32. Batches are drawn from a generator seeded with --seed, which
also seeds the initialization, so runs with the same seed see the same batches whatever --arm is.

--arm selects the Sinkhorn implementation (benchmarks/mhc/step.py): ``pytorch`` is the model's own loop; every
other method replaces it and runs its row-first map on the transposed matrix, which is the same 20-step map,
except ``tilelang`` (TileLang-mHC), whose backward is an implicit gradient at its output.

Every --eval-every steps, at each capture step, and at the end, the held-out loss is the mean loss over the first --eval-batches
micro-batches of eval.bin. At each of --capture-steps, before that step's update, one fixed held-out
micro-batch (the first --capture-batch x 512 tokens of eval.bin) runs forward and backward with the current
weights (no update; its gradients are discarded) and, for each sublayer, writes to --capture-dir
``stepSSSSS_layerLL.npz`` with
  logits       [T, n, n]  Sinkhorn input logits
  h_res        [T, n, n]  Sinkhorn output of the installed method
  grad_h_res   [T, n, n]  upstream gradient dLoss/dH_res (loss = mean cross-entropy over the micro-batch)
  grad_logits  [T, n, n]  dLoss/dlogits through the installed method's backward
and a ``.json`` description next to it.

Usage:
  # the capture run of the paper (Table 1(b) inputs)
  python -m benchmarks.train --arm pytorch --seed 1337 --data DATA \
      --capture-steps 0,100,500,1250,2500 --capture-dir captures --eval-every 2500 --eval-batches 8 \
      --output train_pytorch_s1337.json
  python -m benchmarks.mhc.stats --captures captures --out captures
  python -m benchmarks.mhc.select_inputs --captures captures --out mhc_inputs
  # the 2,500-step comparison of the response (three seeds per method)
  python -m benchmarks.train --arm tilelang --seed 0 --data DATA --solver SOLVER --opponents OPPONENTS \
      --output train_tilelang_s0.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

from benchmarks.mhc import model as mhc_model
from benchmarks.mhc.step import ARMS, SAME_MAP, install


def batches(data, micro_batch, seq_len, generator, torch, np):
    while True:
        index = torch.randint(len(data) - seq_len - 1, (micro_batch,), generator=generator)
        x = torch.stack([torch.from_numpy(data[i:i + seq_len].astype(np.int64)) for i in index])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + seq_len].astype(np.int64)) for i in index])
        yield x.cuda(non_blocking=True), y.cuda(non_blocking=True)


def eval_loss(model, data, micro_batch, seq_len, n_batches, torch, np):
    model.eval()
    losses = []
    with torch.no_grad():
        for k in range(n_batches):
            start = k * micro_batch * seq_len
            x = torch.from_numpy(data[start:start + micro_batch * seq_len].astype(np.int64))
            y = torch.from_numpy(data[start + 1:start + 1 + micro_batch * seq_len].astype(np.int64))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses.append(model(x.view(micro_batch, seq_len).cuda(), y.view(micro_batch, seq_len).cuda()).item())
    model.train()
    return float(np.mean(losses))


def capture(model, x, y, step, out_dir, common, torch, np):
    """Forward and backward on the fixed batch; the gradients are discarded, so training is unaffected."""
    modules = model.mhc_modules()
    for module in modules:
        module.capture = {}
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(x, y)
    loss.backward()
    model.zero_grad(set_to_none=True)
    n = model.cfg.n_streams
    for index, module in enumerate(modules):
        record, module.capture = module.capture, None
        arrays = {k: record[k].reshape(-1, n, n).float().cpu().numpy()
                  for k in ("logits", "h_res", "grad_h_res", "grad_logits")}
        stem = f"step{step:05d}_layer{index:02d}"
        path = out_dir / f"{stem}.npz"
        np.savez_compressed(path, **arrays)
        description = dict(common, file=path.name, step=step, layer_index=index, layer_name=module.name,
                           tokens=int(arrays["logits"].shape[0]), capture_loss=float(loss.item()),
                           arrays={k: {"shape": list(a.shape), "dtype": str(a.dtype),
                                       "sha256": hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()}
                                   for k, a in arrays.items()},
                           alpha_res=float(module.alpha_res.item()),
                           b_res=module.bias[2 * n:].detach().view(n, n).tolist())
        (out_dir / f"{stem}.json").write_text(json.dumps(description, indent=2), encoding="utf-8")
    return float(loss.item())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", default="pytorch", choices=ARMS)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--data", required=True, help="directory with train.bin and eval.bin")
    parser.add_argument("--solver", default="", help="DrainSinkhorn source root (for --arm drain)")
    parser.add_argument("--solver-source-ref", default="")
    parser.add_argument("--opponents", default="", help="directory with the opponents' code")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=64)
    parser.add_argument("--capture-steps", default="", help="comma-separated steps, e.g. 0,100,500,1250,2500")
    parser.add_argument("--capture-batch", type=int, default=8, help="sequences in the fixed capture micro-batch")
    parser.add_argument("--capture-dir", help="where the captured inputs go (required with --capture-steps)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    capture_steps = sorted(int(s) for s in args.capture_steps.split(",") if s)
    if capture_steps and not args.capture_dir:
        parser.error("--capture-steps needs --capture-dir")

    import numpy as np
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    install(args.arm, args, torch, mhc_model)
    torch.manual_seed(args.seed)
    cfg = mhc_model.Config()
    T = cfg.seq_len
    data_dir = Path(args.data)
    train = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    held_out = np.memmap(data_dir / "eval.bin", dtype=np.uint16, mode="r")
    assert args.eval_batches * args.micro_batch * T + 1 <= len(held_out)
    model = mhc_model.GPT(cfg).cuda()
    decay = [p for _, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for _, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=True)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        r = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 * args.lr + 0.9 * args.lr * 0.5 * (1 + math.cos(math.pi * r))

    versions = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                "numpy": np.__version__, "python": platform.python_version(),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "pythonpath": os.environ.get("PYTHONPATH", "")}
    record = {"schema": "inloop_mhc_long_v1", "arm": args.arm, "same_map": args.arm in SAME_MAP, "seed": args.seed,
              "args": vars(args), "command": sys.argv, "versions": versions,
              "eval": [], "train": [], "step_seconds": [], "captures": []}

    if capture_steps:
        out_dir = Path(args.capture_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tokens = args.capture_batch * T
        cx = torch.from_numpy(held_out[:tokens].astype(np.int64)).view(args.capture_batch, T).cuda()
        cy = torch.from_numpy(held_out[1:tokens + 1].astype(np.int64)).view(args.capture_batch, T).cuda()
        manifest = data_dir / "data_manifest.json"
        common = {
            "arm": args.arm, "same_map": args.arm in SAME_MAP, "seed": args.seed,
            "model_config": cfg.to_dict(),
            "sinkhorn_order": "M0=exp(logits); per iteration column-normalize then row-normalize",
            "logits_layout": "[token, i, j], row-major mat() of the n^2 slice of x' phi; "
                             "token = batch*seq_len + position",
            "grad_definition": "gradients of the mean cross-entropy over the capture micro-batch",
            "capture_batch": {"source": "eval.bin", "sequences": args.capture_batch, "seq_len": T,
                              "token_offset": 0},
            "dataset": json.loads(manifest.read_text()) if manifest.is_file() else None,
            "training": {k: getattr(args, k) for k in ("steps", "warmup", "lr", "micro_batch", "grad_accum")},
            "versions": versions,
        }

    generator = torch.Generator().manual_seed(args.seed)
    stream = batches(train, args.micro_batch, T, generator, torch, np)
    start = time.time()
    for step in range(args.steps + 1):
        if step in capture_steps:
            loss = capture(model, cx, cy, step, out_dir, common, torch, np)
            record["captures"].append({"step": step, "capture_loss": loss, "elapsed_s": time.time() - start})
        if step % args.eval_every == 0 or step == args.steps or step in capture_steps:
            loss = eval_loss(model, held_out, args.micro_batch, T, args.eval_batches, torch, np)
            record["eval"].append({"step": step, "eval_loss": loss, "elapsed_s": time.time() - start})
            print(json.dumps(record["eval"][-1]), flush=True)
        if step == args.steps:
            break
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        total = 0.0
        for _ in range(args.grad_accum):
            x, y = next(stream)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, y) / args.grad_accum
            loss.backward()
            total += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        record["step_seconds"].append(time.perf_counter() - begin)
        if not math.isfinite(total):
            record["diverged_at_step"] = step
            break
        if step % 25 == 0:
            record["train"].append({"step": step, "train_loss": total, "grad_norm": float(norm), "lr": lr_at(step)})
    record["median_step_seconds_after_10"] = statistics.median(record["step_seconds"][10:] or record["step_seconds"])
    record["wall_seconds"] = time.time() - start
    record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    Path(args.output).write_text(json.dumps(record, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
