"""mHC whole training step: one optimizer step of the mHC GPT with each Sinkhorn implementation.

The model is benchmarks/mhc/model.py (8 blocks, 16 mHC sublayers, n=4, 20 iterations), trained as in
benchmarks/train.py: micro-batches of 8 x 512 tokens, 4 accumulated per optimizer step, bf16 autocast for
attention and MLP, the mHC path in FP32, fused AdamW. Only model.sinkhorn_knopp is replaced. The official
function normalizes columns first; every other method runs its row-first map on the transposed matrix, which
is the same 20-step map. Each method runs in its own process (``arm``) from the same seed on the same token
batches, so the per-step losses are comparable across methods; ``cell`` rotates the method order over blocks.

--mode eager: every step runs as Python launches it. A step is timed from the first micro-batch to the end of
the optimizer step, after device synchronization; the first --warmup steps are not timed.
--mode graph: the first --warmup steps run eagerly on a side stream (compilation, autotuning and optimizer
state), then the whole optimizer step (4 micro-batches forward and backward, gradient clipping, capturable
fused AdamW) is captured once in a CUDA graph and replayed for every later step, as a static-shape training
loop would run. A replayed step is timed from copying its token batches into the graph's input buffers to
the end of the replay, after device synchronization.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ITERATIONS = 20
EPSILON = 0.1
ARMS = ("pytorch", "pytorch_compiled", "drain", "triton_sinkhorn", "tilelang")
# TileLang's backward is an implicit gradient at the returned matrix, not the gradient of the 20-step map.
SAME_MAP = ("pytorch", "pytorch_compiled", "drain", "triton_sinkhorn")
SCHEMA = {"eager": "inloop_mhc_e2e_v1", "graph": "inloop_mhc_e2e_graph"}


def _row_first(arm, args, torch):
    """Row-first 20-step map on [B, n, n] logits, differentiable; None keeps the official function."""
    n = 4
    if arm == "drain":
        sys.path.insert(0, str(Path(args.solver) / "src"))
        import drainsinkhorn

        def forward(logits):
            a = torch.full((logits.shape[0], n), 1.0 / n, device=logits.device)
            return drainsinkhorn.solve(-EPSILON * logits, a, a, reg=EPSILON, iterations=ITERATIONS, output="plan",
                                       grad="unroll" if logits.requires_grad else "detach",
                                       validate=False).plan * n
        return forward
    if arm == "triton_sinkhorn":
        sys.path.insert(0, str(Path(args.opponents) / "triton-sinkhorn"))
        from mhc.layer import FusedMHC
        return FusedMHC(mhc_iters=ITERATIONS)
    if arm == "tilelang":
        sys.path.insert(0, str(Path(args.opponents) / "mhc-proj" / "benchmark"))
        from mhc.tilelang.tileexamples import (
            sinkhorn_knopp_tileexamples_n4_backward, sinkhorn_knopp_tileexamples_n4_forward)

        class TileLang(torch.autograd.Function):
            @staticmethod
            def forward(ctx, logits):
                output = sinkhorn_knopp_tileexamples_n4_forward(logits, max_iter=ITERATIONS)["T"]
                ctx.save_for_backward(output)
                return output

            @staticmethod
            def backward(ctx, grad):
                (output,) = ctx.saved_tensors
                return sinkhorn_knopp_tileexamples_n4_backward(grad.contiguous(), output)["D"]
        return TileLang.apply
    raise ValueError(arm)


def install(arm, args, torch, mhc_gpt):
    if arm == "pytorch":
        return
    if arm == "pytorch_compiled":
        mhc_gpt.sinkhorn_knopp = torch.compile(mhc_gpt.sinkhorn_knopp)
        return
    project = _row_first(arm, args, torch)

    def sinkhorn_knopp(logits, iters):
        assert iters == ITERATIONS
        shape = logits.shape
        flat = logits.reshape(-1, shape[-2], shape[-1]).transpose(-1, -2).contiguous()
        return project(flat).transpose(-1, -2).reshape(shape)
    mhc_gpt.sinkhorn_knopp = sinkhorn_knopp


def arm_main(args):
    import numpy as np
    import torch
    from benchmarks.mhc import model as mhc_gpt

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    install(args.arm, args, torch, mhc_gpt)
    torch.manual_seed(args.seed)
    cfg = mhc_gpt.Config()
    model = mhc_gpt.GPT(cfg).cuda()
    decay = [p for _, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for _, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=True, capturable=args.mode == "graph")
    T, micro, accum = cfg.seq_len, args.micro_batch, args.grad_accum
    steps = args.warmup + args.steps
    if args.data:
        tokens = np.memmap(Path(args.data) / "train.bin", dtype=np.uint16, mode="r")
        need = steps * accum * micro * T + 1
        chunk = torch.from_numpy(tokens[:need].astype(np.int64))
    else:
        chunk = torch.randint(0, cfg.vocab_size, (steps * accum * micro * T + 1,),
                              generator=torch.Generator().manual_seed(args.seed))
    batches = []
    for index in range(steps * accum):
        start = index * micro * T
        x = chunk[start:start + micro * T].view(micro, T)
        y = chunk[start + 1:start + micro * T + 1].view(micro, T)
        batches.append((x.cuda(), y.cuda()))
    versions = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    record = (_eager if args.mode == "eager" else _graph)(args, model, opt, batches, steps, versions, torch)
    record["median_step_seconds"] = statistics.median(record["step_seconds"])
    record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    Path(args.output).write_text(json.dumps(record, indent=1), encoding="utf-8")


def _eager(args, model, opt, batches, steps, versions, torch):
    accum = args.grad_accum
    record = {"arm": args.arm, "losses": [], "step_seconds": [], "versions": versions}
    for step in range(steps):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        total = 0.0
        for x, y in batches[step * accum:(step + 1) * accum]:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(x, y) / accum
            loss.backward()
            total += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        record["losses"].append(float(total))
        if step == 0:
            record["first_step_seconds"] = elapsed
        if step >= args.warmup:
            record["step_seconds"].append(elapsed)
    return record


def _graph(args, model, opt, batches, steps, versions, torch):
    accum = args.grad_accum
    micro, T = batches[0][0].shape
    static_x = torch.empty((accum, micro, T), dtype=torch.long, device="cuda")
    static_y = torch.empty_like(static_x)
    total = torch.zeros((), device="cuda")

    def load(step):
        for i, (x, y) in enumerate(batches[step * accum:(step + 1) * accum]):
            static_x[i].copy_(x)
            static_y[i].copy_(y)

    def optimizer_step():
        total.zero_()
        for i in range(accum):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
                loss = model(static_x[i], static_y[i]) / accum
            loss.backward()
            total.add_(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    record = {"arm": args.arm, "cuda_graph": "whole optimizer step", "losses": [], "step_seconds": [],
              "warmup_step_seconds": [], "versions": versions}
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for step in range(args.warmup):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            load(step)
            optimizer_step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            record["warmup_step_seconds"].append(time.perf_counter() - begin)
            record["losses"].append(float(total))
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        optimizer_step()
    torch.cuda.synchronize()
    record["capture_seconds"] = time.perf_counter() - begin
    for step in range(args.warmup, steps):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        load(step)
        graph.replay()
        torch.cuda.synchronize()
        record["step_seconds"].append(time.perf_counter() - begin)
        record["losses"].append(float(total))
    return record


def cell_main(args):
    arms = args.arms.split(",")
    work = Path(args.output).with_suffix("")
    work.mkdir(parents=True, exist_ok=True)
    common = ["--mode", args.mode, "--solver", args.solver, "--opponents", args.opponents, "--seed", str(args.seed),
              "--warmup", str(args.warmup), "--steps", str(args.steps), "--lr", str(args.lr),
              "--micro-batch", str(args.micro_batch), "--grad-accum", str(args.grad_accum)]
    common += ["--data", args.data] if args.data else []
    env_for = json.loads(args.arm_env)
    blocks = []
    for block in range(args.blocks):
        order = arms[block % len(arms):] + arms[:block % len(arms)]
        row = {"index": block, "order": order, "arms": {}}
        for arm in order:
            out = work / f"block{block:02d}_{arm}.json"
            env = os.environ.copy()
            env["PYTHONPATH"] = env_for.get(arm, env_for.get("default", ""))
            command = [sys.executable, "-m", "benchmarks.mhc.step", "arm", "--arm", arm,
                       "--output", str(out)] + common
            completed = subprocess.run(command, env=env, capture_output=True, text=True)
            if completed.returncode != 0:
                row["arms"][arm] = {"error": completed.stderr[-4000:]}
                continue
            row["arms"][arm] = json.loads(out.read_text(encoding="utf-8"))
        blocks.append(row)
    summary = {}
    for arm in arms:
        per = [b["arms"][arm]["median_step_seconds"] for b in blocks if "median_step_seconds" in b["arms"].get(arm, {})]
        ref = [b["arms"]["pytorch"]["median_step_seconds"] for b in blocks
               if "median_step_seconds" in b["arms"].get(arm, {}) and "median_step_seconds" in b["arms"].get("pytorch", {})]
        losses = [b["arms"][arm]["losses"] for b in blocks if "losses" in b["arms"].get(arm, {})]
        base = [b["arms"]["pytorch"]["losses"] for b in blocks if "losses" in b["arms"].get("pytorch", {})]
        summary[arm] = {
            "median_step_ms_per_block": [x * 1e3 for x in per],
            "pytorch_over_arm_per_block": [r / x for r, x in zip(ref, per)] if len(ref) == len(per) else None,
            "max_abs_loss_diff_vs_pytorch": (max(abs(p - q) for p, q in zip(losses[0], base[0]))
                                             if losses and base else None),
        }
    result = {"schema": SCHEMA[args.mode], "mode": args.mode, "arms": arms, "same_map_arms": list(SAME_MAP),
              "iterations": ITERATIONS, "solver": args.solver, "solver_source_ref": args.solver_source_ref,
              "data": args.data, "summary": summary, "blocks": blocks, "command": sys.argv}
    Path(args.output).write_text(json.dumps(result, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("cell", "arm"))
    parser.add_argument("--arm")
    parser.add_argument("--mode", choices=("eager", "graph"), required=True)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--arm-env", default="{}", help="JSON map arm -> PYTHONPATH ('default' for the rest)")
    parser.add_argument("--solver", required=True)
    parser.add_argument("--solver-source-ref", default="")
    parser.add_argument("--opponents", default="")
    parser.add_argument("--data", help="directory with train.bin (benchmarks/mhc/prepare_data.py); random tokens if omitted")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    (cell_main if args.action == "cell" else arm_main)(args)


if __name__ == "__main__":
    main()
