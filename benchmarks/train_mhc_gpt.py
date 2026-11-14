"""
mHC GPT: training with one Sinkhorn implementation, and capture of the real mHC Sinkhorn inputs.

USE CASE: training
    mHC (Xie et al., arXiv 2512.24880) mixes n = 4 residual streams with a doubly stochastic matrix
    H_res = Sinkhorn-Knopp(logits), 20 iterations, in every attention and MLP sublayer. A 16-sublayer
    model runs 16 Sinkhorn calls per forward pass, each on (tokens in the micro-batch) 4x4 problems.

Uses (paper place in brackets):
    capture   [Table 1(b) inputs; appendix, captured inputs] Train with the model's own loop for 2,500
              steps; at steps 0, 100, 500, 1250, 2500, one fixed held-out micro-batch (8 x 512 tokens)
              runs forward and backward with the current weights (no update) and every sublayer writes
              stepSSSSS_layerLL.npz: logits [T, 4, 4] (Sinkhorn input), h_res (its output), grad_h_res
              (dLoss/dH_res, the upstream gradient), grad_logits. prepare_inputs.py mhc-select then picks
              the four inputs of Table 1(b).
    long run  [Appendix, 2,500 training steps] Train with pytorch, drain or tilelang, seeds 0, 1, 2;
              held-out loss every 100 steps. Batches come from a generator seeded with --seed, which also
              seeds the initialization, so runs with one seed see the same batches whatever the method.

Model, written from the paper's equations (no third-party model code): a nanoGPT-style decoder, 8 blocks,
width 384, 6 heads, sequence 512, GPT-2 vocabulary, 34M parameters, every sublayer with an mHC residual:
    x' = RMSNorm(vec(x_l)) (no learned gain), Ht = a * (x' phi) + b for pre, post and res,
    H_pre = sigmoid, H_post = 2 sigmoid, H_res = Sinkhorn-Knopp(Ht_res): M_0 = exp(Ht_res), then
    20 times columns-normalize, rows-normalize; x_{l+1} = H_res x_l + H_post^T F(H_pre x_l).
    n = 4, gating init a = 0.01, b = 0, phi Xavier-uniform, RMSNorm eps 1e-20; the embedding is copied
    to the 4 streams and the streams are averaged before the final norm. The mHC path runs in FP32;
    attention and MLP in bf16 autocast. The Sinkhorn backward is autograd through the 20 iterations.

Training: AdamW (0.9, 0.95), lr 1e-3, 100 warmup steps, cosine to 1e-4, weight decay 0.1 on matrices
only, gradient clipping 1.0, 4 accumulated micro-batches of 8 x 512 tokens per step, TF32 off.
Data: prepare_inputs.py mhc-tokens (FineWeb-Edu, GPT-2 tokens).

Methods (--arm), each replacing only sinkhorn_knopp: pytorch (the model's own loop), pytorch_compiled
(torch.compile of it), drain, triton_sinkhorn, tilelang (TileLang-mHC). The official function normalizes
columns first; the others run their row-first map on the transposed matrix, which is the same 20-step
map, except tilelang, whose backward is an implicit gradient at its output.

Usage:
    python benchmarks/train_mhc_gpt.py --arm pytorch --seed 1337 --data data/mhc_data \\
        --capture-steps 0,100,500,1250,2500 --capture-dir data/mhc_captures --eval-every 2500 --eval-batches 8 \\
        --output data/mhc_captures/train_log.json
    python benchmarks/train_mhc_gpt.py --arm tilelang --seed 0 --data data/mhc_data --opponents opponents \\
        --output results/long/tilelang_s0.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
ITERATIONS, EPSILON = 20, 0.1
ARMS = ("pytorch", "pytorch_compiled", "drain", "triton_sinkhorn", "tilelang")
SAME_MAP = ("pytorch", "pytorch_compiled", "drain", "triton_sinkhorn")


@dataclass
class Config:
    vocab_size: int = 50304
    seq_len: int = 512
    n_layer: int = 8
    n_head: int = 6
    d_model: int = 384
    n_streams: int = 4
    sinkhorn_iters: int = ITERATIONS
    alpha_init: float = 0.01
    rms_eps: float = 1e-20


def sinkhorn_knopp(logits, iters):
    """M_0 = exp(logits); each iteration normalizes columns, then rows. install() replaces this function."""
    m = torch.exp(logits)
    for _ in range(iters):
        m = m / m.sum(dim=-2, keepdim=True)
        m = m / m.sum(dim=-1, keepdim=True)
    return m


def row_first_map(arm, opponents):
    """The 20-step row-first map of one method on [B, n, n] logits, differentiable."""
    n = 4
    if arm == "drain":
        sys.path.insert(0, str(ROOT / "src"))
        import drainsinkhorn

        def forward(logits):
            a = torch.full((logits.shape[0], n), 1.0 / n, device=logits.device)
            return drainsinkhorn.solve(-EPSILON * logits, a, a, reg=EPSILON, iterations=ITERATIONS, output="plan",
                                       grad="unroll" if logits.requires_grad else "detach", validate=False).plan * n
        return forward
    if arm == "triton_sinkhorn":
        sys.path.insert(0, str(Path(opponents) / "triton-sinkhorn"))
        from mhc.layer import FusedMHC
        return FusedMHC(mhc_iters=ITERATIONS)
    if arm == "tilelang":
        sys.path.insert(0, str(Path(opponents) / "mhc-proj" / "benchmark"))
        from mhc.tilelang.tileexamples import sinkhorn_knopp_tileexamples_n4_backward as backward_fn
        from mhc.tilelang.tileexamples import sinkhorn_knopp_tileexamples_n4_forward as forward_fn

        class TileLang(torch.autograd.Function):
            @staticmethod
            def forward(ctx, logits):
                output = forward_fn(logits, max_iter=ITERATIONS)["T"]
                ctx.save_for_backward(output)
                return output

            @staticmethod
            def backward(ctx, grad):
                (output,) = ctx.saved_tensors
                return backward_fn(grad.contiguous(), output)["D"]
        return TileLang.apply
    raise ValueError(arm)


def install(arm, opponents=""):
    """Replace this module's sinkhorn_knopp by the method's implementation."""
    global sinkhorn_knopp
    if arm == "pytorch":
        return
    if arm == "pytorch_compiled":
        sinkhorn_knopp = torch.compile(sinkhorn_knopp)
        return
    project = row_first_map(arm, opponents)

    def replaced(logits, iters):
        assert iters == ITERATIONS
        shape = logits.shape
        flat = logits.reshape(-1, shape[-2], shape[-1]).transpose(-1, -2).contiguous()
        return project(flat).transpose(-1, -2).reshape(shape)
    sinkhorn_knopp = replaced


class MHC(nn.Module):
    """(H_pre, H_post, H_res) from the n-stream state, and the mHC residual update."""

    def __init__(self, cfg, name):
        super().__init__()
        n, width = cfg.n_streams, cfg.d_model
        self.n, self.cfg, self.name = n, cfg, name
        self.phi = nn.Linear(n * width, n * n + 2 * n, bias=False)  # [phi_pre | phi_post | phi_res]
        nn.init.xavier_uniform_(self.phi.weight)
        self.alpha_pre = nn.Parameter(torch.tensor(cfg.alpha_init))
        self.alpha_post = nn.Parameter(torch.tensor(cfg.alpha_init))
        self.alpha_res = nn.Parameter(torch.tensor(cfg.alpha_init))
        self.bias = nn.Parameter(torch.zeros(n * n + 2 * n))  # [b_pre | b_post | b_res]
        self.capture = None  # a dict while capturing

    def mappings(self, x):  # x: [B, T, n, C]
        n = self.n
        with torch.autocast(device_type="cuda", enabled=False):
            xv = x.float().flatten(-2)
            xv = xv * torch.rsqrt(xv.pow(2).mean(-1, keepdim=True) + self.cfg.rms_eps)
            p = self.phi(xv)
            h_pre = torch.sigmoid(self.alpha_pre * p[..., :n] + self.bias[:n])
            h_post = 2 * torch.sigmoid(self.alpha_post * p[..., n:2 * n] + self.bias[n:2 * n])
            logits = (self.alpha_res * p[..., 2 * n:] + self.bias[2 * n:]).unflatten(-1, (n, n))  # row-major mat()
            h_res = sinkhorn_knopp(logits, self.cfg.sinkhorn_iters)
            if self.capture is not None:
                c = self.capture
                c["logits"], c["h_res"] = logits.detach().clone(), h_res.detach().clone()
                if logits.requires_grad:
                    logits.register_hook(lambda g: c.__setitem__("grad_logits", g.detach().clone()))
                    h_res.register_hook(lambda g: c.__setitem__("grad_h_res", g.detach().clone()))
        return h_pre, h_post, h_res

    def forward(self, x, sublayer):
        h_pre, h_post, h_res = self.mappings(x)
        with torch.autocast(device_type="cuda", enabled=False):
            f_in = torch.einsum("btj,btjc->btc", h_pre, x)
        f_out = sublayer(f_in).float()
        with torch.autocast(device_type="cuda", enabled=False):
            return torch.einsum("btij,btjc->btic", h_res, x) + h_post.unsqueeze(-1) * f_out.unsqueeze(-2)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in self.qkv(x).split(C, dim=-1))
        return self.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=False)
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    def __init__(self, cfg, i):
        super().__init__()
        self.ln1, self.attn, self.hc_attn = nn.RMSNorm(cfg.d_model), Attention(cfg), MHC(cfg, f"block{i}.attn")
        self.ln2, self.mlp, self.hc_mlp = nn.RMSNorm(cfg.d_model), MLP(cfg), MHC(cfg, f"block{i}.mlp")

    def forward(self, x):
        x = self.hc_attn(x, lambda h: self.attn(self.ln1(h)))
        return self.hc_mlp(x, lambda h: self.mlp(self.ln2(h)))


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.wpe = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layer))
        self.ln_f = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.wte.weight
        for name, p in self.named_parameters():
            if name.endswith(("qkv.weight", "fc.weight")) or "wte" in name or "wpe" in name:
                nn.init.normal_(p, std=0.02)
            elif name.endswith("proj.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def mhc_modules(self):
        return [m for b in self.blocks for m in (b.hc_attn, b.hc_mlp)]

    def forward(self, idx, targets):
        B, T = idx.shape
        h = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        x = h.unsqueeze(-2).expand(B, T, self.cfg.n_streams, -1).contiguous()
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x.mean(dim=-2)))
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))


def make_optimizer(model, lr, capturable=False):
    """AdamW, weight decay 0.1 on matrices only (not on the mHC alpha and b)."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95), fused=True, capturable=capturable)


def eval_loss(model, data, micro_batch, seq_len, n_batches):
    """Mean loss over the first n_batches micro-batches of eval.bin."""
    model.eval()
    losses = []
    with torch.no_grad():
        for k in range(n_batches):
            start = k * micro_batch * seq_len
            x = torch.from_numpy(data[start:start + micro_batch * seq_len].astype(np.int64)).view(micro_batch, seq_len)
            y = torch.from_numpy(data[start + 1:start + 1 + micro_batch * seq_len].astype(np.int64)).view(micro_batch, seq_len)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses.append(model(x.cuda(), y.cuda()).item())
    model.train()
    return float(np.mean(losses))


def capture(model, x, y, step, out_dir):
    """Forward and backward on the fixed batch; the gradients are discarded, so training is unaffected."""
    for module in model.mhc_modules():
        module.capture = {}
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(x, y)
    loss.backward()
    model.zero_grad(set_to_none=True)
    n = model.cfg.n_streams
    for index, module in enumerate(model.mhc_modules()):
        record, module.capture = module.capture, None
        arrays = {k: record[k].reshape(-1, n, n).float().cpu().numpy() for k in ("logits", "h_res", "grad_h_res", "grad_logits")}
        np.savez_compressed(out_dir / f"step{step:05d}_layer{index:02d}.npz", **arrays,
                            alpha_res=np.float32(module.alpha_res.item()), capture_loss=np.float32(loss.item()))
    return float(loss.item())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", default="pytorch", choices=ARMS)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--data", required=True, help="folder with train.bin and eval.bin")
    parser.add_argument("--opponents", default="opponents", help="folder with triton-sinkhorn/ and mhc-proj/")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=64)
    parser.add_argument("--capture-steps", default="", help="e.g. 0,100,500,1250,2500")
    parser.add_argument("--capture-batch", type=int, default=8, help="sequences in the fixed capture micro-batch")
    parser.add_argument("--capture-dir")
    parser.add_argument("--output", required=True, help="training log (JSON)")
    args = parser.parse_args()
    capture_steps = sorted(int(s) for s in args.capture_steps.split(",") if s)
    if capture_steps and not args.capture_dir:
        parser.error("--capture-steps needs --capture-dir")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    install(args.arm, args.opponents)
    torch.manual_seed(args.seed)
    cfg = Config()
    T = cfg.seq_len
    train = np.memmap(Path(args.data) / "train.bin", dtype=np.uint16, mode="r")
    held_out = np.memmap(Path(args.data) / "eval.bin", dtype=np.uint16, mode="r")
    model = GPT(cfg).cuda()
    optimizer = make_optimizer(model, args.lr)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        r = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 * args.lr + 0.9 * args.lr * 0.5 * (1 + math.cos(math.pi * r))

    if capture_steps:
        out_dir = Path(args.capture_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tokens = args.capture_batch * T
        cx = torch.from_numpy(held_out[:tokens].astype(np.int64)).view(args.capture_batch, T).cuda()
        cy = torch.from_numpy(held_out[1:tokens + 1].astype(np.int64)).view(args.capture_batch, T).cuda()
    log = {"arm": args.arm, "same_map": args.arm in SAME_MAP, "seed": args.seed, "eval": [], "train": [],
           "step_seconds": [], "captures": []}
    generator = torch.Generator().manual_seed(args.seed)
    start = time.time()
    for step in range(args.steps + 1):
        if step in capture_steps:
            log["captures"].append({"step": step, "capture_loss": capture(model, cx, cy, step, out_dir)})
        if step % args.eval_every == 0 or step == args.steps or step in capture_steps:
            log["eval"].append({"step": step, "eval_loss": eval_loss(model, held_out, args.micro_batch, T, args.eval_batches)})
            print(json.dumps(log["eval"][-1]), flush=True)
        if step == args.steps:
            break
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        total = 0.0
        for _ in range(args.grad_accum):
            index = torch.randint(len(train) - T - 1, (args.micro_batch,), generator=generator)
            x = torch.stack([torch.from_numpy(train[i:i + T].astype(np.int64)) for i in index]).cuda(non_blocking=True)
            y = torch.stack([torch.from_numpy(train[i + 1:i + 1 + T].astype(np.int64)) for i in index]).cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, y) / args.grad_accum
            loss.backward()
            total += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        log["step_seconds"].append(time.perf_counter() - begin)
        if not math.isfinite(total):
            log["diverged_at_step"] = step
            break
        if step % 25 == 0:
            log["train"].append({"step": step, "train_loss": total, "grad_norm": float(norm), "lr": lr_at(step)})
    log["median_step_seconds_after_10"] = statistics.median(log["step_seconds"][10:] or log["step_seconds"])
    log["wall_seconds"] = time.time() - start
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(log, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
