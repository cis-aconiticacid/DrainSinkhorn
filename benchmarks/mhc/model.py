"""Small GPT with mHC residual connections (Xie et al., arXiv 2512.24880, DeepSeek).

Written from the paper's equations; no code copied from other implementations.

Per residual sublayer l (attention and MLP each have their own mHC module), with the
n-stream state x_l in R^{n x C} and its flattened row vector x_vec = vec(x_l) in R^{1 x nC}:

  Eq. 7   x' = RMSNorm(x_vec)
          Ht_pre  = a_pre  * (x' phi_pre)       + b_pre      in R^{1 x n}
          Ht_post = a_post * (x' phi_post)      + b_post     in R^{1 x n}
          Ht_res  = a_res  * mat(x' phi_res)    + b_res      in R^{n x n}
  Eq. 8   H_pre = sigmoid(Ht_pre),  H_post = 2 sigmoid(Ht_post),  H_res = SK(Ht_res)
  Eq. 9   M0 = exp(Ht_res);  M_t = T_r(T_c(M_{t-1})),  t_max = 20
  Eq. 3   x_{l+1} = H_res x_l + H_post^T F(H_pre x_l, W_l)

Table 5: n = 4, t_max = 20, gating init a = 0.01, RMSNorm eps = 1e-20.
Not specified by the paper (our choices): RMSNorm has no learned gain (the paper's fused
form divides by the norm after the matmul, so a gain folds into phi); b = 0 at init;
phi uses xavier-uniform init; the embedding is copied to all n streams and the streams
are averaged before the final norm. mat() is a row-major reshape.

The residual streams and the whole mHC path (norm, projection, Sinkhorn, stream mixing)
run in float32; only the attention/MLP sublayers use bf16 autocast.
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 50304
    seq_len: int = 512
    n_layer: int = 8          # transformer blocks (2 mHC sublayers each)
    n_head: int = 6
    d_model: int = 384
    n_streams: int = 4        # mHC expansion rate n
    sinkhorn_iters: int = 20  # t_max
    alpha_init: float = 0.01
    rms_eps: float = 1e-20

    def to_dict(self):
        return asdict(self)


def sinkhorn_knopp(logits: torch.Tensor, iters: int) -> torch.Tensor:
    """Eq. 9: M0 = exp(logits); each iteration normalizes columns (T_c) then rows (T_r)."""
    m = torch.exp(logits)
    for _ in range(iters):
        m = m / m.sum(dim=-2, keepdim=True)  # T_c: columns sum to 1
        m = m / m.sum(dim=-1, keepdim=True)  # T_r: rows sum to 1
    return m


class MHC(nn.Module):
    """Computes (H_pre, H_post, H_res) from the n-stream state and applies Eq. 3."""

    def __init__(self, cfg: Config, name: str):
        super().__init__()
        n, C = cfg.n_streams, cfg.d_model
        self.n, self.cfg, self.name = n, cfg, name
        self.phi = nn.Linear(n * C, n * n + 2 * n, bias=False)  # [phi_pre | phi_post | phi_res]
        nn.init.xavier_uniform_(self.phi.weight)
        self.alpha_pre = nn.Parameter(torch.tensor(cfg.alpha_init))
        self.alpha_post = nn.Parameter(torch.tensor(cfg.alpha_init))
        self.alpha_res = nn.Parameter(torch.tensor(cfg.alpha_init))
        self.bias = nn.Parameter(torch.zeros(n * n + 2 * n))  # [b_pre | b_post | b_res]
        self.capture = None  # set to a dict by the capture routine

    def mappings(self, x):  # x: [B, T, n, C]
        n = self.n
        with torch.autocast(device_type="cuda", enabled=False):
            xv = x.float().flatten(-2)                                          # [B,T,nC]
            xv = xv * torch.rsqrt(xv.pow(2).mean(-1, keepdim=True) + self.cfg.rms_eps)
            p = self.phi(xv)                                                    # [B,T,n^2+2n]
            h_pre = torch.sigmoid(self.alpha_pre * p[..., :n] + self.bias[:n])
            h_post = 2 * torch.sigmoid(self.alpha_post * p[..., n:2 * n] + self.bias[n:2 * n])
            logits = self.alpha_res * p[..., 2 * n:] + self.bias[2 * n:]
            logits = logits.unflatten(-1, (n, n))                               # mat(), row-major
            h_res = sinkhorn_knopp(logits, self.cfg.sinkhorn_iters)
            if self.capture is not None:
                self._record(logits, h_res)
        return h_pre, h_post, h_res

    def _record(self, logits, h_res):
        c = self.capture
        c["logits"] = logits.detach().clone()
        c["h_res"] = h_res.detach().clone()
        if logits.requires_grad:
            logits.register_hook(lambda g: c.__setitem__("grad_logits", g.detach().clone()))
            h_res.register_hook(lambda g: c.__setitem__("grad_h_res", g.detach().clone()))

    def forward(self, x, sublayer):  # x: [B, T, n, C], float32 residual streams
        h_pre, h_post, h_res = self.mappings(x)
        with torch.autocast(device_type="cuda", enabled=False):
            f_in = torch.einsum("btj,btjc->btc", h_pre, x)                 # H_pre x_l
        f_out = sublayer(f_in).float()                                     # F(., W_l), bf16 autocast inside
        with torch.autocast(device_type="cuda", enabled=False):
            mixed = torch.einsum("btij,btjc->btic", h_res, x)              # H_res x_l
            return mixed + h_post.unsqueeze(-1) * f_out.unsqueeze(-2)      # + H_post^T F


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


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
        x = self.hc_mlp(x, lambda h: self.mlp(self.ln2(h)))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.wpe = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layer))
        self.ln_f = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.wte.weight  # weight tying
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
        x = h.unsqueeze(-2).expand(B, T, self.cfg.n_streams, -1).contiguous()  # copy to n streams
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x.mean(dim=-2)))
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))
