# mHC GPT: model, data, training, captured inputs (Table 1(b), whole steps, 2,500-step training)

Captures the real inputs of the mHC residual-mixing Sinkhorn projection from a small
training run, so batched 4x4 OT/Sinkhorn solvers can be benchmarked on them
(forward and backward with real upstream gradients).

## What the model is

`model.py` is a nanoGPT-style decoder (8 blocks, d_model 384, 6 heads, seq 512, GPT-2
vocabulary, 34.3M parameters of which 14.8M non-embedding) where every attention and
every MLP sublayer uses an mHC residual connection with n = 4 streams, i.e. 16 Sinkhorn
calls per forward pass, each on T = (tokens in the micro-batch) independent 4x4 problems.

It is written from the equations of Xie et al., *mHC: Manifold-Constrained
Hyper-Connections*, arXiv:2512.24880 (DeepSeek-AI):

| Paper | Implementation |
|---|---|
| Eq. 3: `x_{l+1} = H_res x_l + H_post^T F(H_pre x_l, W_l)` | `MHC.forward` |
| Eq. 7: `x' = RMSNorm(vec(x_l))`, `Ht_res = a_res * mat(x' phi_res) + b_res` (same form for pre/post) | `MHC.mappings` |
| Eq. 8: `H_pre = sigmoid`, `H_post = 2 sigmoid`, `H_res = Sinkhorn-Knopp` | `MHC.mappings` |
| Eq. 9: `M0 = exp(Ht_res)`, `M_t = T_r(T_c(M_{t-1}))` | `sinkhorn_knopp` |
| Table 5: n = 4, t_max = 20, gating init a = 0.01, RMSNorm eps 1e-20 | `Config` |

Details the paper leaves open, and the choices made here: RMSNorm without a learned gain
(the paper's fused form divides by the norm after the projection, so a gain folds into
phi); static biases `b` initialised to 0 and `phi` with Xavier-uniform (the same choices as
NVIDIA Megatron-LM `megatron/core/transformer/hyper_connection.py`, which was only read as
a reference, no code copied); the token embedding is copied to all 4 streams and the
streams are averaged before the final norm; `mat()` is a row-major reshape. The whole mHC
path (and the residual streams) runs in float32; attention/MLP use bf16 autocast. The
Sinkhorn backward is plain autograd through the 20 unrolled iterations (the paper uses a
recomputing custom kernel, which gives the same gradient).

No third-party model code or checkpoints are used. The Triton Sinkhorn in
LottoLottoLotto/triton-sinkhorn (MIT) only provides the projection, not the mHC layer, so
it was not used.

## Data

`prepare_data.py` reads 40 parquet row groups (~42M GPT-2 tokens) for training and one
held-out row group (#725, ~1.1M tokens) for evaluation/capture from
`HuggingFaceFW/fineweb-edu`, config `sample-10BT`, file `sample/10BT/000_00000.parquet`,
pinned Hub revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` (license ODC-By 1.0).
Only those row groups are downloaded (HTTP range reads, ~130 MB). Tokenizer: GPT-2 BPE
from `openai-community/gpt2` (MIT).

## Reproduce

```bash
python -m benchmarks.mhc.prepare_data --out data/mhc
python -m benchmarks.train --arm pytorch --seed 1337 --data data/mhc     --capture-steps 0,100,500,1250,2500 --capture-dir data/mhc_captures --eval-every 2500 --eval-batches 8     --output data/mhc_captures/train_log.json
python -m benchmarks.mhc.stats --captures data/mhc_captures --out data/mhc_captures
python -m benchmarks.mhc.select_inputs --captures data/mhc_captures --out data/mhc_inputs
```

Training: AdamW (0.9, 0.95), lr 1e-3, 100 warmup steps, cosine to 1e-4, weight decay 0.1
on matrices only (not on the mHC `alpha`/`b`), grad clip 1.0, micro-batch 8 x 512, grad
accumulation 4 (16,384 tokens/step), seed 1337.
Held-out loss goes from 10.93 to 4.57.

## Output format

`stepSSSSS_layerLL.npz` (+ `.json` description), one per checkpoint step and mHC
sublayer (layer index `2*block + {0: attn, 1: mlp}`). Every array is float32 `[4096, 4, 4]`
(8 held-out sequences x 512 tokens, token index = sequence*512 + position):

- `logits`: pre-exp `Ht_res`, the exact input of Sinkhorn-Knopp.
- `h_res`: the model's Sinkhorn output after 20 iterations (float32).
- `grad_h_res`: upstream gradient dL/dH_res, captured with a backward hook.
- `grad_logits`: dL/dlogits from autograd through the 20 iterations (reference for backward).

L is the mean cross-entropy over the 4096 capture tokens (not divided by the grad-accum
factor). The capture pass uses the current weights and does not update them. The descriptions
record the model config, step, layer, tokens, dataset revision/license, per-array sha256,
torch/CUDA versions and GPU.

`stats.py` writes `STATS.md` / `STATS.csv`: logit mean/std/min/max, iterations to reach a
two-sided marginal L1 residual <= 1e-4 (cap 500), the fraction not converged after 20
iterations, and the residual after 20 iterations, recomputed in float64.

## Caveats

This is a 34M-parameter model trained for ~41M tokens. The logit scale
it reaches (governed by the learned `alpha_res` and `b_res`) is what this run produced, not
a measurement of DeepSeek's 27B models.

Two sublayers carry no learning signal for `H_res` by construction, so their logits stay at
initialisation (`alpha_res = 0.01`, std ~0.013): layer 0 (`block0.attn`), because all 4
input streams are identical copies of the embedding, which makes dL/dH_res constant along
rows and therefore orthogonal to the Sinkhorn tangent space; and layer 15 (`block7.mlp`),
because the streams are averaged afterwards and a doubly stochastic matrix leaves the
stream average unchanged. Both follow from the unspecified stream expand/contract choice.

## Inputs of Table 1(b)

`select_inputs.py` writes the four inputs of Table 1(b) from the step-2,500 capture: sublayers 5 (hard, logit std
4.2), 9 (medium, 1.6) and 14 (easy, 0.3), and all 16 sublayers in one call. Each file holds `logits` and
`upstream` (`grad_h_res`); `python -m benchmarks.bench_layer mhc --logits FILE` times every method on it.

## Other uses of the same model

- `python -m benchmarks.bench_step mhc --mode eager|graph`: whole optimizer steps with each Sinkhorn
  implementation (`step.py`).
- `python -m benchmarks.train --arm <method> --seed <s>`: the full 2,500-step training with one method, held-out
  loss every 100 steps; `--capture-steps` also captures the inputs that method's own training produces.
