"""DrainSinkhorn behind GeoTransformer's LearnableLogOptimalTransport interface.

forward(scores (B, M, N), row_masks (B, M), col_masks (B, N)) -> log matching scores (B, M+1, N+1), the
official module's output: log(P) + log(m + n) on unmasked entries, with the dustbin last.

Each problem keeps only its m valid rows and n valid columns plus the dustbin. Patch masks are prefixes
(k-nearest points sorted by distance), so the problem is compacted in place into a W-wide tile with the
dustbin at row m and column n; entries beyond them get zero mass. Sinkhorn is equivariant under this
relabelling, so the K-step map is the same. W = 64 when every problem fits (m + 1 <= 64 and n + 1 <= 64),
which lets DrainSinkhorn use 64-wide tiles instead of the 128-wide tiles that 65 x 65 would need;
otherwise W = M + 1. The compaction and the scatter back to the official layout are part of this module.
"""
import torch
import torch.nn as nn


class DrainLogOptimalTransport(nn.Module):
    def __init__(self, solver, num_iterations, alpha=None, inf=1e12):
        super().__init__()
        self.solver, self.num_iterations, self.inf = solver, num_iterations, inf
        self.alpha = alpha if alpha is not None else nn.Parameter(torch.tensor(1.0))

    def forward(self, scores, row_masks=None, col_masks=None):
        batch, num_row, num_col = scores.shape
        device = scores.device
        if row_masks is None:
            row_masks = torch.ones(batch, num_row, dtype=torch.bool, device=device)
        if col_masks is None:
            col_masks = torch.ones(batch, num_col, dtype=torch.bool, device=device)
        m = row_masks.sum(1)
        n = col_masks.sum(1)
        width = 64 if bool(((m < 64) & (n < 64)).all()) and num_row <= 64 and num_col <= 64 else max(num_row, num_col) + 1
        idx = torch.arange(width, device=device)
        # Compacted cost: valid scores stay in place, dustbin at row m and column n, alpha inside the problem.
        cost = torch.zeros(batch, width, width, device=device, dtype=scores.dtype)
        cost[:, :num_row, :num_col] = -scores
        row_dust = (idx[None, :, None] == m[:, None, None]) & (idx[None, None, :] <= n[:, None, None])
        col_dust = (idx[None, None, :] == n[:, None, None]) & (idx[None, :, None] <= m[:, None, None])
        cost = torch.where(row_dust | col_dust, -self.alpha, cost)
        total = (m + n).to(scores.dtype)
        a = torch.where(idx[None, :] < m[:, None], 1.0 / total[:, None],
                        torch.where(idx[None, :] == m[:, None], n.to(scores.dtype)[:, None] / total[:, None], 0.0))
        b = torch.where(idx[None, :] < n[:, None], 1.0 / total[:, None],
                        torch.where(idx[None, :] == n[:, None], m.to(scores.dtype)[:, None] / total[:, None], 0.0))
        result = self.solver.solve(cost, a, b, reg=1.0, iterations=self.num_iterations, output="potentials",
                                   grad="unroll" if torch.is_grad_enabled() else "detach")
        f, g = result.f, result.g
        log_plan = f[:, :, None] + g[:, None, :] - cost          # log P in the compacted tile
        # Back to the official layout: row i < M reads compacted row i, row M (dustbin) reads row m.
        rows = torch.cat([torch.arange(num_row, device=device).expand(batch, num_row), m[:, None]], 1)
        cols = torch.cat([torch.arange(num_col, device=device).expand(batch, num_col), n[:, None]], 1)
        rows = rows.clamp(max=width - 1)
        cols = cols.clamp(max=width - 1)
        out = log_plan.gather(1, rows[:, :, None].expand(batch, num_row + 1, width))
        out = out.gather(2, cols[:, None, :].expand(batch, num_row + 1, num_col + 1))
        valid_row = torch.cat([row_masks, torch.ones(batch, 1, dtype=torch.bool, device=device)], 1)
        valid_col = torch.cat([col_masks, torch.ones(batch, 1, dtype=torch.bool, device=device)], 1)
        valid = valid_row[:, :, None] & valid_col[:, None, :]
        out = torch.where(valid, out + torch.log(total)[:, None, None], torch.full_like(out, -self.inf))
        return out
