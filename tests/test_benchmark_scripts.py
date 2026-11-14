"""Checks of the benchmark scripts: potential conventions of the compared methods, and the paired analysis."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import analyze  # noqa: E402
import bench_inference as bench  # noqa: E402


def _problem(device="cpu"):
    x = torch.tensor([[[0.0, 0.1], [0.7, 0.4], [1.0, 0.9]], [[0.2, 0.0], [0.5, 0.8], [0.9, 0.3]]])
    y = torch.tensor([[[0.1, 0.3], [0.8, 0.7], [0.4, 0.4]], [[0.0, 0.6], [1.0, 0.1], [0.3, 0.2]]])
    a = torch.tensor([[0.2, 0.3, 0.5], [0.45, 0.1, 0.45]])
    b = torch.tensor([[0.5, 0.35, 0.15], [0.3, 0.6, 0.1]])
    return bench.Problem(*(t.to(device) for t in (x, y, a, b)), eps=0.35, cost_scale=1.3)


def _reference_plan(p):
    """FP64 log-domain Sinkhorn run to convergence."""
    x, y, a, b = (t.double().cpu() for t in (p.x, p.y, p.a, p.b))
    cost = p.cost_scale * torch.cdist(x, y).square()
    f, g = torch.zeros_like(a), torch.zeros_like(b)
    for _ in range(2000):
        f = p.eps * a.log() - p.eps * torch.logsumexp((g[:, None, :] - cost) / p.eps, dim=2)
        g = p.eps * b.log() - p.eps * torch.logsumexp((f[:, :, None] - cost) / p.eps, dim=1)
    return torch.exp((f[:, :, None] + g[:, None, :] - cost) / p.eps)


def _check(p, solve):
    f, g, _, _ = solve()
    assert float(bench.consume(p, f, g).max()) < bench.GATE
    cost = p.cost_scale * torch.cdist(p.x.double(), p.y.double()).square()
    plan = torch.exp((f.double()[:, :, None] + g.double()[:, None, :] - cost) / p.eps).cpu()
    torch.testing.assert_close(plan, _reference_plan(p), atol=2e-3, rtol=0)


@pytest.mark.skipif(importlib.util.find_spec("ot") is None, reason="POT optional")
def test_pot_potentials_absorb_the_marginals():
    p = _problem()
    _check(p, bench.make_pot(p, bench.Settings(tol=1e-6, cap=1000)))


@pytest.mark.skipif(importlib.util.find_spec("geomloss") is None, reason="GeomLoss optional")
def test_geomloss_potentials_absorb_the_marginals():
    p = _problem()
    _check(p, bench.make_geomloss(p, bench.Settings(), steps=2000))


@pytest.mark.skipif(importlib.util.find_spec("ott") is None, reason="OTT-JAX optional")
def test_ott_potentials_absorb_the_marginals():
    p = _problem()
    _check(p, bench.make_ott(p, bench.Settings(tol=1e-6, cap=1000)))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_drainsinkhorn_through_the_benchmark():
    p = _problem("cuda")
    _check(p, bench.make_drain(p, bench.Settings(tol=1e-6, cap=1000)))


def _row(cell, block, method, ms, passed="True"):
    return dict(experiment="t", cell=cell, block=str(block), method=method, median_ms=str(ms), passed=passed)


def test_ratios_are_paired_per_block():
    rows = [_row("c", 0, "drain", 1.0), _row("c", 0, "pot", 2.0), _row("c", 1, "drain", 2.0), _row("c", 1, "pot", 8.0)]
    table = {r["method"]: r for r in analyze.summarize(rows, draws=1000)}
    assert table["pot"]["ratio"] == 3.0  # median of the per-block ratios 2 and 4
    assert (table["pot"]["ratio_min"], table["pot"]["ratio_max"]) == (2.0, 4.0)
    assert (table["pot"]["ci_low"], table["pot"]["ci_high"]) == (2.0, 4.0)


def test_failed_gate_gives_no_ratio_unless_ignored():
    rows = [_row("c", 0, "drain", 1.0), _row("c", 0, "pot", 2.0, passed="False")]
    assert {r["method"]: r for r in analyze.summarize(rows)}["pot"]["ratio"] == "gate failed"
    assert {r["method"]: r for r in analyze.summarize(rows, ignore_gate=True)}["pot"]["ratio"] == 2.0


def test_regrouped_cells_are_summed_per_block():
    rows = [_row("w/random_00", 0, "drain", 1.0), _row("w/random_01", 0, "drain", 2.0),
            _row("w/random_00", 0, "pot", 3.0), _row("w/random_01", 0, "pot", 6.0)]
    table = {r["method"]: r for r in analyze.summarize(analyze.sum_groups(rows))}
    assert table["drain"]["cell"] == "w/random" and table["drain"]["median_ms"] == 3.0
    assert table["pot"]["ratio"] == 3.0
