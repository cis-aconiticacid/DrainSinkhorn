"""GPU scheduler smoke adapter; never use for solver comparisons."""

from __future__ import annotations

from typing import Any

import torch

from ..core.protocol import SolveRequest, SolveResult


class _SmokeAdapter:
    def solve(self, request: SolveRequest) -> SolveResult:
        plan = request.a[:, :, None] * request.b[:, None, :]
        return SolveResult(
            plan=plan,
            metadata={"evidence_boundary": "scheduler smoke; no Sinkhorn solve"},
        )


def create_backend(config: dict[str, Any], *, device: torch.device) -> _SmokeAdapter:
    del config, device
    return _SmokeAdapter()
