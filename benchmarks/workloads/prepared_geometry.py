"""Generic prepared coordinate task for controlled geometry scans."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from ..core.protocol import SolveRequest, SolveResult
from .mot17_association import build_request as _build_coordinate_request
from .mot17_association import consume_and_validate


def build_request(config: dict[str, Any], *, device: torch.device, rank: int, world_size: int) -> SolveRequest:
    request = _build_coordinate_request(config, device=device, rank=rank, world_size=world_size)
    return replace(request, metadata={**request.metadata, "task": request.metadata["provenance"]["task"]})
