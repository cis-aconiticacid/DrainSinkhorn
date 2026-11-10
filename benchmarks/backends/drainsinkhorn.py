"""DrainSinkhorn adapter loaded from an explicit Git worktree."""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path
from typing import Any

import torch

from ..core.protocol import SolveRequest, SolveResult


class _DrainSinkhornAdapter:
    def __init__(self, source_root: Path, config: dict[str, Any]):
        package_source = source_root / "src"
        if not (package_source / "drainsinkhorn").is_dir():
            raise ValueError(f"DrainSinkhorn package not found under {source_root}")
        sys.path.insert(0, str(package_source))
        self.module = importlib.import_module("drainsinkhorn")
        self.diagnostics = bool(config.get("diagnostics", True))
        self.route = config.get("route", "auto")
        self.completion = config.get("completion")
        self.resident_mode = config.get("resident_mode", "active")
        self.static_steps = config.get("static_steps")
        self.geometry_execution = config.get("geometry_execution", "streaming")
        self.grid_side = config.get("grid_side")
        self.tolerance_override = config.get("tolerance_override")
        if self.tolerance_override is not None and (not isinstance(self.tolerance_override, (int, float))
                or not math.isfinite(float(self.tolerance_override)) or self.tolerance_override <= 0):
            raise ValueError("tolerance_override must be finite and positive")
        if self.geometry_execution not in ("streaming", "separable"):
            raise ValueError("benchmark adapter supports streaming or separable geometry execution")
        if self.geometry_execution == "separable" and (not isinstance(self.grid_side, int) or
                isinstance(self.grid_side, bool) or self.grid_side < 1 or self.grid_side > 16):
            raise ValueError("separable execution requires grid_side in 1..16")
        if self.geometry_execution == "streaming" and self.grid_side is not None:
            raise ValueError("grid_side is only valid for separable execution")
        if self.route not in ("auto", "resident", "geometry"):
            raise ValueError(f"invalid route: {self.route}")
        if self.completion is not None and self.completion not in ("static", "active", "masked"):
            raise ValueError(f"invalid completion: {self.completion}")
        if self.completion == "masked" and self.route != "geometry":
            raise ValueError("masked completion requires the geometry route")
        if self.completion is not None and self.route == "resident" and self.completion != "active":
            raise ValueError("resident route uses active completion; resident static modes use resident_mode")
        if self.resident_mode not in ("active", "static_checked", "static_fixed"):
            raise ValueError(f"invalid resident_mode: {self.resident_mode}")
        if self.resident_mode != "active" and self.route == "geometry":
            raise ValueError("static resident mode cannot use geometry route")
        if self.resident_mode == "active" and self.static_steps is not None:
            raise ValueError("static_steps requires a static resident mode")
        if self.resident_mode != "active" and not (
            self.static_steps == "oracle" or
            isinstance(self.static_steps, int) and not isinstance(self.static_steps, bool) and self.static_steps > 0
        ):
            raise ValueError("static resident mode requires positive static_steps or oracle")
        self._oracle_steps: dict[int, int] = {}

    def solve(self, request: SolveRequest) -> SolveResult:
        cost: Any
        if request.cost is not None:
            if self.geometry_execution == "separable":
                raise ValueError("separable execution requires Cartesian coordinate input")
            cost = request.cost
        else:
            coordinate_scale = math.sqrt(request.cost_scale)
            x = request.x if coordinate_scale == 1.0 else request.x * coordinate_scale
            y = request.y if coordinate_scale == 1.0 else request.y * coordinate_scale
            if self.geometry_execution == "separable":
                shape = (self.grid_side, self.grid_side)
                geometry = self.module.SquaredEuclideanGeometry(x, y, grid_shapes=(shape, shape))
                cost = geometry
            else:
                geometry = self.module.SquaredEuclideanGeometry(x, y)
                cost = (
                    self.module.prepare_geometry(x, y, shared_source=True)
                    if request.shared_source
                    else geometry
                )
        completion = self.completion or ("active" if request.iterations is None else "static")
        if self.tolerance_override is not None and request.iterations is not None:
            raise ValueError("tolerance_override requires adaptive stopping")
        kwargs: dict[str, Any] = {
            "iterations": request.iterations,
            "tolerance": self.tolerance_override if self.tolerance_override is not None else request.tolerance,
            "max_iterations": request.max_iterations,
            "check_every": request.check_every,
            "output": request.output,
            "completion": completion,
            "diagnostics": self.diagnostics,
        }
        if self.geometry_execution == "separable":
            kwargs["geometry_execution"] = "separable"
        if self.route != "auto":
            kwargs["_route"] = self.route
        if self.resident_mode != "active":
            kwargs["_resident_mode"] = self.resident_mode
            if self.static_steps == "oracle":
                request_id = id(request)
                if request_id not in self._oracle_steps:
                    oracle_kwargs = {**kwargs, "_resident_mode": "active"}
                    oracle = self.module.solve_batch(cost, request.a, request.b, request.epsilon, **oracle_kwargs)
                    self._oracle_steps[request_id] = int(oracle.iterations_per_problem.max().item())
                kwargs["_static_steps"] = self._oracle_steps[request_id]
            else:
                kwargs["_static_steps"] = self.static_steps
        result = self.module.solve_batch(
            cost,
            request.a,
            request.b,
            request.epsilon,
            **kwargs,
        )
        actual_backend = getattr(result, "backend", None)
        return SolveResult(
            f=getattr(result, "f", None),
            g=getattr(result, "g", None),
            plan=getattr(result, "plan", None),
            transport_cost=getattr(result, "transport_cost", None),
            regularized_value=getattr(result, "regularized_value", None),
            iterations_per_problem=getattr(result, "iterations_per_problem", None),
            residual=getattr(result, "residual", None),
            metadata={
                "backend": actual_backend,
                "completion": getattr(result, "completion", None),
                "completion_requested": completion,
                "potential_convention": (
                    "absorbed marginals: P=exp((f+g-C)/epsilon)"
                ),
                "shared_source_prepared": request.shared_source,
                "geometry_execution_requested": self.geometry_execution,
                "tolerance_requested": kwargs["tolerance"],
                "route_requested": self.route,
                "route_actual": (
                    "resident" if actual_backend and actual_backend.startswith("triton-resident-")
                    else "separable" if actual_backend and actual_backend.startswith("triton-separable-")
                    else "geometry" if actual_backend and actual_backend.startswith("triton-geometry-")
                    else actual_backend
                ),
                "resident_mode": self.resident_mode if actual_backend and actual_backend.startswith("triton-resident-") else None,
                "static_steps": kwargs.get("_static_steps") if actual_backend and actual_backend.startswith("triton-resident-") else None,
                "first_passage": (getattr(result, "execution_details", None) or {}).get("first_passage"),
            },
        )


def create_backend(config: dict[str, Any], *, device: torch.device) -> _DrainSinkhornAdapter:
    del device
    source_root = config.get("source_root")
    if not source_root:
        raise ValueError("DrainSinkhorn adapter requires source_root")
    return _DrainSinkhornAdapter(Path(source_root).resolve(), config)
