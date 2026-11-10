"""Load task and backend plugins without coupling either side to the other."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any


def load_module(reference: str, *, role: str) -> ModuleType:
    path = Path(reference)
    if path.suffix == ".py" or path.exists():
        if not path.is_file():
            raise ValueError(f"{role} module path is not a file: {path}")
        spec = importlib.util.spec_from_file_location(f"ot_bench_{role}_{path.stem}", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {role} module from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    return importlib.import_module(reference)


def load_json_object(value: str, *, name: str) -> dict[str, Any]:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError(f"{name} must be a JSON object")
    return parsed
