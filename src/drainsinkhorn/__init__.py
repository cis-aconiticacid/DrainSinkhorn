"""DrainSinkhorn public API.

One balanced-OT solve API dispatches dense, geometry, resident and ragged
kernels. Explicit Flash-prefixed APIs preserve historical packed controls.
"""

from ._batch_types import BatchSolveResult, SquaredEuclideanGeometry
from .api import (DrainSinkhorn, DrainSinkhornConfig, prepare_geometry_solve,
                  prepare_geometry_training, solve, transport_cost_jvp)
from .batch import solve_batch
from .flash import (
    FlashSinkhornBackend,
    FlashSinkhornConfig,
    FlashSinkhornConvergenceError,
    FlashSinkhornResult,
    FlashSinkhornUnavailableError,
    flashsinkhorn_available,
)
from .flash_packed import (
    FlashPackedConfig,
    FlashPackedFirstPassageProfile,
    FlashPackedWindowResult,
    FlashSinkhornPackedBackend,
    RetirementMode,
)


def prepare_geometry(*args, **kwargs):
    """Lazily import and prepare CUDA squared-Euclidean geometry."""

    from ._geometry_triton import prepare_geometry as _prepare_geometry

    return _prepare_geometry(*args, **kwargs)


def geometry_lse_update(*args, **kwargs):
    """Lazily dispatch one CUDA geometry half-step."""

    from ._geometry_triton import geometry_lse_update as _geometry_lse_update

    return _geometry_lse_update(*args, **kwargs)


def geometry_lse_update_prepared(*args, **kwargs):
    """Lazily dispatch one prepared CUDA geometry half-step."""

    from ._geometry_triton import (
        geometry_lse_update_prepared as _geometry_lse_update_prepared,
    )

    return _geometry_lse_update_prepared(*args, **kwargs)


def apply_geometry_transport(*args, **kwargs):
    """Lazily compute a matrix-free geometry transport consumer."""

    from ._geometry_consumer_triton import (
        apply_geometry_transport as _apply_geometry_transport,
    )

    return _apply_geometry_transport(*args, **kwargs)


def scaling_transport_cost(*args, **kwargs):
    """Lazily evaluate the explicit finite-scaling transport-cost map."""

    from ._scaling_triton import transport_cost

    return transport_cost(*args, **kwargs)


def __getattr__(name: str):
    if name == "PreparedGeometry":
        from ._geometry_triton import PreparedGeometry

        return PreparedGeometry
    raise AttributeError(name)

__version__ = "0.1.0"

DrainSinkhornResult = BatchSolveResult

__all__ = [
    "DrainSinkhorn",
    "DrainSinkhornConfig",
    "DrainSinkhornResult",
    "FlashPackedConfig",
    "FlashPackedFirstPassageProfile",
    "FlashPackedWindowResult",
    "FlashSinkhornBackend",
    "FlashSinkhornConfig",
    "FlashSinkhornConvergenceError",
    "FlashSinkhornPackedBackend",
    "FlashSinkhornResult",
    "FlashSinkhornUnavailableError",
    "RetirementMode",
    "BatchSolveResult",
    "SquaredEuclideanGeometry",
    "PreparedGeometry",
    "apply_geometry_transport",
    "flashsinkhorn_available",
    "geometry_lse_update",
    "geometry_lse_update_prepared",
    "prepare_geometry",
    "prepare_geometry_solve",
    "prepare_geometry_training",
    "transport_cost_jvp",
    "scaling_transport_cost",
    "solve_batch",
    "solve",
]
