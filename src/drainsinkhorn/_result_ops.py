"""Explicit consumers of solved potentials; no second Sinkhorn controller."""

from dataclasses import replace

import torch


def _items(result):
    """Restore each ragged problem's scalar epsilon and original tensor view."""
    eps = result._epsilon
    for i, cost in enumerate(result._cost):
        e = (
            eps[i]
            if isinstance(eps, (list, tuple)) or (isinstance(eps, torch.Tensor) and eps.ndim == 1)
            else eps
        )
        yield replace(
            result,
            f=result.f[i],
            g=result.g[i],
            _cost=cost,
            _epsilon=e,
            heterogeneous=False,
            plan=None,
            transport_cost=None,
            regularized_value=None,
        )


def result_output(result, output):
    if result._cost is None:
        raise ValueError("result consumers require the public solve/solve_batch entry")
    if result.heterogeneous:
        return tuple(result_output(item, output) for item in _items(result))
    from .batch import _prepare_dense_epsilon, _requested_outputs

    single = result.f.ndim == 1
    f = result.f[None] if single else result.f
    g = result.g[None] if single else result.g
    eps = _prepare_dense_epsilon(result._epsilon, f.shape[0], f.device, f.dtype)
    if isinstance(result._cost, torch.Tensor):
        cost = result._cost[None] if single else result._cost
        value = _requested_outputs(output, cost, f, g, eps)[0]
    else:
        from ._geometry_consumer_triton import geometry_output

        value = geometry_output(result._cost, f, g, eps, output)
    return value[0] if single else value


def apply_result(result, values, *, normalization=None):
    if normalization not in (None, "row"):
        raise ValueError("normalization must be None or 'row'")
    if result.heterogeneous:
        if len(values) != len(result.f):
            raise ValueError("ragged values require one tensor per problem")
        return tuple(
            apply_result(item, value, normalization=normalization)
            for item, value in zip(_items(result), values)
        )
    if result._cost is None:
        raise ValueError("result consumers require the public solve/solve_batch entry")
    single = result.f.ndim == 1
    if isinstance(result._cost, torch.Tensor):
        # Ordinary matmul keeps dense finite-unroll differentiation intact.
        plan = result.materialize_plan()
        if normalization == "row":
            mass = plan.sum(-1, keepdim=True)
            if bool((mass <= 0).any()):
                raise ValueError("row normalization requires positive row mass")
            plan = plan / mass
        vector = values.ndim == (1 if single else 2)
        answer = plan @ (values.unsqueeze(-1) if vector else values)
        return answer.squeeze(-1) if vector else answer
    from ._geometry_consumer_triton import apply_geometry_transport
    from .batch import _prepare_dense_epsilon

    f, g = (result.f[None], result.g[None]) if single else (result.f, result.g)
    eps = _prepare_dense_epsilon(result._epsilon, f.shape[0], f.device, f.dtype)
    answer = apply_geometry_transport(
        result._cost,
        f,
        g,
        eps,
        values[None] if single else values,
        normalization=normalization,
        _autotune=result._autotune_consumer,
    )
    return answer[0] if single else answer
