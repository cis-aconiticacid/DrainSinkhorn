"""Generic dense-cost batched balanced entropic OT."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Literal

import torch

from . import _dense_statistics_triton, _dense_triton
from ._batch_types import BatchSolveResult, SquaredEuclideanGeometry
from ._dense_autograd_triton import finite_k_sinkhorn

OutputKind = Literal["potentials", "plan", "transport_cost", "regularized_value"]
CompletionKind = Literal["static", "active", "masked"]


def _validate_solver_controls(
    iterations: int | None,
    tolerance: float | None,
    max_iterations: int,
    check_every: int,
    completion: CompletionKind,
) -> float | None:
    if iterations is not None and (not isinstance(iterations, int) or iterations < 0):
        raise ValueError("iterations must be a nonnegative integer or None")
    if not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if not isinstance(check_every, int) or check_every < 1:
        raise ValueError("check_every must be a positive integer")
    if tolerance is not None and (
        not isinstance(tolerance, (float, int))
        or not math.isfinite(float(tolerance))
        or tolerance <= 0
    ):
        raise ValueError("tolerance must be finite and positive when provided")
    if completion not in {"static", "active", "masked"}:
        raise ValueError("completion must be static, active, or masked")
    return 1e-4 if iterations is None and tolerance is None else tolerance


def _check_finite(name: str, value: torch.Tensor) -> None:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")


def _validate_group_inputs(
    cost: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    epsilon: torch.Tensor,
    *,
    shared_epsilon: bool = False,
    validate: bool = True,
) -> None:
    if cost.ndim != 3 or a.ndim != 2 or b.ndim != 2:
        raise ValueError("group tensors must have shapes cost[B,N,M], a[B,N], b[B,M]")
    batch, n_rows, n_cols = cost.shape
    if a.shape != (batch, n_rows) or b.shape != (batch, n_cols):
        raise ValueError("marginal shapes do not match cost")
    if epsilon.shape != (batch,):
        raise ValueError("epsilon must have one value per problem")
    if not cost.is_floating_point() or not a.is_floating_point() or not b.is_floating_point():
        raise TypeError("cost and marginals must use floating dtypes")
    if any(value.device != cost.device for value in (a, b, epsilon)):
        raise ValueError("cost, marginals, and epsilon must share one device")
    if not validate:
        return
    if cost.is_cuda and cost.dtype == torch.float32 and cost.numel() and _dense_triton.available():
        from ._validation_triton import validate_values

        validate_values(cost, a, b, epsilon, shared_epsilon=shared_epsilon)
        return
    _check_finite("cost", cost[:1] if cost.stride(0) == 0 else cost)
    _check_finite("a", a)
    _check_finite("b", b)
    _check_finite("epsilon", epsilon)
    if bool(torch.any(a < 0)) or bool(torch.any(b < 0)):
        raise ValueError("marginals must be nonnegative")
    source_mass = a.sum(dim=1)
    target_mass = b.sum(dim=1)
    if bool(torch.any(source_mass <= 0)) or bool(torch.any(target_mass <= 0)):
        raise ValueError("each marginal must have positive total mass")
    if not bool(torch.allclose(source_mass, target_mass, rtol=1e-5, atol=1e-7)):
        raise ValueError("balanced OT requires equal source and target mass per problem")
    if bool(torch.any(epsilon <= 0)):
        raise ValueError("epsilon must be finite and positive")


def _torch_half_step(
    cost: torch.Tensor,
    g_active: torch.Tensor,
    log_a_active: torch.Tensor,
    log_b_active: torch.Tensor,
    epsilon_active: torch.Tensor,
    active_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    selected_cost = cost.index_select(0, active_ids)
    eps = epsilon_active[:, None, None]
    next_f = epsilon_active[:, None] * (
        log_b_active.new_zeros(log_b_active.shape[0], log_a_active.shape[1])
        + log_a_active
        - torch.logsumexp((g_active[:, None, :] - selected_cost) / eps, dim=2)
    )
    next_g = epsilon_active[:, None] * (
        log_a_active.new_zeros(log_a_active.shape[0], log_b_active.shape[1])
        + log_b_active
        - torch.logsumexp((next_f[:, :, None] - selected_cost) / eps, dim=1)
    )
    return next_f, next_g


def _residuals(
    cost: torch.Tensor,
    f: torch.Tensor,
    g: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    epsilon: torch.Tensor,
    active_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        if _dense_statistics_triton.supports(cost):
            row_mass, column_mass = _dense_statistics_triton.marginals(
                cost, f, g, epsilon, active_ids
            )
            row = torch.sum(torch.abs(row_mass - a), dim=1)
            column = torch.sum(torch.abs(column_mass - b), dim=1)
            return row, column, torch.maximum(row, column)
        if active_ids is not None:
            cost = cost.index_select(0, active_ids)
        logits = (f[:, :, None] + g[:, None, :] - cost) / epsilon[:, None, None]
        plan = torch.exp(logits)
        row = torch.sum(torch.abs(plan.sum(dim=2) - a), dim=1)
        column = torch.sum(torch.abs(plan.sum(dim=1) - b), dim=1)
        return row, column, torch.maximum(row, column)


def _requested_outputs(
    output: OutputKind,
    cost: torch.Tensor,
    f: torch.Tensor,
    g: torch.Tensor,
    epsilon: torch.Tensor,
) -> tuple[Any, Any, Any, Any]:
    if output == "potentials":
        return (f, g), None, None, None
    if output != "plan" and _dense_statistics_triton.supports(cost):
        value = _dense_statistics_triton.scalar_value(
            cost, f, g, epsilon, regularized=output == "regularized_value"
        )
        if output == "transport_cost":
            return value, None, value, None
        return value, None, None, value
    plan = torch.exp((f[:, :, None] + g[:, None, :] - cost) / epsilon[:, None, None])
    if output == "plan":
        return plan, plan, None, None
    transport_cost = torch.sum(plan * cost, dim=(1, 2))
    if output == "transport_cost":
        return transport_cost, None, transport_cost, None
    log_plan = (f[:, :, None] + g[:, None, :] - cost) / epsilon[:, None, None]
    entropy = torch.nan_to_num(plan * (log_plan - 1.0), nan=0.0)
    regularized_value = transport_cost + torch.sum(epsilon[:, None, None] * entropy, dim=(1, 2))
    return regularized_value, None, None, regularized_value


def _final_outputs(output, cost, f, g, a, b, epsilon, *, shared_kernel=False):
    """Share a scalar-output cost pass with the final marginal audit."""
    if output in {"transport_cost", "regularized_value"} and _dense_statistics_triton.supports(cost):
        statistics = _dense_statistics_triton.scalar_value_and_marginals
        if shared_kernel:
            statistics = _dense_statistics_triton.forward_scalar_value_and_marginals
        value, row_mass, column_mass = statistics(
            cost, f, g, epsilon, regularized=output == "regularized_value"
        )
        with torch.no_grad():
            row = (row_mass - a).abs().sum(1)
            column = (column_mass - b).abs().sum(1)
            residual = torch.maximum(row, column)
        outputs = (value, None, value, None) if output == "transport_cost" else (value, None, None, value)
        return (row, column, residual), outputs
    return _residuals(cost, f, g, a, b, epsilon), _requested_outputs(output, cost, f, g, epsilon)


# Fixed-work resident map: square-ish tiles up to 128 per side, or a short side
# of at most 64 with a padded tile of at most 2**17 elements (e.g. 33 x 2048).
_FIXED_RESIDENT_MAX = 128
_FIXED_RESIDENT_SHORT_SIDE = 64
_FIXED_RESIDENT_ELEMENTS = 1 << 17


def _fixed_resident_fits(n, m):
    rows, cols = triton_next_power_of_2(n), triton_next_power_of_2(m)
    if n <= _FIXED_RESIDENT_MAX and m <= _FIXED_RESIDENT_MAX:
        return True
    return min(rows, cols) <= _FIXED_RESIDENT_SHORT_SIDE and rows * cols <= _FIXED_RESIDENT_ELEMENTS


def triton_next_power_of_2(value):
    return 1 << max(0, int(value) - 1).bit_length()


def _use_adaptive_resident(n, m, *, cuda_float32, requires_grad, iterations, completion):
    """Select the local loop by execution contract, independent of input representation."""
    return (
        cuda_float32
        and not requires_grad
        and iterations is None
        and completion == "active"
        and 0 < n <= 64
        and 0 < m <= 64
    )


def _solve_group(
    cost: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    epsilon: torch.Tensor,
    *,
    iterations: int | None,
    tolerance: float | None,
    max_iterations: int,
    check_every: int,
    completion: CompletionKind,
    output: OutputKind,
    resident: bool = False,
    shared_cost: bool = False,
    shared_kernel: bool = False,
    diagnostics: bool = True,
    validate: bool = True,
) -> BatchSolveResult:
    _validate_group_inputs(cost, a, b, epsilon, shared_epsilon=shared_kernel, validate=validate)
    batch, n_rows, n_cols = cost.shape
    use_triton = (
        _dense_triton.available()
        and cost.is_cuda
        and cost.dtype == torch.float32
        and not any(value.requires_grad for value in (cost, a, b, epsilon))
    )
    if not shared_cost and not shared_kernel and _use_adaptive_resident(
        n_rows, n_cols, cuda_float32=use_triton, requires_grad=False,
        iterations=iterations, completion=completion,
    ):
        from ._resident_triton import adaptive_resident

        result = adaptive_resident(
            cost, a, b, epsilon, tolerance=tolerance,
            max_iterations=max_iterations, check_every=check_every,
            diagnostics=diagnostics,
        )
        requested, plan, transport, regularized = _requested_outputs(
            output, cost, result.f, result.g, epsilon,
        )
        return replace(result, output=requested, plan=plan, transport_cost=transport,
                       regularized_value=regularized, output_kind=output)
    use_finite_k_autograd = (
        iterations is not None
        and cost.is_cuda
        and cost.dtype == torch.float32
        and _dense_triton.available()
        and any(value.requires_grad for value in (cost, a, b, epsilon))
    )
    # Fixed-work small matrices run the whole K-step map (and its reverse) in
    # one resident launch; tiny matrices are packed several per program.
    resident = resident or (
        iterations is not None
        and not shared_cost
        and not shared_kernel
        and cost.is_cuda
        and cost.dtype == torch.float32
        and _dense_triton.available()
        and _fixed_resident_fits(n_rows, n_cols)
    )
    if use_finite_k_autograd or resident or shared_kernel:
        if shared_kernel:
            from ._shared_kernel_triton import finite_k_shared_kernel

            f_full, g_full = finite_k_shared_kernel(cost, a, b, epsilon, iterations)
            backend_name = "shared-kernel-fixed"
        elif resident:
            from ._resident_triton import finite_k_resident, finite_k_resident_plan, plan_fits

            fused_plan = output == "plan" and cost.stride(0) != 0 and plan_fits(n_rows, n_cols)
            if fused_plan:
                # One launch forward (plan and residuals in its epilogue), one launch backward.
                plan, f_full, g_full, row_fused, column_fused = finite_k_resident_plan(
                    cost, a, b, epsilon, iterations)
            else:
                f_full, g_full = finite_k_resident(cost, a, b, epsilon, iterations)
            backend_name = "triton-resident-fixed"
        else:
            f_full, g_full = finite_k_sinkhorn(cost, a, b, epsilon, iterations)
            backend_name = "triton-dense-finite-k-autograd"
        if resident and not shared_kernel and fused_plan:
            residuals = (row_fused, column_fused, torch.maximum(row_fused, column_fused))
            outputs = (plan, plan, None, None)
        elif resident and not shared_kernel and output in {"potentials", "plan"} and cost.stride(0) != 0:
            from ._resident_triton import packed_residuals

            with torch.no_grad():
                residuals = packed_residuals(cost, f_full.detach(), g_full.detach(), a.detach(),
                                             b.detach(), epsilon.detach())
            outputs = _requested_outputs(output, cost, f_full, g_full, epsilon)
        else:
            residuals, outputs = _final_outputs(
                output, cost, f_full, g_full, a, b, epsilon, shared_kernel=shared_kernel
            )
        row_residual, column_residual, residual = residuals
        requested, plan, transport_cost, regularized_value = outputs
        report_tolerance = 1e-4 if tolerance is None else tolerance
        converged = residual <= report_tolerance
        fixed_trace = tuple(batch for _ in range(iterations + 1)) if diagnostics else ()
        fixed_ids = tuple(tuple(range(batch)) for _ in range(iterations + 1)) if diagnostics else ()
        return BatchSolveResult(
            f=f_full,
            g=g_full,
            output=requested,
            plan=plan,
            transport_cost=transport_cost,
            regularized_value=regularized_value,
            iterations_per_problem=torch.full(
                (batch,), iterations, device=cost.device, dtype=torch.long
            ),
            converged=converged,
            residual=residual,
            row_residual=row_residual,
            column_residual=column_residual,
            active_width_trace=fixed_trace,
            logical_active_width_trace=fixed_trace,
            active_ids_trace=fixed_ids,
            backend=backend_name,
            completion=completion,
            output_kind=output,
            heterogeneous=False,
            host_synchronizations=1 if shared_kernel and iterations else 0,
        )
    # Only iterative controller paths need these states. Fixed-work kernels
    # above own their buffers and must not pay for unused log/active state.
    log_a = torch.log(a)
    log_b = torch.log(b)
    f_active = torch.zeros((batch, n_rows), device=cost.device, dtype=cost.dtype)
    g_active = torch.zeros((batch, n_cols), device=cost.device, dtype=cost.dtype)
    active_ids = torch.arange(batch, device=cost.device, dtype=torch.long)
    active_host_ids: list[int] = list(range(batch)) if diagnostics else []
    f_full = torch.zeros_like(f_active)
    g_full = torch.zeros_like(g_active)
    first_passage = torch.full((batch,), -1, device=cost.device, dtype=torch.long)
    active_trace: list[int] = [batch] if diagnostics else []
    logical_trace: list[int] = [batch] if diagnostics else []
    active_ids_trace: list[tuple[int, ...]] = [tuple(active_host_ids)] if diagnostics else []
    logical_ids = active_ids
    logical_host_ids = list(active_host_ids)
    frozen = torch.zeros(batch, device=cost.device, dtype=torch.bool)
    host_syncs = 0
    backend_name = "triton-dense" if use_triton else "torch-dense"
    if shared_cost:
        from ._shared_cost_triton import half_step as shared_half_step

        backend_name = "triton-shared-cost"
    log_a_active = log_a
    log_b_active = log_b
    epsilon_active = epsilon

    if iterations is not None:
        loop_count = iterations
    else:
        loop_count = max_iterations

    for step in range(1, loop_count + 1):
        if active_ids.numel() == 0:
            break
        f_previous = f_active
        g_previous = g_active
        if shared_cost:
            f_next, g_next = shared_half_step(
                cost, g_active, log_a_active, log_b_active, epsilon, active_ids
            )
        elif use_triton:
            f_next, g_next = _dense_triton.half_step(
                cost, g_active, log_a_active, log_b_active, epsilon, active_ids
            )
        else:
            f_next, g_next = _torch_half_step(
                cost, g_active, log_a_active, log_b_active, epsilon_active, active_ids
            )
        if completion == "masked":
            f_active = torch.where(frozen[:, None], f_previous, f_next)
            g_active = torch.where(frozen[:, None], g_previous, g_next)
        else:
            f_active, g_active = f_next, g_next

        should_check = iterations is None and (
            step % check_every == 0 or step == max_iterations
        )
        if iterations is not None:
            if diagnostics:
                active_ids_trace.append(tuple(active_host_ids))
                active_trace.append(int(active_ids.numel()))
                logical_trace.append(int(logical_ids.numel()))
            continue
        if not should_check:
            if diagnostics:
                active_ids_trace.append(
                    tuple(logical_host_ids if completion == "masked" else active_host_ids)
                )
                active_trace.append(int(active_ids.numel()))
                logical_trace.append(int(logical_ids.numel()))
            continue

        host_syncs += 1
        check_ids = logical_ids if completion == "masked" else active_ids
        row, column, residual = _residuals(
            cost,
            f_active.index_select(0, check_ids)
            if completion == "masked"
            else f_active,
            g_active.index_select(0, check_ids)
            if completion == "masked"
            else g_active,
            a.index_select(0, check_ids),
            b.index_select(0, check_ids),
            epsilon.index_select(0, check_ids),
            active_ids=check_ids,
        )
        passed = residual <= tolerance  # type: ignore[operator]
        passed_ids = check_ids[passed]
        if passed_ids.numel():
            passed_first = first_passage.index_select(0, passed_ids) < 0
            first_passage[passed_ids[passed_first]] = step
        if completion == "static":
            if diagnostics:
                active_ids_trace.append(tuple(active_host_ids))
                active_trace.append(int(active_ids.numel()))
                logical_trace.append(int(logical_ids.numel()))
            if bool(torch.all(passed)):
                break
            continue

        if completion == "masked":
            if passed_ids.numel():
                frozen = frozen.index_fill(0, passed_ids, True)
                passed_host = passed.detach().cpu().tolist() if diagnostics else []
                logical_ids = logical_ids[~passed]
                logical_host_ids = [
                    original_id
                    for original_id, is_passed in zip(logical_host_ids, passed_host)
                    if not is_passed
                ]
            if diagnostics:
                active_ids_trace.append(tuple(logical_host_ids))
                active_trace.append(int(active_ids.numel()))
                logical_trace.append(int(logical_ids.numel()))
            if logical_ids.numel() == 0:
                break
            continue

        if passed_ids.numel():
            passed_positions = torch.nonzero(passed, as_tuple=False).flatten()
            f_full = f_full.index_copy(0, passed_ids, f_active.index_select(0, passed_positions))
            g_full = g_full.index_copy(0, passed_ids, g_active.index_select(0, passed_positions))
            keep = ~passed
            active_ids = active_ids[keep]
            f_active = f_active[keep]
            g_active = g_active[keep]
            log_a_active = log_a_active[keep]
            log_b_active = log_b_active[keep]
            epsilon_active = epsilon_active[keep]
            passed_host = passed.detach().cpu().tolist() if diagnostics else []
            active_host_ids = [
                original_id
                for original_id, is_passed in zip(active_host_ids, passed_host)
                if not is_passed
            ]
            logical_ids = active_ids
            logical_host_ids = list(active_host_ids)
        if diagnostics:
            active_ids_trace.append(tuple(active_host_ids))
            active_trace.append(int(active_ids.numel()))
            logical_trace.append(int(logical_ids.numel()))

    if active_ids.numel():
        f_full = f_full.index_copy(0, active_ids, f_active)
        g_full = g_full.index_copy(0, active_ids, g_active)
    residuals, outputs = _final_outputs(
        output, cost, f_full, g_full, a, b, epsilon
    )
    row_residual, column_residual, residual = residuals
    requested, plan, transport_cost, regularized_value = outputs
    report_tolerance = 1e-4 if tolerance is None else tolerance
    converged = residual <= report_tolerance
    if iterations is not None:
        iterations_per_problem = torch.full_like(first_passage, iterations)
    else:
        iterations_per_problem = torch.where(
            first_passage >= 0,
            first_passage,
            torch.full_like(first_passage, max_iterations),
        )
    return BatchSolveResult(
        f=f_full,
        g=g_full,
        output=requested,
        plan=plan,
        transport_cost=transport_cost,
        regularized_value=regularized_value,
        iterations_per_problem=iterations_per_problem,
        converged=converged,
        residual=residual,
        row_residual=row_residual,
        column_residual=column_residual,
        active_width_trace=tuple(active_trace),
        logical_active_width_trace=tuple(logical_trace),
        active_ids_trace=tuple(active_ids_trace),
        backend=backend_name,
        completion=completion,
        output_kind=output,
        heterogeneous=False,
        host_synchronizations=host_syncs,
    )


def _split_argument(value: Any, batch: int, name: str) -> list[Any]:
    if value is None:
        return [None] * batch
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return [value] * batch
        if value.ndim >= 2 and value.shape[0] == batch:
            return [value[index] for index in range(batch)]
        return [value] * batch
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != batch:
            raise ValueError(f"{name} sequence must have one value per problem")
        return list(value)
    return [value] * batch


def _prepare_group_marginal(
    values: list[Any], indices: list[int], length: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    prepared = []
    for index in indices:
        value = values[index]
        if value is None:
            prepared.append(torch.full((length,), 1.0 / length, device=device, dtype=dtype))
        else:
            tensor = torch.as_tensor(value, device=device, dtype=dtype)
            if tensor.shape != (length,):
                raise ValueError(f"marginal at problem {index} must have shape [{length}]")
            prepared.append(tensor)
    return torch.stack(prepared, dim=0)


def _prepare_group_epsilon(
    values: list[Any], indices: list[int], device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    if all(isinstance(values[index], (int, float)) for index in indices):
        # Python scalars: one host-to-device copy for the group instead of one per problem.
        return torch.tensor([float(values[index]) for index in indices], dtype=dtype).to(device)
    prepared = []
    for index in indices:
        tensor = torch.as_tensor(values[index], device=device, dtype=dtype)
        if tensor.ndim != 0:
            raise ValueError(f"epsilon at problem {index} must be scalar")
        prepared.append(tensor)
    return torch.stack(prepared, dim=0)


def _prepare_dense_marginal(
    value: Any,
    batch: int,
    length: int,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> torch.Tensor:
    """Prepare a homogeneous dense marginal without splitting batched tensors."""
    if value is None:
        return torch.full((batch, length), 1.0 / length, device=device, dtype=dtype)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        tensor = torch.as_tensor(value, device=device, dtype=dtype)
        if tensor.shape == (batch, length):
            return tensor.contiguous()
        if tensor.shape == (length,):
            return tensor.expand(batch, -1).contiguous()
    values = _split_argument(value, batch, name)
    return _prepare_group_marginal(values, list(range(batch)), length, device, dtype)


def _prepare_dense_epsilon(
    value: Any,
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Prepare homogeneous dense epsilon values without splitting a [B] tensor."""
    if isinstance(value, (int, float)):  # no host-to-device copy, hence no synchronization
        return torch.full((batch,), float(value), device=device, dtype=dtype)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        tensor = torch.as_tensor(value, device=device, dtype=dtype)
        if tensor.shape == (batch,):
            return tensor.contiguous()
        if tensor.ndim == 0:
            return tensor.expand(batch).contiguous()
    values = _split_argument(value, batch, "epsilon")
    return _prepare_group_epsilon(values, list(range(batch)), device, dtype)


def _public_field(value: Any, single: bool) -> Any:
    if single and isinstance(value, torch.Tensor) and value.ndim >= 1:
        return value[0]
    return value


def _public_output(value: Any, single: bool) -> Any:
    if single and isinstance(value, tuple) and len(value) == 2:
        return tuple(_public_field(item, True) for item in value)
    return _public_field(value, single)


def _geometry_residuals(
    prepared: Any,
    f: torch.Tensor,
    g: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    epsilon: torch.Tensor,
    active_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from ._geometry_triton import geometry_marginal_prepared

    # This is the independent release verifier. It computes both scalar
    # marginals with the dedicated geometry kernel, not the screen result and
    # not the general multi-channel P@V consumer.
    row_mass = torch.zeros_like(a)
    geometry_marginal_prepared(
        prepared, f, g, epsilon, row_mass, active_ids=active_ids
    )
    column_mass = torch.zeros_like(b)
    geometry_marginal_prepared(
        prepared.swapped(), g, f, epsilon, column_mass, active_ids=active_ids
    )
    # Reductions stay within each original batch slot. With active_ids, only
    # those slots are verified; the caller selects them before deciding done.
    row = torch.sum(torch.abs(row_mass - a), dim=1)
    column = torch.sum(torch.abs(column_mass - b), dim=1)
    return row, column, torch.maximum(row, column)


def _geometry_row_screen(
    prepared: Any,
    f: torch.Tensor,
    g: torch.Tensor,
    a: torch.Tensor,
    log_a: torch.Tensor,
    epsilon: torch.Tensor,
    balanced_f: torch.Tensor,
    candidate_ids: torch.Tensor,
    *,
    errors: torch.Tensor | None = None,
) -> torch.Tensor:
    """Screen candidates with the current plan's necessary row condition.

    For standard potentials, the row marginal implied by the current ``g`` is
    ``a * exp((f - balanced_f) / epsilon)``, where ``balanced_f`` is the row
    LSE update ``epsilon * (log(a) - LSE((g - C) / epsilon))``. Therefore the
    row-L1 screen is ``sum(a * abs(expm1((f-balanced_f)/epsilon)))``. This is
    only a candidate screen; the independent two-sided scalar verifier remains
    the release authority.
    """

    if candidate_ids.numel() == 0:
        return torch.empty(0, device=f.device, dtype=f.dtype)
    from ._geometry_triton import geometry_lse_update_prepared

    if errors is None:
        errors = torch.empty_like(f, memory_format=torch.contiguous_format)
    geometry_lse_update_prepared(
        prepared,
        g,
        log_a,
        epsilon,
        balanced_f,
        active_ids=candidate_ids,
        _screen=(f, a, errors),
    )
    return errors[:candidate_ids.numel()].sum(dim=1)


def _solve_geometry_batch(
    geometry: Any,
    a: torch.Tensor | None,
    b: torch.Tensor | None,
    epsilon: float | torch.Tensor,
    *,
    iterations: int | None,
    tolerance: float | None,
    max_iterations: int,
    check_every: int,
    output: OutputKind,
    completion: CompletionKind,
    diagnostics: bool = True,
    history_policy="checkpoint",
    history_budget_bytes=None,
    geometry_execution="streaming",
    initial_potentials=None,
    relaxation=1.0,
    geometry_gradient="unroll",
    backward_steps=None,
    _initial_state=None,
    _reverse_plan=None,
    _route="auto",
    _resident_mode="active",
    _static_steps=None,
) -> BatchSolveResult:
    """Validate and prepare once, then dispatch the shared geometry loop."""
    from ._geometry_triton import PreparedGeometry, prepare_geometry

    x, y = geometry.x, geometry.y
    if x.ndim != 3 or y.ndim != 3 or not x.is_cuda or not y.is_cuda:
        raise ValueError("geometry x/y must be CUDA tensors with shape [B,N,D]/[B,M,D]")
    if x.device != y.device:
        raise ValueError("geometry x/y must share one CUDA device")
    batch, n_rows, dimension = x.shape
    y_batch, n_cols, y_dimension = y.shape
    if (
        y_batch != batch
        or y_dimension != dimension
        or batch < 1
        or n_rows < 1
        or n_cols < 1
        or dimension < 1
    ):
        raise ValueError("geometry batch, support, and feature dimensions must be positive and agree")
    if output != "potentials":
        raise ValueError("geometry solve_batch currently supports output='potentials' only")
    dtype = torch.float32
    a_work = _prepare_dense_marginal(a, batch, n_rows, x.device, dtype, "a")
    b_work = _prepare_dense_marginal(b, batch, n_cols, x.device, dtype, "b")
    if not bool(torch.isfinite(a_work).all()) or not bool(torch.isfinite(b_work).all()):
        raise ValueError("geometry marginals must be finite")
    if bool(torch.any(a_work < 0)) or bool(torch.any(b_work < 0)):
        raise ValueError("geometry marginals must be nonnegative")
    if bool(torch.any(a_work.sum(1) <= 0)) or bool(torch.any(b_work.sum(1) <= 0)):
        raise ValueError("geometry marginals must have positive total mass")
    if not bool(torch.allclose(a_work.sum(1), b_work.sum(1), rtol=1e-5, atol=1e-7)):
        raise ValueError("balanced OT requires equal source and target mass per problem")
    epsilon_work = torch.as_tensor(epsilon, device=x.device, dtype=dtype)
    if epsilon_work.ndim == 0:
        epsilon_work = epsilon_work.expand(batch)
    if epsilon_work.shape != (batch,) or bool(torch.any(epsilon_work <= 0)):
        raise ValueError("geometry epsilon must be positive scalar or shape [B]")
    if not bool(torch.isfinite(epsilon_work).all()):
        raise ValueError("geometry epsilon must be finite")
    # A scalar expand has stride zero. Materialize it once, rather than letting
    # every LSE / marginal launch allocate and copy the full epsilon vector.
    epsilon_work = epsilon_work.contiguous()

    if isinstance(geometry, PreparedGeometry):
        prepared = geometry
    else:
        prepared = prepare_geometry(x, y, grid_shapes=geometry.grid_shapes)
    if _route != "auto" or _resident_mode != "active" or _static_steps is not None:
        if (geometry_execution != "streaming" or initial_potentials is not None
                or relaxation != 1.0 or geometry_gradient != "unroll"
                or _initial_state is not None or _reverse_plan is not None):
            raise ValueError("route/resident ablations require streaming geometry without warm starts or alternate gradients")
        if torch.is_grad_enabled() and any(
            t.requires_grad for t in (prepared.x, prepared.y, a_work, b_work, epsilon_work)
        ):
            raise ValueError("route/resident ablations support inference only")
    if geometry_gradient == "implicit":
        if (iterations is not None or completion != "active" or geometry_execution != "streaming"
                or initial_potentials is not None or relaxation != 1.0):
            raise ValueError("implicit geometry requires adaptive active streaming without warm/relaxed options")
        from ._geometry_implicit_triton import differentiable_implicit_geometry_solve

        return differentiable_implicit_geometry_solve(
            prepared, a_work, b_work, epsilon_work, tolerance=tolerance,
            max_iterations=max_iterations, check_every=check_every,
        )
    if initial_potentials is not None or relaxation != 1.0:
        if geometry_execution == "separable":
            raise ValueError("separable execution does not support warm starts or relaxation")
        from ._geometry_execution import autotune_adaptive_geometry

        if iterations is not None or completion != "active" or not 1 <= dimension <= 4 or max(n_rows, n_cols) > 512:
            raise ValueError("warm start/relaxation require adaptive active 1<=D<=4 geometry with N,M<=512")
        if torch.is_grad_enabled() and any(
            t.requires_grad for t in (prepared.x, prepared.y, a_work, b_work, epsilon_work)
        ):
            raise ValueError("warm start/relaxation currently support inference only")
        if initial_potentials is not None:
            if len(initial_potentials) != 2:
                raise ValueError("initial_potentials must contain f and g")
            initial_potentials = tuple(
                torch.as_tensor(t, device=x.device, dtype=x.dtype).expand_as(m).contiguous()
                for t, m in zip(initial_potentials, (a_work, b_work))
            )
            if torch.is_grad_enabled() and any(t.requires_grad for t in initial_potentials):
                raise ValueError("warm start currently supports inference only; detach the initial potentials")
            if any(not bool(torch.isfinite(t[m > 0]).all())
                   for t, m in zip(initial_potentials, (a_work, b_work))):
                raise ValueError("initial potentials must be finite on positive-mass supports")
        return autotune_adaptive_geometry(
            prepared, a_work, b_work, epsilon_work, tolerance=tolerance,
            max_iterations=max_iterations, check_every=check_every, diagnostics=diagnostics,
            initial_potentials=initial_potentials, relaxation=relaxation,
        )
    options = dict(
        iterations=iterations, tolerance=tolerance, max_iterations=max_iterations,
        check_every=check_every, output=output, completion=completion, diagnostics=diagnostics,
    )
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (prepared.x, prepared.y, a_work, b_work, epsilon_work)
    ):
        from ._geometry_autograd_triton import differentiable_geometry_solve

        if geometry_execution != "streaming":
            raise ValueError("non-streaming geometry execution currently supports inference only")
        if history_policy != "checkpoint":
            steps = backward_steps or (iterations if iterations is not None else max_iterations)
            required = 4 * (steps * a_work.numel() + (steps + 1) * b_work.numel())
            options["_full_history"] = (history_policy == "full" or
                                         (steps > 1 and required <= history_budget_bytes))
        return differentiable_geometry_solve(
            prepared, a_work, b_work, epsilon_work, _backward_steps=backward_steps,
            _reverse_plan=_reverse_plan, **options,
        )
    if geometry_execution != "streaming" and completion == "masked":
        raise ValueError("non-streaming geometry execution does not support masked completion")
    return _solve_prepared_geometry(prepared, a_work, b_work, epsilon_work,
                                    geometry_execution=geometry_execution, _initial_state=_initial_state,
                                    _route=_route, _resident_mode=_resident_mode,
                                    _static_steps=_static_steps, **options)


def _solve_prepared_geometry(
    prepared,
    a_work,
    b_work,
    epsilon_work,
    *,
    iterations,
    tolerance,
    max_iterations,
    check_every,
    output,
    completion,
    diagnostics,
    _replay=None,
    geometry_execution="streaming",
    _initial_state=None,
    _route="auto",
    _resident_mode="active",
    _static_steps=None,
) -> BatchSolveResult:
    """Execute validated inputs; autograd forward enters here without revalidation.

    Both callers already ran _solve_geometry_batch's boundary checks. The
    reverse pass uses this same forward controller's recorded stopping depths.
    """
    if not prepared.autotune and geometry_execution == "autotune":
        geometry_execution = "streaming"
    x = prepared.x
    batch, n_rows, _ = x.shape
    n_cols = prepared.m
    dtype = x.dtype
    tolerance_value = 1e-4 if tolerance is None else tolerance
    if geometry_execution == "separable":
        from ._separable_triton import solve_separable

        return solve_separable(
            prepared, a_work, b_work, epsilon_work, iterations=iterations,
            tolerance=tolerance_value, max_iterations=max_iterations,
            check_every=check_every, completion=completion, diagnostics=diagnostics,
        )
    if (geometry_execution == "autotune" and _replay is None and _initial_state is None
            and iterations is None and completion == "active"
            and 1 <= prepared.dimension <= 4 and max(n_rows, n_cols) <= 512):
        from ._geometry_execution import autotune_adaptive_geometry

        return autotune_adaptive_geometry(
            prepared, a_work, b_work, epsilon_work,
            tolerance=tolerance_value, max_iterations=max_iterations,
            check_every=check_every, diagnostics=diagnostics,
        )
    resident_eligible = _replay is None and _initial_state is None and _use_adaptive_resident(
        n_rows, n_cols, cuda_float32=x.is_cuda and dtype == torch.float32, requires_grad=False,
        iterations=iterations, completion=completion,
    )
    if _route == "resident" and not resident_eligible:
        raise ValueError("resident route requires CUDA float32, N/M<=64, adaptive active inference without replay")
    use_resident = resident_eligible and _route != "geometry"
    if not use_resident and (_resident_mode != "active" or _static_steps is not None):
        raise ValueError("resident mode and static steps require the resident route")
    if use_resident:
        from ._geometry_triton import materialize_small_cost
        from ._resident_triton import adaptive_resident

        return adaptive_resident(
            materialize_small_cost(prepared), a_work, b_work, epsilon_work,
            tolerance=tolerance_value, max_iterations=max_iterations,
            check_every=check_every, diagnostics=diagnostics,
            _mode=_resident_mode, _static_steps=_static_steps,
        )
    execution_plan = None
    if geometry_execution == "autotune":
        from ._geometry_execution import GeometryExecutionPlan

        execution_plan = GeometryExecutionPlan(prepared)
    log_a = torch.log(a_work)
    log_b = torch.log(b_work)
    history = None if _replay is None else _replay.get("history")
    history_start = 0 if _replay is None else _replay.get("history_start", 0)
    loop_count = iterations if iterations is not None else max_iterations
    f = (history[0][0] if history is not None and loop_count and history_start == 0
         else torch.zeros((batch, n_rows), device=x.device, dtype=dtype))
    g = (history[1][0] if history is not None
         else torch.zeros((batch, n_cols), device=x.device, dtype=dtype))
    if _initial_state is not None:
        f.copy_(_initial_state[0])
        g.copy_(_initial_state[1])
    active_ids = torch.arange(batch, device=x.device, dtype=torch.long)
    active_host_ids = list(range(batch)) if diagnostics else []
    first_passage = torch.full((batch,), -1, device=x.device, dtype=torch.long)
    active_trace: list[int] = [batch] if diagnostics else []
    logical_trace: list[int] = [batch] if diagnostics else []
    active_ids_trace: list[tuple[int, ...]] = [tuple(active_host_ids)] if diagnostics else []
    logical_ids = active_ids
    logical_host_ids = list(active_host_ids)
    frozen = torch.zeros(batch, device=x.device, dtype=torch.bool)
    host_syncs = 0
    balanced_f = torch.empty_like(f) if iterations is None else None
    screen_f_buffer = balanced_f
    screen_errors = torch.empty_like(f) if iterations is None else None
    reuse_screen = iterations is None and completion == "active"
    f_ready = False
    if reuse_screen:
        # The alternating f buffers may contain stale retired slots. Save each
        # accepted state once to the public output, before swapping buffers.
        final_f = torch.empty_like(f)
        final_g = torch.empty_like(g) if history is not None else None
        saved_row = torch.empty_like(epsilon_work)
        saved_column = torch.empty_like(epsilon_work)

    step = 0
    while step < loop_count and active_ids.numel():
        from ._geometry_triton import geometry_lse_update_prepared

        interval_steps = 1
        if execution_plan is not None:
            interval_steps = (loop_count - step if iterations is not None else
                              min(check_every - step % check_every, loop_count - step))
            if f_ready:
                f, balanced_f = balanced_f, f
            execution_plan.run(f, g, log_a, log_b, epsilon_work, active_ids,
                               interval_steps, first_f_ready=f_ready)
            f_ready = False
            step += interval_steps
        else:
            step += 1
            if completion == "masked" and (history is None or iterations is None):
                f_previous = f
                g_previous = g
                next_f = f.clone() if history is None else history[0][step - 1]
                geometry_lse_update_prepared(
                    prepared, g, log_a, epsilon_work, next_f, active_ids=active_ids
                )
                next_g = g.clone() if history is None else history[1][step]
                geometry_lse_update_prepared(
                    prepared.swapped(),
                    next_f,
                    log_b,
                    epsilon_work,
                    next_g,
                    active_ids=active_ids,
                )
                f = torch.where(frozen[:, None], f_previous, next_f)
                g = torch.where(frozen[:, None], g_previous, next_g)
            else:
                # History slices are immutable once the corresponding step commits.
                # Reverse only reads each lane through its recorded stopping depth.
                if history is not None and step > history_start:
                    f = history[0][step - history_start - 1]
                next_g = g if history is None or step <= history_start else history[1][step - history_start]
                if f_ready:
                    if history is None:
                        f, balanced_f = balanced_f, f
                    # With history, the screen already wrote this exact f slice.
                    f_ready = False
                else:
                    geometry_lse_update_prepared(
                        prepared, g, log_a, epsilon_work, f, active_ids=active_ids
                    )
                geometry_lse_update_prepared(
                    prepared.swapped(),
                    f,
                    log_b,
                    epsilon_work,
                    next_g,
                    active_ids=active_ids,
                )
                g = next_g
        if _replay is not None and history is None and step % _replay["stride"] == 0:
            _replay["checkpoints"][step] = g.clone()
        if diagnostics:
            active_trace.extend([int(active_ids.numel())] * interval_steps)
            active_ids_trace.extend([
                tuple(logical_host_ids if completion == "masked" else active_host_ids)
            ] * interval_steps)
            logical_trace.extend([int(logical_ids.numel())] * interval_steps)
        should_check = iterations is None and (
            step % check_every == 0 or step == max_iterations
        )
        if not should_check:
            continue
        host_syncs += 1
        check_ids = logical_ids if completion == "masked" else active_ids
        if history is not None and reuse_screen:
            # A screen is speculative f[step+1], not the accepted f[step].
            # Write directly into the next slice; the cap uses separate scratch.
            balanced_f = history[0][step] if step < loop_count else screen_f_buffer
        screen_residual = _geometry_row_screen(
            prepared,
            f,
            g,
            a_work,
            log_a,
            epsilon_work,
            balanced_f,
            check_ids,
            errors=screen_errors,
        )
        screen_positive = screen_residual <= tolerance_value
        screen_ids = check_ids[screen_positive]
        passed = torch.zeros_like(screen_positive)
        if screen_ids.numel():
            verifier_row, verifier_column, verifier_residual = _geometry_residuals(
                prepared,
                f,
                g,
                a_work,
                b_work,
                epsilon_work,
                active_ids=screen_ids,
            )
            passed[screen_positive] = (
                verifier_residual.index_select(0, screen_ids) <= tolerance_value
            )
        passed_ids = check_ids[passed]
        if passed_ids.numel():
            first = first_passage.index_select(0, passed_ids) < 0
            first_passage[passed_ids[first]] = step
            if reuse_screen:
                final_f.index_copy_(0, passed_ids, f.index_select(0, passed_ids))
                if final_g is not None:
                    final_g.index_copy_(0, passed_ids, g.index_select(0, passed_ids))
                saved_row.index_copy_(0, passed_ids, verifier_row.index_select(0, passed_ids))
                saved_column.index_copy_(0, passed_ids, verifier_column.index_select(0, passed_ids))
        if completion == "static":
            if bool(torch.all(passed)):
                break
            continue
        if completion == "masked":
            if passed_ids.numel():
                frozen = frozen.index_fill(0, passed_ids, True)
                passed_host = passed.detach().cpu().tolist() if diagnostics else []
                logical_ids = logical_ids[~passed]
                logical_host_ids = [
                    original_id
                    for original_id, is_passed in zip(logical_host_ids, passed_host)
                    if not is_passed
                ]
            if diagnostics:
                active_ids_trace.append(tuple(logical_host_ids))
                active_trace.append(int(active_ids.numel()))
                logical_trace.append(int(logical_ids.numel()))
            if logical_ids.numel() == 0:
                break
            continue
        if passed_ids.numel():
            passed_host = passed.detach().cpu().tolist() if diagnostics else []
            keep = ~passed
            active_ids = active_ids[keep]
            active_host_ids = [
                original_id
                for original_id, is_passed in zip(active_host_ids, passed_host)
                if not is_passed
            ]
            logical_ids = active_ids
            logical_host_ids = list(active_host_ids)
        f_ready = reuse_screen
        if diagnostics:
            active_trace.append(int(active_ids.numel()))
            active_ids_trace.append(tuple(active_host_ids))
            logical_trace.append(int(logical_ids.numel()))

    if reuse_screen:
        # Verify only cap survivors; accepted states have not changed. The
        # speculative balanced_f must never replace the cap's returned f.
        if active_ids.numel():
            row, column, _ = _geometry_residuals(
                prepared, f, g, a_work, b_work, epsilon_work, active_ids=active_ids,
            )
            final_f.index_copy_(0, active_ids, f.index_select(0, active_ids))
            if final_g is not None:
                final_g.index_copy_(0, active_ids, g.index_select(0, active_ids))
            saved_row.index_copy_(0, active_ids, row.index_select(0, active_ids))
            saved_column.index_copy_(0, active_ids, column.index_select(0, active_ids))
        f = final_f
        if final_g is not None:
            g = final_g
        row_residual, column_residual = saved_row, saved_column
        residual = torch.maximum(saved_row, saved_column)
    else:
        row_residual, column_residual, residual = _geometry_residuals(
            prepared, f, g, a_work, b_work, epsilon_work, active_ids=None,
        )
    converged = residual <= tolerance_value
    if _replay is not None:
        # Static continues updating previously passing lanes. First-passage
        # telemetry is not their actual reverse depth.
        _replay["depths"] = (
            torch.full_like(first_passage, step)
            if iterations is not None or completion == "static"
            else torch.where(first_passage >= 0, first_passage, step)
        )
    iterations_out = (
        torch.full((batch,), iterations, device=x.device, dtype=torch.long)
        if iterations is not None
        else torch.where(
            first_passage >= 0,
            first_passage,
            torch.full_like(first_passage, max_iterations),
        )
    )
    return BatchSolveResult(
        f=f,
        g=g,
        output=(f, g),
        plan=None,
        transport_cost=None,
        regularized_value=None,
        iterations_per_problem=iterations_out,
        converged=converged,
        residual=residual,
        row_residual=row_residual,
        column_residual=column_residual,
        active_width_trace=tuple(active_trace),
        logical_active_width_trace=tuple(logical_trace),
        active_ids_trace=tuple(active_ids_trace),
        backend="triton-geometry-non-autograd",
        completion=completion,
        output_kind="potentials",
        heterogeneous=False,
        host_synchronizations=host_syncs,
        execution_details=None if execution_plan is None else {"intervals": execution_plan.decisions},
    )


def _solve_ragged_fixed(
    costs: list[torch.Tensor],
    a_values: list[Any],
    b_values: list[Any],
    epsilon_values: list[Any],
    *,
    iterations: int,
    tolerance: float | None,
    output: OutputKind,
    completion: CompletionKind,
    diagnostics: bool = True,
    validate: bool = True,
) -> BatchSolveResult:
    """Pack once, update all shapes together, then restore public outputs."""
    from . import _wide_triton
    from ._ragged_triton import fixed_iterations

    device, dtype = costs[0].device, costs[0].dtype
    batch = len(costs)
    if any(min(cost.shape) < 1 for cost in costs):
        raise ValueError("ragged support sizes must be positive")
    a = [
        _prepare_group_marginal(a_values, [i], c.shape[0], device, dtype)[0]
        for i, c in enumerate(costs)
    ]
    b = [
        _prepare_group_marginal(b_values, [i], c.shape[1], device, dtype)[0]
        for i, c in enumerate(costs)
    ]
    eps = _prepare_group_epsilon(epsilon_values, list(range(batch)), device, dtype)
    if validate:
        # All value checks are read back with one host synchronization.
        mass_a = torch.stack([t.sum() for t in a])
        mass_b = torch.stack([t.sum() for t in b])
        checks = torch.stack([
            torch.stack([torch.isfinite(t).all() for t in [*costs, *a, *b, eps]]).all(),
            torch.stack([(t >= 0).all() for t in [*a, *b]]).all(),
            ((mass_a > 0) & (mass_b > 0)).all(),
            torch.isclose(mass_a, mass_b, rtol=1e-5, atol=1e-7).all(),
            (eps > 0).all(),
        ]).tolist()
        for passed, message in zip(checks, (
                "costs, marginals, and epsilon must be finite",
                "marginals must be nonnegative",
                "each marginal must have positive total mass",
                "balanced OT requires equal source and target mass per problem",
                "epsilon must be positive")):
            if not passed:
                raise ValueError(message)
    # One short side and one long side (label assignment): chunked one-launch iterations.
    short_by_long = all(_wide_triton.supports(cost.shape) for cost in costs)
    plans = None
    if short_by_long and output == "plan":
        f, g, plans = _wide_triton.fixed_iterations(costs, a, b, eps, iterations, plans=True)
    elif short_by_long:
        f, g = _wide_triton.fixed_iterations(costs, a, b, eps, iterations)
    else:
        f, g = fixed_iterations(costs, a, b, eps, iterations)
    outputs, rows, columns, residuals = [], [], [], []
    for i, cost in enumerate(costs):
        if plans is not None:
            # The plan is materialized anyway (in the shifted frame, see _wide_triton); its sums
            # give both residuals for a long side without the general statistics kernel.
            plan = plans[i]
            row = (plan.sum(1) - a[i]).abs().sum()[None]
            column = (plan.sum(0) - b[i]).abs().sum()[None]
            residual, values = (row, column, torch.maximum(row, column)), [plan[None]]
        else:
            residual, values = _final_outputs(
                output, cost[None], f[i][None], g[i][None], a[i][None], b[i][None], eps[i:i + 1]
            )
        rows.append(residual[0])
        columns.append(residual[1])
        residuals.append(residual[2])
        outputs.append(_public_output(values[0], True))
    residual = torch.cat(residuals)
    trace = tuple(batch for _ in range(iterations + 1)) if diagnostics else ()
    ids = tuple(tuple(range(batch)) for _ in range(iterations + 1)) if diagnostics else ()
    return BatchSolveResult(
        f=f,
        g=g,
        output=tuple(outputs),
        plan=tuple(outputs) if output == "plan" else None,
        transport_cost=tuple(outputs) if output == "transport_cost" else None,
        regularized_value=tuple(outputs) if output == "regularized_value" else None,
        iterations_per_problem=torch.full((batch,), iterations, device=device, dtype=torch.long),
        converged=residual <= (1e-4 if tolerance is None else tolerance),
        residual=residual,
        row_residual=torch.cat(rows),
        column_residual=torch.cat(columns),
        active_width_trace=tuple(trace for _ in costs),
        logical_active_width_trace=tuple(trace for _ in costs),
        active_ids_trace=tuple(ids for _ in costs),
        backend=tuple(("triton-wide-fixed" if short_by_long else "triton-ragged-fixed") for _ in costs),
        completion=completion,
        output_kind=output,
        heterogeneous=True,
        host_synchronizations=0,
    )


def _solve_batch(
    cost: torch.Tensor | Sequence[torch.Tensor] | SquaredEuclideanGeometry,
    a: torch.Tensor | Sequence[torch.Tensor] | None = None,
    b: torch.Tensor | Sequence[torch.Tensor] | None = None,
    epsilon: float | torch.Tensor | Sequence[float] = 0.1,
    *,
    iterations: int | None = None,
    tolerance: float | None = None,
    max_iterations: int = 1000,
    check_every: int = 10,
    output: OutputKind = "potentials",
    completion: CompletionKind = "active",
    specialization: Any = None,
    diagnostics: bool = True,
    history_policy="checkpoint",
    history_budget_bytes=None,
    geometry_execution="streaming",
    initial_potentials=None,
    relaxation=1.0,
    geometry_gradient="unroll",
    backward_steps=None,
    _route="auto",
    _resident_mode="active",
    _static_steps=None,
    validate=True,
) -> BatchSolveResult:
    """Solve balanced entropic OT for generic dense cost matrices.

    Homogeneous ``[B,N,M]`` input is updated in native batch tensors.
    CUDA float32 heterogeneous sequences without gradients use packed ragged
    kernels for fixed K; other sequences are grouped by shape. Outputs are
    restored to input order. ``specialization='shape_grouped'`` explicitly
    selects the grouped control; ``'ragged'`` requires the fixed-K CUDA path.
    ``'resident'`` explicitly selects a per-problem fixed-K device loop for
    dense CUDA float32 matrices up to 128x128, including first-order VJP.
    ``'shared_cost'`` reuses cost tiles across problems in an expanded
    ``C[None].expand(B,-1,-1)`` view, with no gradients (CUDA float32).
    Each problem may have its own marginals and epsilon.
    ``'shared_kernel'`` uses standard-domain matrix multi-RHS products for
    shared C and a shared epsilon, fixed iterations and no gradients. It
    retains one Gibbs kernel and raises on non-finite scaling factors.
    ``iterations=K`` executes exactly K Gauss--Seidel rounds;
    omitting it enables residual-controlled convergence.  ``completion`` only
    changes convergence mode: ``static`` keeps the full grid, ``active``
    passes an ``active_ids`` tensor to the next kernel and removes verified
    lanes after host-side two-marginal checks, and ``masked`` keeps the full
    physical grid while logically freezing verified lanes out-of-place.
    """

    if specialization not in (None, "ragged", "shape_grouped", "resident", "shared_cost", "shared_kernel"):
        raise ValueError("specialization must be None, ragged, shape_grouped, resident, shared_cost, or shared_kernel")
    if specialization in ("resident", "shared_cost", "shared_kernel") and not isinstance(cost, torch.Tensor):
        raise ValueError(f"{specialization} specialization requires a dense cost tensor")
    if specialization in ("ragged", "shape_grouped") and (isinstance(cost, torch.Tensor) or not isinstance(cost, Sequence)):
        raise ValueError("ragged/shape_grouped specialization requires a sequence of costs")
    tolerance = _validate_solver_controls(
        iterations, tolerance, max_iterations, check_every, completion
    )
    if output not in {"potentials", "plan", "transport_cost", "regularized_value"}:
        raise ValueError("output must be potentials, plan, transport_cost, or regularized_value")
    if isinstance(cost, SquaredEuclideanGeometry):
        if a is not None and not isinstance(a, torch.Tensor):
            raise TypeError("geometry marginals must be batched torch tensors")
        if b is not None and not isinstance(b, torch.Tensor):
            raise TypeError("geometry marginals must be batched torch tensors")
        return _solve_geometry_batch(
            cost,
            a,
            b,
            epsilon if not isinstance(epsilon, Sequence) else torch.as_tensor(epsilon),
            iterations=iterations,
            tolerance=tolerance,
            max_iterations=max_iterations,
            check_every=check_every,
            output=output,
            completion=completion,
            diagnostics=diagnostics,
            history_policy=history_policy, history_budget_bytes=history_budget_bytes,
            geometry_execution=geometry_execution,
            initial_potentials=initial_potentials, relaxation=relaxation,
            geometry_gradient=geometry_gradient,
            backward_steps=backward_steps,
            _route=_route, _resident_mode=_resident_mode, _static_steps=_static_steps,
        )
    if not isinstance(cost, (torch.Tensor, Sequence)):
        from ._geometry_triton import PreparedGeometry

        if isinstance(cost, PreparedGeometry):
            if a is not None and not isinstance(a, torch.Tensor):
                raise TypeError("geometry marginals must be batched torch tensors")
            if b is not None and not isinstance(b, torch.Tensor):
                raise TypeError("geometry marginals must be batched torch tensors")
            return _solve_geometry_batch(
                cost,
                a,
                b,
                epsilon if not isinstance(epsilon, Sequence) else torch.as_tensor(epsilon),
                iterations=iterations,
                tolerance=tolerance,
                max_iterations=max_iterations,
                check_every=check_every,
                output=output,
                completion=completion,
                diagnostics=diagnostics,
                history_policy=history_policy, history_budget_bytes=history_budget_bytes,
                geometry_execution=geometry_execution,
                initial_potentials=initial_potentials, relaxation=relaxation,
                geometry_gradient=geometry_gradient,
                backward_steps=backward_steps,
                _route=_route, _resident_mode=_resident_mode, _static_steps=_static_steps,
            )
    heterogeneous = not isinstance(cost, torch.Tensor)
    if not heterogeneous:
        if cost.ndim == 2:
            cost_batch = cost.unsqueeze(0)
            single = True
        elif cost.ndim == 3:
            cost_batch = cost
            single = False
        else:
            raise ValueError("cost must have shape [N,M], [B,N,M], or be a tensor sequence")
        batch, n_rows, n_cols = cost_batch.shape
        if specialization == "resident" and not (
            iterations is not None and cost_batch.is_cuda and cost_batch.dtype == torch.float32
            and 0 < n_rows <= 128 and 0 < n_cols <= 128 and _dense_triton.available()
        ):
            raise ValueError("resident requires fixed iterations and CUDA float32 matrices up to 128x128")
        a_batch = _prepare_dense_marginal(
            a, batch, n_rows, cost_batch.device, cost_batch.dtype, "a"
        )
        b_batch = _prepare_dense_marginal(
            b, batch, n_cols, cost_batch.device, cost_batch.dtype, "b"
        )
        eps_batch = _prepare_dense_epsilon(
            epsilon, batch, cost_batch.device, cost_batch.dtype
        )
        if specialization in ("shared_cost", "shared_kernel"):
            if not (
                cost_batch.is_cuda and cost_batch.dtype == torch.float32
                and _dense_triton.available() and batch > 0 and n_rows > 0 and n_cols > 0
                and (batch == 1 or cost_batch.stride(0) == 0)
            ):
                raise ValueError(f"{specialization} requires a CUDA float32 cost with zero batch stride (or B=1)")
            if any(t.requires_grad for t in (cost_batch, a_batch, b_batch, eps_batch)):
                raise ValueError(f"{specialization} currently supports forward calls without gradients")
        if specialization == "shared_kernel" and iterations is None:
            raise ValueError("shared_kernel requires fixed iterations and one shared epsilon")
        result = _solve_group(
            cost_batch,
            a_batch,
            b_batch,
            eps_batch,
            iterations=iterations,
            tolerance=tolerance,
            max_iterations=max_iterations,
            check_every=check_every,
            completion=completion,
            output=output,
            resident=specialization == "resident",
            shared_cost=specialization == "shared_cost",
            shared_kernel=specialization == "shared_kernel",
            diagnostics=diagnostics,
            validate=validate,
        )
        if not single:
            return result
        return BatchSolveResult(
            f=result.f[0],
            g=result.g[0],
            output=_public_output(result.output, True),
            plan=_public_field(result.plan, True),
            transport_cost=_public_field(result.transport_cost, True),
            regularized_value=_public_field(result.regularized_value, True),
            iterations_per_problem=result.iterations_per_problem,
            converged=result.converged,
            residual=result.residual,
            row_residual=result.row_residual,
            column_residual=result.column_residual,
            active_width_trace=result.active_width_trace,
            logical_active_width_trace=result.logical_active_width_trace,
            active_ids_trace=result.active_ids_trace,
            backend=result.backend,
            completion=result.completion,
            output_kind=result.output_kind,
            heterogeneous=False,
            host_synchronizations=result.host_synchronizations,
        )

    costs = list(cost)
    if not costs:
        raise ValueError("cost sequence must not be empty")
    if any(not isinstance(item, torch.Tensor) or item.ndim != 2 for item in costs):
        raise ValueError("each heterogeneous cost must have shape [N,M]")
    if len({item.device for item in costs}) != 1 or len({item.dtype for item in costs}) != 1:
        raise ValueError("heterogeneous cost sequences must share one device and dtype")
    batch = len(costs)
    a_values = _split_argument(a, batch, "a")
    b_values = _split_argument(b, batch, "b")
    if isinstance(epsilon, torch.Tensor) and epsilon.ndim == 1 and epsilon.shape[0] == batch:
        epsilon_values = [epsilon[index] for index in range(batch)]
    else:
        epsilon_values = _split_argument(epsilon, batch, "epsilon")
    ragged_supported = (
        iterations is not None and costs[0].is_cuda and costs[0].dtype == torch.float32
        and _dense_triton.available()
        and not any(isinstance(t, torch.Tensor) and t.requires_grad
                    for t in [*costs, *a_values, *b_values, *epsilon_values])
    )
    if specialization == "ragged" and not ragged_supported:
        raise ValueError("ragged requires fixed iterations, CUDA float32, and no gradients")
    if ragged_supported and specialization != "shape_grouped":
        return _solve_ragged_fixed(
            costs, a_values, b_values, epsilon_values, iterations=iterations,
            tolerance=tolerance, output=output, completion=completion, diagnostics=diagnostics,
            validate=validate,
        )
    groups: dict[tuple[Any, ...], list[int]] = {}
    for index, item in enumerate(costs):
        key = (tuple(item.shape), item.device, item.dtype)
        groups.setdefault(key, []).append(index)
    f_items: list[Any] = [None] * batch
    g_items: list[Any] = [None] * batch
    output_items: list[Any] = [None] * batch
    plan_items: list[Any] = [None] * batch
    transport_items: list[Any] = [None] * batch
    regularized_items: list[Any] = [None] * batch
    iterations_out = torch.empty(batch, dtype=torch.long, device=costs[0].device)
    converged_out = torch.empty(batch, dtype=torch.bool, device=costs[0].device)
    residual_out = torch.empty(batch, dtype=costs[0].dtype, device=costs[0].device)
    row_out = torch.empty_like(residual_out)
    column_out = torch.empty_like(residual_out)
    traces: list[Any] = [None] * batch
    logical_traces: list[Any] = [None] * batch
    id_traces: list[Any] = [None] * batch
    backends: list[Any] = [None] * batch
    syncs = 0
    for indices in groups.values():
        group_cost = torch.stack([costs[index] for index in indices], dim=0)
        n_rows, n_cols = group_cost.shape[1:]
        group_a = _prepare_group_marginal(a_values, indices, n_rows, group_cost.device, group_cost.dtype)
        group_b = _prepare_group_marginal(b_values, indices, n_cols, group_cost.device, group_cost.dtype)
        group_eps = _prepare_group_epsilon(epsilon_values, indices, group_cost.device, group_cost.dtype)
        group_result = _solve_group(
            group_cost,
            group_a,
            group_b,
            group_eps,
            iterations=iterations,
            tolerance=tolerance,
            max_iterations=max_iterations,
            check_every=check_every,
            completion=completion,
            output=output,
            diagnostics=diagnostics,
            validate=validate,
        )
        syncs += group_result.host_synchronizations
        for position, original in enumerate(indices):
            f_items[original] = group_result.f[position]
            g_items[original] = group_result.g[position]
            output_items[original] = (
                (group_result.output[0][position], group_result.output[1][position])
                if output == "potentials"
                else group_result.output[position]
            )
            if group_result.plan is not None:
                plan_items[original] = group_result.plan[position]
            if group_result.transport_cost is not None:
                transport_items[original] = group_result.transport_cost[position]
            if group_result.regularized_value is not None:
                regularized_items[original] = group_result.regularized_value[position]
            iterations_out[original] = group_result.iterations_per_problem[position]
            converged_out[original] = group_result.converged[position]
            residual_out[original] = group_result.residual[position]
            row_out[original] = group_result.row_residual[position]
            column_out[original] = group_result.column_residual[position]
            traces[original] = group_result.active_width_trace
            logical_traces[original] = group_result.logical_active_width_trace
            id_traces[original] = group_result.active_ids_trace
            backends[original] = group_result.backend
    return BatchSolveResult(
        f=tuple(f_items),
        g=tuple(g_items),
        output=tuple(output_items),
        plan=tuple(plan_items) if output == "plan" else None,
        transport_cost=tuple(transport_items) if output == "transport_cost" else None,
        regularized_value=tuple(regularized_items) if output == "regularized_value" else None,
        iterations_per_problem=iterations_out,
        converged=converged_out,
        residual=residual_out,
        row_residual=row_out,
        column_residual=column_out,
        active_width_trace=tuple(traces),
        logical_active_width_trace=tuple(logical_traces),
        active_ids_trace=tuple(id_traces),
        backend=tuple(backends),
        completion=completion,
        output_kind=output,
        heterogeneous=True,
        host_synchronizations=syncs,
    )


__all__ = ["BatchSolveResult", "solve_batch"]


def solve_batch(
    cost,
    a=None,
    b=None,
    epsilon=0.1,
    *,
    iterations=None,
    tolerance=None,
    max_iterations=1000,
    check_every=10,
    output="potentials",
    completion="active",
    specialization=None,
    diagnostics=True,
    history_policy="checkpoint",
    history_budget_bytes=None,
    geometry_execution="auto",
    geometry_cache_budget_bytes=0,
    initial_potentials=None,
    relaxation=1.0,
    geometry_gradient="unroll",
    backward_steps=None,
    _route="auto",
    _resident_mode="active",
    _static_steps=None,
    autotune=None,
    validate=True,
) -> BatchSolveResult:
    """Solve through one core, retaining the historical parameter names.

    Use :func:`drainsinkhorn.solve` for the production defaults (no full trace).
    Geometry is prepared once and retained for explicit result consumers.
    Caller-owned dense inputs must remain unchanged while using lazy consumers.
    """
    from ._kernel_config import resolve_autotune

    automatic_geometry = geometry_execution == "auto"
    requested_geometry_execution = geometry_execution
    if type(geometry_cache_budget_bytes) is not int or geometry_cache_budget_bytes < 0:
        raise ValueError("geometry_cache_budget_bytes must be a nonnegative integer")
    if automatic_geometry:
        geometry_execution = "streaming"
    autotune = resolve_autotune(autotune, getattr(cost, "autotune", True))
    if not autotune and geometry_execution == "autotune":
        geometry_execution = "streaming"
    if history_policy not in ("checkpoint", "full", "budgeted"):
        raise ValueError("history_policy must be checkpoint, full, or budgeted")
    if history_budget_bytes is not None and (
        not isinstance(history_budget_bytes, int) or isinstance(history_budget_bytes, bool)
        or history_budget_bytes < 0
    ):
        raise ValueError("history_budget_bytes must be a nonnegative integer")
    if history_policy == "budgeted" and history_budget_bytes is None:
        raise ValueError("budgeted history requires history_budget_bytes")
    if geometry_execution not in ("streaming", "autotune", "separable"):
        raise ValueError("geometry_execution must be auto, streaming, autotune, or separable")
    if not 0 < relaxation < 2:
        raise ValueError("relaxation must be strictly between zero and two")
    if geometry_gradient not in ("unroll", "implicit"):
        raise ValueError("geometry_gradient must be unroll or implicit")
    if _route not in ("auto", "resident", "geometry"):
        raise ValueError("_route must be auto, resident, or geometry")
    if _resident_mode not in ("active", "static_checked", "static_fixed"):
        raise ValueError("_resident_mode must be active, static_checked, or static_fixed")
    ablation_requested = _route != "auto" or _resident_mode != "active" or _static_steps is not None
    if _resident_mode == "active" and _static_steps is not None:
        raise ValueError("active resident mode does not accept static steps")
    if _resident_mode != "active" and (type(_static_steps) is not int or _static_steps < 1):
        raise ValueError("static resident mode requires positive integer static steps")
    if backward_steps is not None and (
        not isinstance(backward_steps, int) or iterations is None
        or not 1 <= backward_steps <= iterations or completion != "static"
        or geometry_gradient != "unroll"
    ):
        raise ValueError("backward_steps requires finite static geometry unroll and 1<=T<=K")
    if isinstance(cost, (tuple, list)) and cost and all(isinstance(c, SquaredEuclideanGeometry) for c in cost):
        if ablation_requested:
            raise ValueError("route/resident ablations require homogeneous geometry inputs")
        from ._geometry_sequence import solve_geometry_sequence

        return solve_geometry_sequence(
            cost, a, b, epsilon, specialization=specialization, output=output,
            iterations=iterations, tolerance=tolerance, max_iterations=max_iterations,
            check_every=check_every, completion=completion, diagnostics=diagnostics,
            history_policy=history_policy, history_budget_bytes=history_budget_bytes,
            geometry_execution="auto" if automatic_geometry else geometry_execution,
            geometry_cache_budget_bytes=geometry_cache_budget_bytes,
            initial_potentials=initial_potentials,
            relaxation=relaxation, geometry_gradient=geometry_gradient, backward_steps=backward_steps,
            autotune=autotune,
        )
    widths = [v.shape[0] for v in (a, b) if isinstance(v, torch.Tensor) and v.ndim == 2]
    if isinstance(epsilon, torch.Tensor) and epsilon.ndim == 1:
        widths.append(epsilon.shape[0])
    elif isinstance(epsilon, Sequence):
        widths.append(len(epsilon))
    if isinstance(cost, torch.Tensor) and cost.ndim == 2 and widths:
        cost = cost[None].expand(max(widths), -1, -1)
    geometry = isinstance(cost, SquaredEuclideanGeometry)
    if not isinstance(cost, (torch.Tensor, Sequence, SquaredEuclideanGeometry)):
        from ._geometry_triton import PreparedGeometry

        geometry = isinstance(cost, PreparedGeometry)
    if not geometry and (history_policy != "checkpoint" or history_budget_bytes is not None or geometry_cache_budget_bytes
                         or geometry_execution != "streaming" or initial_potentials is not None
                         or relaxation != 1.0 or geometry_gradient != "unroll" or backward_steps is not None
                         or ablation_requested):
        raise ValueError("history and execution options require geometry inputs")
    single = isinstance(cost, torch.Tensor) and cost.ndim == 2
    if geometry:
        if specialization is not None:
            raise ValueError(
                "geometry selects its kernels automatically; specialization is for dense/ragged inputs"
            )
        if isinstance(cost, SquaredEuclideanGeometry):
            from ._geometry_triton import prepare_geometry

            x, y = cost.x, cost.y
            single = x.ndim == y.ndim == 2 and not widths
            if x.ndim == 2:
                x = x.unsqueeze(0)
            if y.ndim == 2:
                y = y.unsqueeze(0)
            if x.ndim != 3 or y.ndim != 3:
                raise ValueError("geometry supports must be [N,D] or [B,N,D]")
            width = max(x.shape[0], y.shape[0], *widths)
            x = x.expand(width, -1, -1)
            y = y.expand(width, -1, -1)
            cost = prepare_geometry(x, y, shared_source=width > 1 and x.stride(0) == 0,
                                    grid_shapes=cost.grid_shapes, autotune=autotune)
        else:
            cost = replace(cost, autotune=autotune)
        if (automatic_geometry and (iterations is None or iterations > 1) and initial_potentials is None
                and relaxation == 1.0 and _route == "auto"
                and not any(isinstance(t, torch.Tensor) and t.requires_grad
                            for t in (cost.x, cost.y, a, b, epsilon))):
            from ._geometry_triton import cache_geometry_dot_products

            cost = cache_geometry_dot_products(cost, budget_bytes=geometry_cache_budget_bytes)
            # Whole-solve calibration includes the indexed executor as a
            # candidate. N<=64 keeps its established dense resident path.
            # Fixed work, autograd, masked completion and preset-only calls
            # retain their existing execution contracts.
            if (autotune and iterations is None and completion == "active"
                    and geometry_gradient == "unroll" and cost.dot_products is None
                    and 1 <= cost.dimension <= 4 and 64 < max(cost.n, cost.m) <= 512):
                geometry_execution = "autotune"
    if output not in {"potentials", "plan", "transport_cost", "regularized_value"}:
        raise ValueError("unknown output kind")
    result = _solve_batch(
        cost,
        a,
        b,
        epsilon,
        iterations=iterations,
        tolerance=tolerance,
        max_iterations=max_iterations,
        check_every=check_every,
        output="potentials" if geometry else output,
        completion=completion,
        specialization=specialization,
        diagnostics=diagnostics,
        history_policy=history_policy, history_budget_bytes=history_budget_bytes,
        geometry_execution=geometry_execution,
        initial_potentials=initial_potentials, relaxation=relaxation,
        geometry_gradient=geometry_gradient,
        backward_steps=backward_steps,
        _route=_route, _resident_mode=_resident_mode, _static_steps=_static_steps,
        validate=validate,
    )
    if geometry and single:
        result = replace(result, f=result.f[0], g=result.g[0], output=(result.f[0], result.g[0]))
    result = replace(result, _cost=cost, _epsilon=epsilon,
                     _autotune_consumer=geometry and geometry_execution == "autotune")
    if geometry:
        storage = ("resident_cost" if result.backend.startswith("triton-resident-")
                   else "cached_dot_products" if cost.dot_products is not None else "streaming")
        result = replace(result, execution_details={
            **(result.execution_details or {}), "geometry_storage": storage,
            "geometry_executor": result.backend,
            "geometry_execution_requested": requested_geometry_execution,
            "geometry_cache_budget_bytes": geometry_cache_budget_bytes,
            "cache_bytes": 0 if cost.dot_products is None else cost.dot_products.untyped_storage().nbytes(),
        })
    if geometry and not autotune:
        from ._kernel_config import preset_for_device
        result = replace(result, execution_details={
            **(result.execution_details or {}),
            "autotune": False, "kernel_preset": preset_for_device(cost.x.device).name,
        })
    if geometry and output != "potentials":
        requested = (
            result.materialize_plan()
            if output == "plan"
            else result.compute_transport_cost()
            if output == "transport_cost"
            else result.compute_regularized_value()
        )
        result = replace(
            result,
            output=requested,
            output_kind=output,
            plan=requested if output == "plan" else None,
            transport_cost=requested if output == "transport_cost" else None,
            regularized_value=requested if output == "regularized_value" else None,
        )
    return result
