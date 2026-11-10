"""Pack geometry jobs, reuse the common solver, and restore original ordering."""

from dataclasses import replace

import torch

from ._batch_types import BatchSolveResult, SquaredEuclideanGeometry


def solve_geometry_sequence(costs, a, b, epsilon, *, specialization, output, **options):
    from ._geometry_triton import PreparedGeometry, prepare_geometry
    from .batch import (
        _prepare_group_epsilon,
        _prepare_group_marginal,
        _solve_geometry_batch,
        _split_argument,
        _validate_solver_controls,
        solve_batch,
    )

    if specialization not in (None, "shape_grouped", "padded", "ragged"):
        raise ValueError("geometry sequences support shape_grouped, padded or ragged specialization")
    separable = options["geometry_execution"] == "separable"
    if options["geometry_execution"] == "auto" and specialization in ("padded", "ragged"):
        # These explicit representations retain their matrix-free execution.
        options["geometry_execution"] = "streaming"
    if specialization in ("padded", "ragged"):
        # Only homogeneous/shape-grouped geometry currently owns a dot cache.
        if options.pop("geometry_cache_budget_bytes", 0):
            raise ValueError("geometry cache budget requires homogeneous or shape-grouped inputs")
    if separable and specialization in ("padded", "ragged"):
        raise ValueError("separable geometry sequences require shape grouping")
    if output not in ("potentials", "plan", "transport_cost", "regularized_value"):
        raise ValueError("unknown output kind")
    if any(c.x.ndim != 2 or c.y.ndim != 2 for c in costs):
        raise ValueError("each geometry job must have [N,D] and [M,D] supports")
    if len({(c.x.device, c.y.device, c.x.shape[-1], c.y.shape[-1]) for c in costs}) != 1:
        raise ValueError("geometry jobs must share device and feature dimension")
    if any(min(c.x.shape[0], c.y.shape[0]) < 1 for c in costs):
        raise ValueError("geometry supports must be nonempty")
    size = len(costs)
    av, bv = _split_argument(a, size, "a"), _split_argument(b, size, "b")
    ev = (
        list(epsilon.unbind())
        if isinstance(epsilon, torch.Tensor) and epsilon.ndim == 1
        else _split_argument(epsilon, size, "epsilon")
    )
    if options["initial_potentials"] is not None:
        raise ValueError("sequence warm states must be supplied to individual shape batches")
    if len(ev) != size:
        raise ValueError("epsilon must have one value per geometry job")
    if specialization == "ragged":
        from ._geometry_ragged import solve_ragged_geometry
        return solve_ragged_geometry(costs, av, bv, ev, output=output, **options)
    groups = {}
    for index, c in enumerate(costs):
        key = None if specialization == "padded" else (c.x.shape, c.y.shape)
        if separable:
            key = (*key, c.grid_shapes)
        groups.setdefault(key, []).append(index)
    results = [None] * size
    syncs = 0
    for indices in groups.values():
        if specialization != "padded":
            first_x, first_y = costs[indices[0]].x, costs[indices[0]].y
            # Repeated jobs can share their actual support storage. Preserve
            # that fact for the geometry kernel's zero-stride batch loader.
            xs = (first_x[None].expand(len(indices), -1, -1)
                  if all(costs[i].x is first_x for i in indices)
                  else torch.stack([costs[i].x for i in indices]))
            ys = (first_y[None].expand(len(indices), -1, -1)
                  if all(costs[i].y is first_y for i in indices)
                  else torch.stack([costs[i].y for i in indices]))
            geom = SquaredEuclideanGeometry(
                xs,
                ys,
                grid_shapes=costs[indices[0]].grid_shapes if separable else None,
            )
            ag = _prepare_group_marginal(av, indices, geom.x.shape[1], geom.x.device, torch.float32)
            bg = _prepare_group_marginal(bv, indices, geom.y.shape[1], geom.y.device, torch.float32)
            eg = _prepare_group_epsilon(ev, indices, geom.x.device, torch.float32)
            sub = solve_batch(geom, ag, bg, eg, output=output, **options)
        else:
            if (
                options["relaxation"] != 1
                or options["geometry_gradient"] != "unroll"
                or options["backward_steps"] is not None
            ):
                raise ValueError("padded geometry currently supports ordinary inference only")
            inputs = [t for c in costs for t in (c.x, c.y)] + av + bv + ev
            if torch.is_grad_enabled() and any(
                isinstance(t, torch.Tensor) and t.requires_grad for t in inputs
            ):
                raise ValueError("padded geometry currently supports inference only")
            n, m = max(c.x.shape[0] for c in costs), max(c.y.shape[0] for c in costs)
            x = costs[0].x.new_zeros((size, n, costs[0].x.shape[-1]), dtype=torch.float32)
            y = x.new_zeros((size, m, x.shape[-1]))
            ag, bg = x.new_zeros((size, n)), x.new_zeros((size, m))
            initial_f = x.new_full((size, n), -float("inf"))
            initial_g = x.new_full((size, m), -float("inf"))
            for i, c in enumerate(costs):
                ni, mi = c.x.shape[0], c.y.shape[0]
                x[i, :ni], y[i, :mi] = c.x, c.y
                ag[i, :ni] = _prepare_group_marginal(av, [i], ni, x.device, torch.float32)[0]
                bg[i, :mi] = _prepare_group_marginal(bv, [i], mi, x.device, torch.float32)[0]
                # Padding must be absent even from the first f update.
                # Actual zero-mass columns retain the ordinary g0=0 convention.
                initial_f[i, :ni] = 0
                initial_g[i, :mi] = 0
            p = prepare_geometry(x, y, autotune=options["autotune"])
            eg = _prepare_group_epsilon(ev, indices, x.device, torch.float32)
            controls = dict(options)
            controls.pop("autotune")
            controls["tolerance"] = _validate_solver_controls(
                controls["iterations"],
                controls["tolerance"],
                controls["max_iterations"],
                controls["check_every"],
                controls["completion"],
            )
            sub = _solve_geometry_batch(
                p,
                ag,
                bg,
                eg,
                output="potentials",
                _initial_state=(initial_f, initial_g),
                **controls,
            )
            sub = replace(sub, _cost=p, _epsilon=eg)
            if output != "potentials":
                value = {
                    "plan": sub.materialize_plan,
                    "transport_cost": sub.compute_transport_cost,
                    "regularized_value": sub.compute_regularized_value,
                }[output]()
                sub = replace(sub, output=value, **{output: value})
        syncs += sub.host_synchronizations
        for local, original in enumerate(indices):
            n, m = costs[original].x.shape[0], costs[original].y.shape[0]
            p = sub._cost
            geometry = PreparedGeometry(
                p.x[local : local + 1, :n],
                p.y[local : local + 1, :m],
                p.x_squared[local : local + 1, :n],
                p.y_squared[local : local + 1, :m],
                grid_shapes=p.grid_shapes, autotune=p.autotune,
                dot_products=None if p.dot_products is None
                else p.dot_products[local : local + 1, :n, :m],
            )
            f, g = sub.f[local, :n], sub.g[local, :m]
            value = (f, g) if output == "potentials" else sub.output[local]
            if output == "plan":
                value = value[:n, :m]
            results[original] = replace(
                sub,
                f=f,
                g=g,
                output=value,
                _cost=geometry,
                _epsilon=eg[local],
                **{
                    name: getattr(sub, name)[local : local + 1]
                    for name in (
                        "iterations_per_problem",
                        "converged",
                        "residual",
                        "row_residual",
                        "column_residual",
                    )
                },
            )
    return BatchSolveResult(
        f=tuple(r.f for r in results),
        g=tuple(r.g for r in results),
        output=tuple(r.output for r in results),
        **{
            name: tuple(r.output for r in results) if output == name else None
            for name in ("plan", "transport_cost", "regularized_value")
        },
        **{
            name: torch.cat([getattr(r, name) for r in results])
            for name in (
                "iterations_per_problem",
                "converged",
                "residual",
                "row_residual",
                "column_residual",
            )
        },
        active_width_trace=tuple(r.active_width_trace for r in results),
        active_ids_trace=tuple(r.active_ids_trace for r in results),
        logical_active_width_trace=tuple(r.logical_active_width_trace for r in results),
        backend="triton-geometry-" + (specialization or "shape_grouped"),
        completion=options["completion"],
        output_kind=output,
        heterogeneous=True,
        execution_details={"per_problem": [r.execution_details for r in results]},
        host_synchronizations=syncs,
        _cost=tuple(r._cost for r in results),
        _epsilon=tuple(r._epsilon for r in results),
    )
