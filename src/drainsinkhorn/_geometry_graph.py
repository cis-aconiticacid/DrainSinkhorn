"""Owned CUDA graphs for fixed work and repeated actual reverse schedules."""

from dataclasses import replace
import math

import torch

from ._batch_types import SquaredEuclideanGeometry
from ._geometry_triton import PreparedGeometry
from .batch import (
    _prepare_dense_epsilon,
    _prepare_dense_marginal,
    _solve_prepared_geometry,
    solve_batch,
)


class GeometrySolvePlan:
    """Keep inputs/workspace alive; return independent results on each run.

    Geometry and iteration count are fixed. Marginals and epsilon may change.
    Construction includes preparation, kernel tuning, and graph capture.
    A plan is used sequentially on its owning CUDA device, not concurrently.
    """

    @torch.no_grad()
    def __init__(self, geometry, a=None, b=None, *, reg=.1, iterations=16, tol=1e-4, autotune=None):
        if not isinstance(iterations, int) or iterations < 1:
            raise ValueError("a geometry graph requires a positive fixed iteration count")
        self._initialize(geometry, a, b, reg=reg, iterations=iterations, tol=tol, autotune=autotune)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            self._execute()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(self.device), torch.cuda.graph(self.graph, stream=stream):
            self.captured = self._execute()

    def _initialize(self, geometry, a, b, *, reg, iterations, tol,
                    max_iter=1000, check_every=10, autotune=None):
        if not isinstance(geometry, (PreparedGeometry, SquaredEuclideanGeometry)):
            raise ValueError("a geometry graph requires squared-Euclidean geometry")
        inputs = (getattr(geometry, "x", None), getattr(geometry, "y", None), a, b, reg)
        if any(isinstance(t, torch.Tensor) and t.requires_grad for t in inputs):
            raise ValueError("geometry graph plans support inference only")
        # Reuse the normal boundary to validate, broadcast, and center. The
        # subsequent warmup executes the requested work, so this call need not
        # solve the entire problem a second time during plan construction.
        first = solve_batch(geometry, a, b, reg, iterations=0,
                            tolerance=tol, max_iterations=max_iter, check_every=check_every, diagnostics=False, autotune=autotune)
        self.single = first.f.ndim == 1
        original = first._cost
        owned = []
        for tensor in (original.x, original.y, original.x_squared, original.y_squared):
            value = tensor.detach()
            # A broadcast support owns one copy, not B copies. Geometry kernels
            # use its batch stride, so preserve that layout in both graph plans.
            if value.shape[0] > 1 and value.stride(0) == 0:
                value = value[:1].clone().expand_as(value)
            else:
                value = value.clone()
            owned.append(value)
        self.prepared = PreparedGeometry(*owned, autotune=original.autotune)
        p = self.prepared
        self.device = p.x.device
        self.a = _prepare_dense_marginal(a, p.batch, p.n, self.device, torch.float32, "a").clone()
        self.b = _prepare_dense_marginal(b, p.batch, p.m, self.device, torch.float32, "b").clone()
        self.epsilon = _prepare_dense_epsilon(reg, p.batch, self.device, torch.float32).clone()
        self.initial_a, self.initial_b, self.initial_epsilon = (
            self.a.clone(), self.b.clone(), self.epsilon.clone())
        self.iterations = iterations
        self.tolerance = 1e-4 if tol is None else tol
        return first

    def _replay(self):
        self.graph.replay()

    def _execute(self):
        return _solve_prepared_geometry(
            self.prepared, self.a, self.b, self.epsilon, iterations=self.iterations,
            tolerance=self.tolerance, max_iterations=self.iterations, check_every=1,
            output="potentials", completion="static", diagnostics=False,
        )

    @torch.no_grad()
    def solve(self, a=None, b=None, *, reg=None):
        """Run the captured updates and independent two-sided verifier.

        Omitted marginals/epsilon restore construction-time values. Cloned
        outputs and epsilon ensure a later replay cannot change older results.
        """
        p = self.prepared
        if any(isinstance(t, torch.Tensor) and t.requires_grad for t in (a, b, reg)):
            raise ValueError("geometry graph plans support inference only")
        a = self.initial_a if a is None else _prepare_dense_marginal(
            a, p.batch, p.n, self.device, torch.float32, "a")
        b = self.initial_b if b is None else _prepare_dense_marginal(
            b, p.batch, p.m, self.device, torch.float32, "b")
        eps = self.initial_epsilon if reg is None else _prepare_dense_epsilon(
            reg, p.batch, self.device, torch.float32)
        # The preparation helpers enforce shapes; normal solver contracts also
        # require finite positive epsilon and finite nonnegative equal mass.
        if not bool(torch.isfinite(eps).all() & (eps > 0).all()):
            raise ValueError("epsilon must be finite and positive")
        if not bool(torch.isfinite(a).all() & torch.isfinite(b).all()
                    & (a >= 0).all() & (b >= 0).all()):
            raise ValueError("marginals must be finite and nonnegative")
        if not bool((a.sum(-1) > 0).all() & (b.sum(-1) > 0).all()):
            raise ValueError("marginals must have positive total mass")
        if not torch.allclose(a.sum(-1), b.sum(-1), atol=1e-7, rtol=1e-5):
            raise ValueError("marginals must have equal mass")
        with torch.cuda.device(self.device):
            self.a.copy_(a)
            self.b.copy_(b)
            self.epsilon.copy_(eps)
            self._replay()
            result = self.captured
            f, g = result.f.clone(), result.g.clone()
            if self.single:
                f, g = f[0], g[0]
            return replace(
                result, f=f, g=g, output=(f, g), _cost=p, _epsilon=eps.clone(),
                residual=result.residual.clone(), row_residual=result.row_residual.clone(),
                column_residual=result.column_residual.clone(), converged=result.converged.clone(),
                iterations_per_problem=result.iterations_per_problem.clone(),
                backend=self.captured.backend if self.iterations is None else "triton-geometry-cuda-graph",
            )

    __call__ = solve


class _TrainingReplay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, a, b, eps, plan):
        ctx.plan = plan
        with torch.cuda.device(plan.device):
            for destination, value in zip(plan.inputs, (x, y, a, b, eps)):
                destination.copy_(value)
            plan.forward_graph.replay()
            # Each outstanding forward owns its trajectory. A later replay may
            # reuse the plan's scratch but cannot change an earlier derivative.
            saved = tuple(t.clone() for t in plan.saved)
            ctx.save_for_backward(*saved)
            ctx.mark_non_differentiable(saved[2], saved[3])
            return plan.result.f.clone(), plan.result.g.clone(), *saved[:4]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, df, dg, direct_x, direct_y, _dxx, _dyy):
        plan = ctx.plan
        with torch.cuda.device(plan.device):
            for destination, value in zip(plan.saved, ctx.saved_tensors):
                destination.copy_(value)
            for destination, value in zip(plan.upstream, (df, dg)):
                destination.zero_() if value is None else destination.copy_(value)
            plan.backward_graph.replay()
            dx, dy = plan.gradients[:2]
            dx = dx.clone() if direct_x is None else dx + direct_x
            dy = dy.clone() if direct_y is None else dy + direct_y
            # Both supports use their common midpoint translation. Consumers
            # may add coordinate adjoints; apply that centering chain once.
            dc = dx.sum(1, keepdim=True) + dy.sum(1, keepdim=True)
            gradients = (dx - dc / (2 * dx.shape[1]), dy - dc / (2 * dy.shape[1]),
                         *(t.clone() for t in plan.gradients[2:]))
            gradients = tuple(t if need else None
                              for t, need in zip(gradients, ctx.needs_input_grad[:5]))
        return (*gradients, None)


class GeometryTrainingPlan:
    """Capture fixed-K forward and VJP; coordinates may change between calls.

    Histories or checkpoints are copied into each autograd context, so distinct calls
    may be differentiated in any order. Graph scratch belongs to this plan;
    calls/replays must be sequential on its owning device. Capture is a cold
    cost. No full pairwise cost or transport matrix is allocated.
    """

    @torch.no_grad()
    def __init__(self, geometry, a=None, b=None, *, reg=.1, iterations=16,
                 history_policy="full", tol=1e-4, autotune=None):
        from ._geometry_autograd_triton import geometry_solve_vjp

        if not isinstance(geometry, SquaredEuclideanGeometry):
            raise ValueError("training capture requires SquaredEuclideanGeometry")
        if not isinstance(iterations, int) or iterations < 1:
            raise ValueError("training capture requires positive fixed iterations")
        if history_policy not in ("full", "checkpoint"):
            raise ValueError("training capture requires full or checkpoint history")
        first = solve_batch(geometry, a, b, reg, iterations=iterations,
                            tolerance=tol, diagnostics=False, autotune=autotune)
        self.tolerance = 1e-4 if tol is None else float(tol)
        p = first._cost
        self.device = p.x.device
        self.iterations = iterations
        self.full_history = history_policy == "full"
        self.stride = max(1, math.isqrt(iterations))
        self.inputs = (
            geometry.x.expand_as(p.x).float().clone(),
            geometry.y.expand_as(p.y).float().clone(),
            _prepare_dense_marginal(a, p.batch, p.n, self.device, torch.float32, "a").clone(),
            _prepare_dense_marginal(b, p.batch, p.m, self.device, torch.float32, "b").clone(),
            _prepare_dense_epsilon(reg, p.batch, self.device, torch.float32).clone(),
        )
        if not bool((self.inputs[2] > 0).all() & (self.inputs[3] > 0).all()):
            raise ValueError("training capture requires strictly positive marginals")
        self.initial = tuple(t.clone() for t in self.inputs[2:])
        self.prepared = PreparedGeometry(*(t.clone() for t in
            (p.x, p.y, p.x_squared, p.y_squared)), autotune=p.autotune)
        self.history = ((p.x.new_empty((iterations, p.batch, p.n)),
                         p.x.new_empty((iterations + 1, p.batch, p.m)))
                        if self.full_history else None)
        self.upstream = (torch.zeros_like(self.inputs[2]), torch.zeros_like(self.inputs[3]))
        depth_values = [iterations] * p.batch
        self.device_schedule = (
            torch.full((p.batch,), iterations, device=self.device, dtype=torch.long),
            {iterations: torch.arange(p.batch, device=self.device, dtype=torch.long)},
        )

        def backward():
            return geometry_solve_vjp(
                self.saved, *self.upstream, needs_input_grad=(True,) * 5,
                depths=depth_values, full_history=self.full_history,
                keys=self.keys, stride=self.stride,
                device_schedule=self.device_schedule, autotune=self.prepared.autotune,
            )

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            self._forward()
            backward()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self.forward_graph, self.backward_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.device(self.device), torch.cuda.graph(self.forward_graph, stream=stream):
            self.result = self._forward()
        with torch.cuda.device(self.device), torch.cuda.graph(self.backward_graph, stream=stream):
            self.gradients = backward()

    def _forward(self):
        x, y, a, b, eps = self.inputs
        p = self.prepared
        center = (x.mean(1) + y.mean(1)) * .5
        p.x.copy_(x - center[:, None])
        p.y.copy_(y - center[:, None])
        p.x_squared.copy_(p.x.square().sum(-1))
        p.y_squared.copy_(p.y.square().sum(-1))
        if self.full_history:
            self.history[1][0].zero_()
            replay = {"history": self.history}
        else:
            replay = {"stride": self.stride, "checkpoints": {0: torch.zeros_like(b)}}
        result = _solve_prepared_geometry(
            p, a, b, eps, iterations=self.iterations, tolerance=self.tolerance,
            max_iterations=self.iterations, check_every=1, output="potentials",
            completion="static", diagnostics=False, _replay=replay,
        )
        self.keys = () if self.full_history else tuple(sorted(replay["checkpoints"]))
        states = self.history if self.full_history else tuple(replay["checkpoints"][k] for k in self.keys)
        self.saved = (p.x, p.y, p.x_squared, p.y_squared, a, b, eps, *states)
        return result

    def solve(self, x, y, a=None, b=None, *, reg=None):
        """Return the standard result and consumers for the finite-K map."""
        p = self.prepared
        if x.device != self.device or y.device != self.device:
            raise ValueError("coordinates must be on the plan's CUDA device")
        # Broadcasts remain autograd operations outside the captured region.
        # Their backward sums aliases (including shared geometry and marginals).
        x, y = x.float().expand_as(p.x), y.float().expand_as(p.y)
        a = self.initial[0] if a is None else _prepare_dense_marginal(
            a, p.batch, p.n, self.device, torch.float32, "a")
        b = self.initial[1] if b is None else _prepare_dense_marginal(
            b, p.batch, p.m, self.device, torch.float32, "b")
        eps = self.initial[2] if reg is None else _prepare_dense_epsilon(
            reg, p.batch, self.device, torch.float32)
        valid = (torch.isfinite(x).all() & torch.isfinite(y).all()
                 & torch.isfinite(a).all() & torch.isfinite(b).all()
                 & torch.isfinite(eps).all() & (a > 0).all() & (b > 0).all()
                 & (eps > 0).all())
        if not bool(valid) or not torch.allclose(a.sum(-1), b.sum(-1), atol=1e-7, rtol=1e-5):
            raise ValueError("training inputs must be finite with positive epsilon and equal positive mass")
        f, g, px, py, xx, yy = _TrainingReplay.apply(x, y, a, b, eps, self)
        result = self.result
        return replace(
            result, f=f, g=g, output=(f, g), _cost=PreparedGeometry(px, py, xx, yy, autotune=p.autotune),
            _epsilon=eps.clone(), residual=result.residual.clone(),
            row_residual=result.row_residual.clone(), column_residual=result.column_residual.clone(),
            converged=result.converged.clone(), iterations_per_problem=result.iterations_per_problem.clone(),
            backend="triton-geometry-training-graph",
        )

    __call__ = solve


class _CachedGeometryReverse:
    """One owned reverse graph; repeat a signature before paying capture cost.

    This caches execution, never forward stopping decisions or old numerical
    states. Each autograd context supplies its own saved tensors. A different
    depth/layout/gradient signature discards the entry and runs eager first.
    """

    def __init__(self):
        self.signature = None
        self.graph = None
        self.saved = self.upstream = self.outputs = self.schedule = None
        self.statistics = {"eager_misses": 0, "captures": 0, "replays": 0}

    def run(self, saved_tensors, df, dg, **options):
        from ._geometry_autograd_triton import geometry_solve_vjp

        device = saved_tensors[0].device
        signature = (
            tuple(options["depths"]), tuple(options["needs_input_grad"]),
            options["full_history"], options["reuse_adjoint"], tuple(options["keys"]),
            options["stride"], options["backward_steps"],
            options.get("compact_history", False), options.get("autotune", True),
            tuple((tuple(t.shape), tuple(t.stride())) for t in saved_tensors),
        )
        if signature != self.signature:
            self.signature = signature
            self.graph = self.saved = self.upstream = self.outputs = self.schedule = None
            self.statistics["eager_misses"] += 1
            return geometry_solve_vjp(saved_tensors, df, dg, **options)

        with torch.cuda.device(device):
            if self.graph is None:
                self.saved = tuple(t.clone() for t in saved_tensors)
                self.upstream = (torch.zeros_like(saved_tensors[4]),
                                 torch.zeros_like(saved_tensors[5]))
            else:
                for destination, value in zip(self.saved, saved_tensors):
                    destination.copy_(value)
            for destination, value in zip(self.upstream, (df, dg)):
                destination.zero_() if value is None else destination.copy_(value)
            if self.graph is None:
                depths = options["depths"]
                self.schedule = (
                    torch.tensor(depths, device=device),
                    {depth: torch.tensor([i for i, k in enumerate(depths) if k >= depth],
                                         device=device, dtype=torch.long)
                     for depth in sorted(set(depths))},
                )
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    geometry_solve_vjp(self.saved, *self.upstream,
                                       device_schedule=self.schedule, **options)
                torch.cuda.current_stream(device).wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.outputs = geometry_solve_vjp(
                        self.saved, *self.upstream, device_schedule=self.schedule, **options)
                self.statistics["captures"] += 1
            self.graph.replay()
            self.statistics["replays"] += 1
            # Outputs survive a later backward using the same captured buffers.
            return tuple(None if t is None else t.clone() for t in self.outputs)


class GeometryAdaptiveTrainingPlan:
    """Fresh adaptive forward; cache a repeated actual reverse schedule.

    Uses the ordinary solver, history and VJP. One plan is sequential and
    device/shape-specific; its one-entry cache cannot grow with depth diversity.
    Cache misses are eager. The second consecutive matching reverse captures,
    so capture still needs to be amortized over later matching backwards.
    """

    @torch.no_grad()
    def __init__(self, geometry, a=None, b=None, *, reg=.1, tol=1e-4,
                 max_iter=1000, check_every=10, history_policy="full", autotune=None):
        from .batch import _validate_solver_controls

        if not isinstance(geometry, SquaredEuclideanGeometry):
            raise ValueError("adaptive training capture requires SquaredEuclideanGeometry")
        _validate_solver_controls(None, tol, max_iter, check_every, "active")
        if history_policy not in ("full", "checkpoint"):
            raise ValueError("adaptive training plan requires full or checkpoint history")
        first = solve_batch(geometry, a, b, reg, iterations=0, diagnostics=False, autotune=autotune)
        p = first._cost
        self.autotune = p.autotune
        self.device, self.x_shape, self.y_shape = p.x.device, p.x.shape, p.y.shape
        self.initial = (
            _prepare_dense_marginal(a, p.batch, p.n, self.device, torch.float32, "a").clone(),
            _prepare_dense_marginal(b, p.batch, p.m, self.device, torch.float32, "b").clone(),
            _prepare_dense_epsilon(reg, p.batch, self.device, torch.float32).clone(),
        )
        self.options = dict(iterations=None, tolerance=tol, max_iterations=max_iter,
                            check_every=check_every, completion="active", output="potentials",
                            history_policy=history_policy, diagnostics=False)
        self.reverse = _CachedGeometryReverse()

    def solve(self, x, y, a=None, b=None, *, reg=None):
        from ._geometry_triton import prepare_geometry
        from .batch import _solve_geometry_batch

        if x.device != self.device or y.device != self.device:
            raise ValueError("coordinates must be on the plan's CUDA device")
        p = prepare_geometry(x.float().expand(self.x_shape), y.float().expand(self.y_shape),
                             autotune=self.autotune)
        a = self.initial[0] if a is None else a
        b = self.initial[1] if b is None else b
        eps = self.initial[2] if reg is None else _prepare_dense_epsilon(
            reg, p.batch, self.device, torch.float32)
        result = _solve_geometry_batch(p, a, b, eps, _reverse_plan=self.reverse, **self.options)
        return replace(result, _cost=p, _epsilon=eps, backend="triton-geometry-adaptive-graph",
                       execution_details={"reverse_graph": dict(self.reverse.statistics)})

    __call__ = solve
