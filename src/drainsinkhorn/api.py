"""Production API. All numerical execution is owned by batch.solve_batch."""

from dataclasses import asdict, dataclass, replace

import torch

from ._batch_types import SquaredEuclideanGeometry
from .batch import solve_batch


def _detach(value):
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, SquaredEuclideanGeometry):
        return replace(value, x=value.x.detach(), y=value.y.detach())
    if hasattr(value, "x_squared"):
        # PreparedGeometry stays optional so CPU imports do not load Triton.
        return replace(
            value,
            **{
                name: getattr(value, name).detach() for name in ("x", "y", "x_squared", "y_squared")
            },
        )
    if isinstance(value, (list, tuple)):
        return type(value)(_detach(item) for item in value)
    return value


def solve(
    cost,
    a=None,
    b=None,
    *,
    reg=0.1,
    tol=1e-4,
    max_iter=1000,
    check_every=10,
    iterations=None,
    output="potentials",
    grad=None,
    specialization=None,
    diagnostics=False,
    history_policy="checkpoint",
    history_budget_bytes=None,
    geometry_execution="auto",
    geometry_cache_budget_bytes=0,
    autotune=None,
    initial_potentials=None,
    relaxation=1.0,
    backward_steps=None,
    validate=True,
):
    """Solve balanced entropic OT with automatic kernel selection.

    grad=None preserves input autograd intent. 'detach' explicitly disables it;
    'unroll' uses the actual finite update map. Geometry also supports
    adaptive unroll conditioned on forward stopping decisions.
    ``grad='implicit'`` instead differentiates a converged geometry transport
    using a matrix-free, gauge-projected linear solve. It requires adaptive
    stopping, positive marginals and transport-based losses. Raw dual losses,
    nonconvergence and failed linear solves raise errors. It is first-order
    only and may be slower than full-history unroll on easy problems.
    ``grad='truncated', backward_steps=T, iterations=K`` keeps the same K-step
    forward but reverses only its last T updates. This explicitly approximates
    the full gradient; full history retains only the tail needed by backward.
    A sequence of geometry jobs uses shape grouping by default. Explicit
    ``specialization='padded'`` packs different supports for inference only;
    padding is excluded from the first update and results retain input order.
    ``specialization='ragged'`` instead packs only real supports and compacts
    tile descriptors at adaptive checks. Both layouts support inference only.
    reg>0; tol is max(row L1, column L1).
    ``validate=False`` skips the device-side value checks of dense inputs
    (finite cost, nonnegative marginals with equal mass, positive reg) and
    their host synchronization, so fixed-iteration dense solves can run
    inside training loops and CUDA graphs. Invalid values are then undefined.
    Explicit outputs and result consumers use the Boltzmann entropy convention
    sum(P*C)+reg*sum(P*(log(P)-1)), not POT's entropy scalar convention.

    ``history_policy`` and ``geometry_execution`` apply only to squared-Euclidean
    geometry inputs. History policy affects saved state only when gradients are
    requested. It is ``"checkpoint"`` by default and may
    be ``"full"`` or ``"budgeted"``; the latter requires a nonnegative
    ``history_budget_bytes`` value. In ``"budgeted"`` mode this is an admission
    budget for full-history admission. If it does not fit, baseline checkpoint
    replay is used. It is not a hard cap on checkpoint storage or total VRAM.
    ``autotune=False`` disables all runtime parameter searches in the native
    backend and selects compute-capability presets. None (default) enables
    tuning for new inputs or inherits a PreparedGeometry setting. This policy
    persists through backward and lazy output operations. JIT compilation still
    occurs. Dense kernels without a search keep their existing parameters.
    ``geometry_execution="auto"`` (default) admits an inference dot cache under
    the explicit ``geometry_cache_budget_bytes`` budget (default zero).
    Set a positive budget only for workloads where paired timings show a gain;
    no unmeasured dimension threshold enables it. Updates, marginal checks,
    and outputs reuse the cache. ``"streaming"`` explicitly
    skips execution calibration; ``"autotune"`` measures execution candidates.
    Adaptive D<=4 supports with N,M<=512 also compare whole resident solves.
    Autotuning measures candidate intervals and consumer channel tiles for the current CUDA GPU and layout,
    then caches the choice. Its first call has tuning cost; it is CUDA-only and
    available for inference, not training. With tuning enabled and no dot cache,
    default auto also selects whole adaptive active execution for D<=4 and
    64<max(N,M)<=512; the indexed executor remains a measured candidate.

    ``geometry_execution="separable"`` explicitly selects a fused Cartesian
    grid solve. Supply ``SquaredEuclideanGeometry(..., grid_shapes=((nx, ny),
    (mx, my)))`` with axis1 varying fastest. Each axis has at most 16 points;
    coordinates may be nonuniform and histograms need not factor. This route
    supports fixed/adaptive inference and the existing result consumers.

    ``initial_potentials=(f,g)`` and ``relaxation`` select an explicit adaptive
    inference algorithm for D<=4 geometry with N,M<=512. Warm states are copied,
    never overwritten. 0<relaxation<2; one is ordinary Sinkhorn. These options
    change the trajectory; convergence is still independently verified and
    is not guaranteed before max_iter. Their resident configuration is timed
    on the current GPU. They are not finite-unroll training options.
    """
    if grad not in (None, "detach", "unroll", "implicit", "truncated"):
        raise ValueError("grad must be None, 'detach', 'unroll', 'implicit', or 'truncated'")
    if (grad == "truncated") != (backward_steps is not None):
        raise ValueError("grad='truncated' and backward_steps must be specified together")
    if grad == "implicit" and iterations is not None:
        raise ValueError("implicit differentiation requires a converged adaptive solve")
    if grad == "unroll":
        geometry = isinstance(cost, SquaredEuclideanGeometry) or hasattr(cost, "x_squared")
        geometry = geometry or (isinstance(cost, (tuple, list)) and bool(cost)
                                and all(isinstance(c, SquaredEuclideanGeometry) for c in cost))
        if iterations is None and not geometry:
            raise ValueError("grad='unroll' requires fixed iterations")
    if grad == "detach":
        cost, a, b, reg = (_detach(value) for value in (cost, a, b, reg))
        initial_potentials = _detach(initial_potentials)
    return solve_batch(
        cost,
        a,
        b,
        reg,
        iterations=iterations,
        tolerance=tol,
        max_iterations=max_iter,
        check_every=check_every,
        output=output,
        completion="active" if iterations is None else "static",
        specialization=specialization,
        diagnostics=diagnostics,
        history_policy=history_policy,
        history_budget_bytes=history_budget_bytes,
        geometry_execution=geometry_execution, geometry_cache_budget_bytes=geometry_cache_budget_bytes,
        autotune=autotune,
        initial_potentials=initial_potentials, relaxation=relaxation,
        geometry_gradient="implicit" if grad == "implicit" else "unroll",
        backward_steps=backward_steps,
        validate=validate,
    )


def prepare_geometry_solve(cost, a=None, b=None, *, reg=0.1, iterations=16, tol=1e-4,
                           max_iter=1000, check_every=10, autotune=None):
    """Prepare a CUDA graph for repeated inference on fixed geometry.

    The returned plan's ``solve(a=None, b=None, reg=None)`` can change marginals
    and regularization. Omitted values restore construction inputs. Results own
    their output state; later replays do not change earlier results. Coordinates
    are owned by the plan and stay fixed. Construction/tuning/capture is a cold
    cost intended to be amortized over many calls. Use each plan sequentially.
    With iterations=None, a native CUDA WHILE graph recomputes stopping on
    each call; install the conditional-graph extra (CUDA >=12.6, Torch >=2.9).
    This explicit route uses a full grid and masked commits, not compaction.
    CUDA only; TPU and autograd are unsupported by this execution plan.
    """
    if iterations is None:
        from ._geometry_conditional import GeometryConditionalSolvePlan

        return GeometryConditionalSolvePlan(cost, a, b, reg=reg, tol=tol,
                                             max_iter=max_iter, check_every=check_every, autotune=autotune)
    from ._geometry_graph import GeometrySolvePlan

    return GeometrySolvePlan(cost, a, b, reg=reg, iterations=iterations, tol=tol, autotune=autotune)


def prepare_geometry_training(cost, a=None, b=None, *, reg=0.1, iterations=16,
                              history_policy="full", tol=1e-4, max_iter=1000, check_every=10, autotune=None):
    """Prepare fixed-shape CUDA training with standard result consumers.

    Call plan(x, y, a=None, b=None, reg=None) with changing coordinates and
    marginals. Full histories or checkpoints own each call's derivative state.
    Construction includes tuning/capture; each plan is used sequentially.
    With ``iterations=None``, forward stopping is recomputed on every call.
    A repeated actual backward schedule is captured on its second occurrence;
    changing schedules use eager reverse. Capture is amortized only by reuse.
    """
    from ._geometry_graph import GeometryAdaptiveTrainingPlan, GeometryTrainingPlan

    if iterations is None:
        return GeometryAdaptiveTrainingPlan(cost, a, b, reg=reg, tol=tol,
                                             max_iter=max_iter, check_every=check_every,
                                             history_policy=history_policy, autotune=autotune)
    return GeometryTrainingPlan(cost, a, b, reg=reg, iterations=iterations,
                                history_policy=history_policy, tol=tol, autotune=autotune)


def transport_cost_jvp(cost, x_tangent, y_tangent, a=None, b=None, *, reg=0.1,
                       a_tangent=None, b_tangent=None, reg_tangent=None, iterations=16, autotune=None):
    """Return finite-K transport cost [B] and directional derivatives [B,P].

    Squared-Euclidean coordinates must be batched [B,N/M,D], D<=3. Coordinate
    directions append P (1..7) to those shapes; optional marginal/regularization
    directions have shapes [B,N/M,P] and [B,P]. Marginals are strictly positive.
    This forward-mode CUDA path retains no iteration history or full C/P matrix.
    It computes explicit directions, not full coordinate gradients, an implicit
    derivative, or a higher-order autograd graph. TPU is unsupported.
    """
    if not isinstance(cost, SquaredEuclideanGeometry):
        raise ValueError("transport_cost_jvp requires SquaredEuclideanGeometry")
    from ._geometry_jvp_triton import geometry_transport_jvp
    from .batch import _prepare_dense_epsilon, _prepare_dense_marginal

    x, y = cost.x, cost.y
    if x.ndim != 3 or y.ndim != 3:
        raise ValueError("JVP coordinates must have shape [B,N/M,D]")
    a = _prepare_dense_marginal(a, x.shape[0], x.shape[1], x.device, torch.float32, "a")
    b = _prepare_dense_marginal(b, x.shape[0], y.shape[1], x.device, torch.float32, "b")
    eps = _prepare_dense_epsilon(reg, x.shape[0], x.device, torch.float32)
    return geometry_transport_jvp(x, y, a, b, eps, x_tangent, y_tangent,
                                  ta=a_tangent, tb=b_tangent, te=reg_tangent,
                                  iterations=iterations, autotune=autotune)


@dataclass(frozen=True)
class DrainSinkhornConfig:
    """Reusable solve options.

    ``history_policy``, ``history_budget_bytes``, and ``geometry_execution``
    apply only to squared-Euclidean geometry inputs. History policy affects
    saved state only when gradients are requested. In ``"budgeted"`` mode,
    ``history_budget_bytes`` gates allocation of the full-history payload; when
    it does not fit, baseline checkpoint replay is used. The budget does not cap
    checkpoint storage or total VRAM. ``geometry_execution="autotune"`` measures intervals and consumer tiles on the
    current CUDA GPU and layout, caches the choice, and adds cold-call tuning
    cost; it is CUDA-only and inference-only.
    """

    reg: float = 0.1
    tol: float = 1e-4
    max_iter: int = 1000
    check_every: int = 10
    iterations: int | None = None
    output: str = "potentials"
    grad: str | None = None
    specialization: str | None = None
    diagnostics: bool = False
    history_policy: str = "checkpoint"
    history_budget_bytes: int | None = None
    geometry_execution: str = "auto"
    geometry_cache_budget_bytes: int = 0
    autotune: bool | None = None
    relaxation: float = 1.0
    backward_steps: int | None = None


class DrainSinkhorn:
    """Reusable configuration for solve; owns no alternative execution loop."""

    def __init__(self, config: DrainSinkhornConfig | None = None):
        self.config = config if config is not None else DrainSinkhornConfig()

    def solve(self, cost, a=None, b=None, *, initial_potentials=None):
        return solve(cost, a, b, initial_potentials=initial_potentials, **asdict(self.config))

    def prepare(self, cost, a=None, b=None):
        """Prepare repeated geometry inference or finite-unroll training."""
        c = self.config
        if c.geometry_cache_budget_bytes != 0:
            raise ValueError("captured plans do not support geometry dot caches")
        if c.relaxation != 1.0:
            raise ValueError("captured fixed-K plans do not support relaxation")
        if c.backward_steps is not None:
            raise ValueError("captured plans do not support truncated reverse")
        if (c.grad == "unroll" and c.output == "potentials"
                and not c.diagnostics and c.specialization is None
                and c.history_policy in ("checkpoint", "full")
                and c.history_budget_bytes is None and c.geometry_execution in ("auto", "streaming")):
            return prepare_geometry_training(cost, a, b, reg=c.reg, iterations=c.iterations,
                                              history_policy=c.history_policy, tol=c.tol,
                                              max_iter=c.max_iter, check_every=c.check_every, autotune=c.autotune)
        if (c.grad not in (None, "detach") or c.output != "potentials"
                or c.diagnostics or c.specialization is not None
                or c.history_policy != "checkpoint" or c.history_budget_bytes is not None
                or c.geometry_execution not in ("auto", "streaming")):
            raise ValueError("prepare requires inference, potentials output, and default execution/history options")
        if c.grad == "detach":
            cost, a, b = (_detach(v) for v in (cost, a, b))
        return prepare_geometry_solve(cost, a, b, reg=_detach(c.reg) if c.grad == "detach" else c.reg,
                                      iterations=c.iterations, tol=c.tol,
                                      max_iter=c.max_iter, check_every=c.check_every, autotune=c.autotune)

    __call__ = solve
