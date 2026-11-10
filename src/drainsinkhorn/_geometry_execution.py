"""Device-local selection of inference intervals and whole resident solves.

Interval candidates change execution topology under the existing controller.
Whole resident candidates own verification and retirement inside each CTA;
warm/relaxed algorithms are used only when explicitly requested. Automatic and
explicit execution calibration is a cold cost; decisions are reused
within this process on the same device, layout, width and interval length.
"""

import statistics
import time

import torch

from ._kernel_config import preset_for_device
from ._geometry_triton import (
    geometry_lse_update_prepared,
    geometry_resident_steps_prepared,
)


_INTERVAL_CHOICES = {}
_ADAPTIVE_CHOICES = {}


def _adaptive_candidate_assessment(reference, result, tolerance):
    """Audit a calibrated arm by its two-sided stopping contract.

    Potentials may differ by a gauge offset or reduction order even when the
    two independently verified iterates have the same stopping status. Their
    differences remain diagnostic data, not admission conditions.
    """
    reasons = []
    details = result.execution_details or {}
    if details.get("spills", 0):
        reasons.append("spills")
    if not torch.equal(result.converged, reference.converged):
        reasons.append("converged_mismatch")
    for side in ("row_residual", "column_residual"):
        if not bool(torch.isfinite(getattr(result, side)).all()):
            reasons.append(f"{side}_nonfinite")
    verified = torch.maximum(result.row_residual, result.column_residual) <= tolerance
    if not torch.equal(result.converged, verified):
        reasons.append("two_sided_verification_mismatch")
    if bool(torch.isnan(result.f).any()) or bool(torch.isnan(result.g).any()):
        reasons.append("potential_nan")
    field_differences = {}
    for name in ("f", "g", "row_residual", "column_residual"):
        left, right = getattr(result, name), getattr(reference, name)
        field_differences[name] = {
            "allclose_to_reference": bool(torch.allclose(left, right, atol=3e-5, rtol=3e-4)),
            "max_abs_difference": float((left - right).abs().max().item()),
        }
    return {
        "accepted": not reasons, "rejection_reasons": reasons,
        "depths_match_reference": bool(torch.equal(
            result.iterations_per_problem, reference.iterations_per_problem)),
        "iterations_per_problem": result.iterations_per_problem.tolist(),
        "converged": result.converged.tolist(),
        "registers": details.get("registers"), "spills": details.get("spills"),
        "field_differences_from_reference": field_differences,
    }


def autotune_adaptive_geometry(p, a, b, eps, *, tolerance, max_iterations,
                               check_every, diagnostics=False,
                               initial_potentials=None, relaxation=1.0):
    """Compare whole adaptive solves on this device, including verifier costs.

    Unlike interval selection, a resident solve owns each job's stopping loop.
    Admission requires matching convergence and returned state on the calibration
    workload. Reduction order can change the first passing check; record that
    difference instead of silently rejecting a verified, numerically close solve.
    The independent two-sided verifier remains in every arm.
    """
    from .batch import _solve_prepared_geometry

    if not p.autotune:
        config = preset_for_device(p.x.device)
        return geometry_adaptive_resident(
            p, a, b, eps, tolerance=tolerance, max_iterations=max_iterations,
            check_every=check_every, diagnostics=diagnostics,
            initial_potentials=initial_potentials, relaxation=relaxation,
            tile=config.resident_tile, num_warps=config.resident_warps)
    props = torch.cuda.get_device_properties(p.x.device)
    target = (p.x.device.index, props.name, props.major, props.minor,
              props.multi_processor_count, preset_for_device(p.x.device).shared_per_block,
              torch.version.cuda)
    key = (target, p.batch, p.n, p.m, p.dimension, tuple(p.x.stride()), tuple(p.y.stride()),
           tolerance, max_iterations, check_every, initial_potentials is not None, relaxation)
    alternative = initial_potentials is not None or relaxation != 1.0

    def execute(choice, report=False):
        if choice is None:
            return _solve_prepared_geometry(
                p, a, b, eps, iterations=None, tolerance=tolerance,
                max_iterations=max_iterations, check_every=check_every,
                output="potentials", completion="active", diagnostics=report,
                geometry_execution="streaming",
            )
        workers, tile, warps = choice
        return geometry_adaptive_resident(
            p, a, b, eps, tolerance=tolerance, max_iterations=max_iterations,
            check_every=check_every, workers=workers, tile=tile, num_warps=warps,
            diagnostics=report, initial_potentials=initial_potentials, relaxation=relaxation,
        )

    cached = _ADAPTIVE_CHOICES.get(key)
    with torch.cuda.device(p.x.device):
        if cached is None:
            candidates = ([] if alternative else [None]) + [
                (None, tile, warps) for tile, warps in ((8, 4), (16, 4), (8, 8))]
            # CUDA already refills the grid as independent jobs finish. The
            # explicit atomic-queue ablation did not improve the matched grid
            # endpoint, so it is not a production calibration candidate.
            reference = execute(candidates[0])
            eligible = ([] if alternative and reference.execution_details["spills"] != 0
                        else [candidates[0]])
            assessments = {str(candidates[0]): _adaptive_candidate_assessment(
                reference, reference, tolerance)}
            depth_matches = {str(candidates[0]): True}
            for candidate in candidates[1:]:
                result = execute(candidate)
                assessment = _adaptive_candidate_assessment(reference, result, tolerance)
                assessments[str(candidate)] = assessment
                depth_matches[str(candidate)] = assessment["depths_match_reference"]
                if assessment["accepted"]:
                    eligible.append(candidate)
            if not eligible:
                raise RuntimeError("no spill-free resident configuration for the requested algorithm")
            samples = {choice: [] for choice in eligible}
            for repeat in range(6):
                for choice in eligible if repeat % 2 == 0 else eligible[::-1]:
                    torch.cuda.synchronize(p.x.device)
                    start = time.perf_counter()
                    execute(choice)
                    torch.cuda.synchronize(p.x.device)
                    samples[choice].append((time.perf_counter() - start) * 1000)
            winner = min(eligible, key=lambda choice: statistics.median(samples[choice]))
            cached = (winner, {str(choice): values for choice, values in samples.items()},
                      depth_matches, assessments)
            _ADAPTIVE_CHOICES[key] = cached
        choice, samples, depth_matches, assessments = cached
        result = execute(choice, diagnostics)
    from dataclasses import replace
    return replace(result, execution_details={
        "target": target, "choice": choice, "calibration_ms": samples,
        "calibration_depths_match_reference": depth_matches,
        "calibration_candidate_assessments": assessments,
        "kernel": result.execution_details,
    })


def geometry_adaptive_resident(prepared, a, b, eps, *, tolerance,
                               max_iterations, check_every, workers=None,
                               tile=8, num_warps=4, diagnostics=False,
                               initial_potentials=None, relaxation=1.0):
    """D<=4 inference with per-problem verification and optional finite refill.

    The caller supplies validated contiguous marginals and prepared geometry.
    ``workers=None`` delegates the pending job queue to CUDA block scheduling.
    A worker count tests an explicit queue on the same resident computation.
    Job-indexed output storage survives worker reuse, including capped jobs.
    """
    import triton
    from ._batch_types import BatchSolveResult
    from ._geometry_triton import _geometry_adaptive_resident_kernel

    p = prepared
    if not 1 <= p.dimension <= 4 or max(p.n, p.m) > 512:
        raise ValueError("adaptive resident geometry requires 1<=D<=4 and N,M<=512")
    if max_iterations < 1 or check_every < 1 or (workers is not None and workers < 1):
        raise ValueError("iterations, check interval and worker count must be positive")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (p.x, p.y, a, b, eps)):
        raise ValueError("adaptive resident geometry supports inference only")
    width = p.batch if workers is None else min(workers, p.batch)
    if not 0 < relaxation < 2:
        raise ValueError("relaxation must be strictly between zero and two")
    if initial_potentials is None:
        f, g = torch.empty_like(a), torch.empty_like(b)
    else:
        f, g = (t.clone().contiguous() for t in initial_potentials)
        if f.shape != a.shape or g.shape != b.shape or f.device != a.device or g.device != b.device:
            raise ValueError("initial potentials must match the prepared problem")
    row, col = torch.empty_like(eps), torch.empty_like(eps)
    depths = torch.empty(p.batch, device=p.x.device, dtype=torch.int64)
    counter = torch.zeros((), device=p.x.device, dtype=torch.int32) if workers is not None else None
    kernel = _geometry_adaptive_resident_kernel[(width,)](
        p.x, p.y, p.x_squared, p.y_squared, a, b, a.log(), b.log(), eps,
        f, g, row, col, depths, counter, p.n, p.m, p.batch,
        p.x.stride(0), p.y.stride(0), p.x_squared.stride(0), p.y_squared.stride(0),
        max_iterations, check_every, tolerance,
        triton.next_power_of_2(p.n), triton.next_power_of_2(p.m), tile,
        width, workers is not None, D=p.dimension, WARM=initial_potentials is not None, RELAX=relaxation,
        num_warps=num_warps, enable_fp_fusion=False,
    )
    residual = torch.maximum(row, col)
    if diagnostics:
        depth_values = depths.tolist()
        width_trace = tuple(sum(depth > step for depth in depth_values)
                            for step in range(0, max(depth_values), check_every))
    else:
        width_trace = ()
    return BatchSolveResult(
        f=f, g=g, output=(f, g), plan=None, transport_cost=None, regularized_value=None,
        iterations_per_problem=depths, converged=residual <= tolerance,
        residual=residual, row_residual=row, column_residual=col,
        active_width_trace=(width,) if diagnostics else (), logical_active_width_trace=width_trace,
        active_ids_trace=(tuple(range(p.batch)),) if diagnostics else (),
        backend="triton-geometry-resident-refill" if workers is not None else "triton-geometry-resident-adaptive",
        completion="active", output_kind="potentials", heterogeneous=False,
        host_synchronizations=0,
        execution_details={"workers": width, "refill": workers is not None,
                           "registers": kernel.n_regs, "spills": kernel.n_spills,
                           "shared_bytes": kernel.metadata.shared},
        _cost=p, _epsilon=eps,
    )


class GeometryExecutionPlan:
    """Own scratch for one solve; cache configurations, never live tensors."""

    def __init__(self, prepared):
        self.p = prepared
        self.transpose = prepared.swapped()
        self.device = prepared.x.device
        props = torch.cuda.get_device_properties(self.device)
        self.target = (
            self.device.index, props.name, props.major, props.minor,
            props.multi_processor_count, preset_for_device(self.device).shared_per_block,
            torch.version.cuda,
        )
        # Split uses four warps. Threads give an upper bound, not a promise of
        # occupancy: register/shared-memory costs are resolved by measurement.
        self.split_program_capacity = (props.multi_processor_count *
                                       props.max_threads_per_multi_processor // 128)
        self.workspace = None
        self.decisions = []

    def _candidates(self, width, steps):
        p = self.p
        candidates = [("streaming", 1, 1)]
        if width > 1 and p.x.stride(0) == 0 and p.y.stride(0) == 0:
            candidates += [("shared", rhs, 1) for rhs in (2, 4)]
        row_programs = width * ((p.n + 31) // 32)
        col_programs = width * ((p.m + 31) // 32)
        # Resource-based eligibility only; measured interval time chooses the
        # winner. Bound the split so each partition still has multiple tiles.
        fparts = [s for s in (2, 4, 8)
                  if row_programs < self.split_program_capacity and p.m >= 256 * s]
        gparts = [s for s in (2, 4, 8)
                  if col_programs < self.split_program_capacity and p.n >= 256 * s]
        for s in sorted(set(fparts + gparts)):
            candidates.append(("streaming", s if s in fparts else 1,
                               s if s in gparts else 1))
        if 1 <= p.dimension <= 4 and max(p.n, p.m) <= 512 and steps > 1:
            candidates += [("resident", tile, warps)
                           for tile in (8, 16) for warps in (4, 8)]
        return candidates

    def _reserve(self, candidates, width):
        required = max((width * max(c[1] * self.p.n if c[1] > 1 else 0,
                                    c[2] * self.p.m if c[2] > 1 else 0)
                        for c in candidates if c[0] == "streaming"), default=0)
        if not required:
            self.workspace = None
        elif self.workspace is None or self.workspace.numel() < required:
            self.workspace = torch.empty(required, device=self.device, dtype=torch.float32)

    def _run(self, choice, f, g, loga, logb, eps, ids, steps, first_f_ready):
        kind, left, right = choice
        if kind == "resident":
            return geometry_resident_steps_prepared(
                self.p, f, g, loga, logb, eps, steps, ids,
                _tile=left, _num_warps=right, _first_f_ready=first_f_ready,
            )
        shared_rhs = left if kind == "shared" else 1
        for step in range(steps):
            if step or not first_f_ready:
                geometry_lse_update_prepared(
                    self.p, g, loga, eps, f, ids,
                    _split_parts=left if kind == "streaming" else 1,
                    _split_workspace=self.workspace, _shared_rhs=shared_rhs,
                )
            geometry_lse_update_prepared(
                self.transpose, f, logb, eps, g, ids,
                _split_parts=right if kind == "streaming" else 1,
                _split_workspace=self.workspace, _shared_rhs=shared_rhs,
            )

    def run(self, f, g, loga, logb, eps, ids, steps, first_f_ready=False):
        """Execute exactly ``steps`` rounds, starting from a committed state."""
        p = self.p
        key = (self.target, p.n, p.m, p.dimension, tuple(p.x.stride()),
               tuple(p.y.stride()), ids.numel(), steps, first_f_ready)
        cached = _INTERVAL_CHOICES.get(key)
        with torch.cuda.device(self.device):
            if cached is None:
                candidates = self._candidates(ids.numel(), steps)
                if len(candidates) == 1:
                    choice = candidates[0]
                    _INTERVAL_CHOICES[key] = (choice, {})
                    self._run(choice, f, g, loga, logb, eps, ids, steps, first_f_ready)
                    self.decisions.append({"device": self.target, "active": ids.numel(),
                                           "steps": steps, "first_f_ready": first_f_ready,
                                           "choice": choice, "calibration_ms": {}})
                    return
                self._reserve(candidates, ids.numel())
                # These copies are owned by calibration. Never mutate accepted
                # solver state while comparing candidates.
                trial_f, trial_g = f.clone(), g.clone()
                original_f, original_g = f.clone(), g.clone()
                reference = None
                eligible = []
                for candidate in candidates:
                    trial_f.copy_(original_f)
                    trial_g.copy_(original_g)
                    kernel = self._run(candidate, trial_f, trial_g, loga, logb,
                                       eps, ids, steps, first_f_ready)
                    if reference is None:
                        reference = (trial_f.index_select(0, ids).clone(),
                                     trial_g.index_select(0, ids).clone())
                    # Screen numerical drift on the calibration input. This is
                    # not a universal bound on plan/consumer error or stopping
                    # depth after changing FP32 association. The independent
                    # verifier still owns release at the original check points.
                    matches = all(torch.allclose(t.index_select(0, ids), r,
                                                  atol=2e-5, rtol=2e-5)
                                  for t, r in zip((trial_f, trial_g), reference))
                    if matches and (kernel is None or kernel.n_spills == 0):
                        eligible.append(candidate)
                samples = {c: [] for c in eligible}
                # Alternating order limits drift bias. Initialization and first
                # compilation are calibration costs, not timed interval work.
                for repeat in range(6):
                    for candidate in (eligible if repeat % 2 == 0 else eligible[::-1]):
                        trial_f.copy_(original_f)
                        trial_g.copy_(original_g)
                        torch.cuda.synchronize(self.device)
                        start = time.perf_counter()
                        self._run(candidate, trial_f, trial_g, loga, logb,
                                  eps, ids, steps, first_f_ready)
                        torch.cuda.synchronize(self.device)
                        samples[candidate].append((time.perf_counter() - start) * 1000)
                winner = min(eligible, key=lambda c: statistics.median(samples[c]))
                cached = (winner, {str(c): samples[c] for c in eligible})
                _INTERVAL_CHOICES[key] = cached
            choice, timings = cached
            self._reserve([choice], ids.numel())
            self._run(choice, f, g, loga, logb, eps, ids, steps, first_f_ready)
        self.decisions.append({"device": self.target, "active": ids.numel(),
                               "steps": steps, "first_f_ready": first_f_ready,
                               "choice": choice, "calibration_ms": timings})
