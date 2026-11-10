from unittest.mock import patch

import pytest
import torch

triton = pytest.importorskip("triton")
from drainsinkhorn._geometry_triton import (
    geometry_lse_update,
    geometry_lse_update_prepared,
    geometry_marginal_prepared,
    prepare_geometry,
)
from drainsinkhorn.batch import _geometry_residuals, _geometry_row_screen
from drainsinkhorn import (
    SquaredEuclideanGeometry,
    apply_geometry_transport,
    solve_batch,
)


pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
]


def _reference(
    x: torch.Tensor,
    y: torch.Tensor,
    other: torch.Tensor,
    log_marginal: torch.Tensor,
    epsilon: torch.Tensor,
) -> torch.Tensor:
    x64 = x.double()
    y64 = y.double()
    cost = (x64[:, :, None, :] - y64[:, None, :, :]).square().sum(dim=-1)
    scores = (other.double()[:, None, :] - cost) / epsilon.double()[:, None, None]
    return epsilon.double()[:, None] * (
        log_marginal.double() - torch.logsumexp(scores, dim=-1)
    )


@pytest.mark.parametrize(
    ("batch", "n", "m", "dimension"),
    [(1, 17, 23, 3), (8, 65, 65, 32), (64, 128, 96, 64), (1, 129, 257, 3)],
)
@pytest.mark.parametrize("epsilon_values", [(0.1, 0.5)])
def test_geometry_lse_update_matches_double_reference(
    batch: int, n: int, m: int, dimension: int, epsilon_values: tuple[float, float]
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(0)
    x = torch.randn(batch, n, dimension, device=device, dtype=torch.float32)
    y = torch.randn(batch, m, dimension, device=device, dtype=torch.float32)
    other = torch.randn(batch, m, device=device, dtype=torch.float32)
    log_marginal = torch.randn(batch, n, device=device, dtype=torch.float32)
    epsilon = torch.tensor(
        [epsilon_values[index % len(epsilon_values)] for index in range(batch)],
        device=device,
        dtype=torch.float32,
    )
    out = torch.empty(batch, n, device=device, dtype=torch.float32)

    observed = geometry_lse_update(x, y, other, log_marginal, epsilon, out)
    expected = _reference(x, y, other, log_marginal, epsilon)

    assert observed is out
    torch.testing.assert_close(observed.double(), expected, atol=3e-4, rtol=3e-4)


def test_active_ids_use_original_slots_and_preserve_inactive_output() -> None:
    device = torch.device("cuda")
    torch.manual_seed(1)
    batch, n, m, dimension = 8, 17, 23, 32
    x = torch.randn(batch, n, dimension, device=device)
    y = torch.randn(batch, m, dimension, device=device)
    other = torch.randn(batch, m, device=device)
    log_marginal = torch.randn(batch, n, device=device)
    epsilon = torch.full((batch,), 0.5, device=device)
    sentinel = torch.full((batch, n), 37.0, device=device)
    active_ids = torch.tensor([6, 1, 7], device=device, dtype=torch.int64)

    observed = geometry_lse_update(
        x, y, other, log_marginal, epsilon, sentinel, active_ids=active_ids
    )
    expected = _reference(x, y, other, log_marginal, epsilon)

    inactive = torch.ones(batch, dtype=torch.bool, device=device)
    inactive[active_ids] = False
    assert torch.equal(observed[inactive], torch.full_like(observed[inactive], 37.0))
    torch.testing.assert_close(
        observed[active_ids].double(), expected[active_ids], atol=3e-4, rtol=3e-4
    )


def test_empty_active_ids_leave_output_untouched() -> None:
    device = torch.device("cuda")
    x = torch.randn(2, 17, 3, device=device)
    y = torch.randn(2, 23, 3, device=device)
    other = torch.randn(2, 23, device=device)
    log_marginal = torch.randn(2, 17, device=device)
    epsilon = torch.full((2,), 0.1, device=device)
    out = torch.full((2, 17), -11.0, device=device)
    active_ids = torch.empty(0, device=device, dtype=torch.int64)

    assert geometry_lse_update(
        x, y, other, log_marginal, epsilon, out, active_ids=active_ids
    ) is out
    assert torch.equal(out, torch.full_like(out, -11.0))


def test_common_coordinate_offset_does_not_destroy_squared_distance() -> None:
    device = torch.device("cuda")
    torch.manual_seed(9)
    x = (10000.0 + torch.randn(1, 17, 3, device=device)).float()
    y = (10000.0 + torch.randn(1, 23, 3, device=device)).float()
    other = torch.randn(1, 23, device=device)
    log_marginal = torch.randn(1, 17, device=device)
    epsilon = torch.tensor([0.1], device=device)
    out = torch.empty(1, 17, device=device)

    geometry_lse_update(x, y, other, log_marginal, epsilon, out)
    expected = _reference(x, y, other, log_marginal, epsilon)

    torch.testing.assert_close(out.double(), expected, atol=3e-4, rtol=3e-4)


def test_prepared_storage_reused_across_two_active_half_steps() -> None:
    device = torch.device("cuda")
    torch.manual_seed(12)
    batch, n, m, dimension = 8, 129, 257, 32
    x = torch.randn(batch, n, dimension, device=device)
    y = torch.randn(batch, m, dimension, device=device)
    prepared = prepare_geometry(x, y)
    prepared_ptrs = (
        prepared.x.data_ptr(),
        prepared.y.data_ptr(),
        prepared.x_squared.data_ptr(),
        prepared.y_squared.data_ptr(),
    )
    active_ids = torch.tensor([6, 1, 7], device=device, dtype=torch.int64)

    other_1 = torch.randn(batch, m, device=device)
    log_marginal_1 = torch.randn(batch, n, device=device)
    epsilon_1 = torch.tensor([0.1, 0.5] * 4, device=device)
    out_1 = torch.full((batch, n), 19.0, device=device)
    geometry_lse_update_prepared(
        prepared, other_1, log_marginal_1, epsilon_1, out_1, active_ids
    )

    other_2 = torch.randn(batch, m, device=device)
    log_marginal_2 = torch.randn(batch, n, device=device)
    epsilon_2 = torch.tensor([0.5, 0.1] * 4, device=device)
    out_2 = torch.full((batch, n), 23.0, device=device)
    geometry_lse_update_prepared(
        prepared, other_2, log_marginal_2, epsilon_2, out_2, active_ids
    )

    assert (
        prepared.x.data_ptr(),
        prepared.y.data_ptr(),
        prepared.x_squared.data_ptr(),
        prepared.y_squared.data_ptr(),
    ) == prepared_ptrs
    expected_1 = _reference(x, y, other_1, log_marginal_1, epsilon_1)
    expected_2 = _reference(x, y, other_2, log_marginal_2, epsilon_2)
    inactive = torch.ones(batch, dtype=torch.bool, device=device)
    inactive[active_ids] = False
    torch.testing.assert_close(
        out_1[active_ids].double(), expected_1[active_ids], atol=3e-4, rtol=3e-4
    )
    torch.testing.assert_close(
        out_2[active_ids].double(), expected_2[active_ids], atol=3e-4, rtol=3e-4
    )
    assert torch.equal(out_1[inactive], torch.full_like(out_1[inactive], 19.0))
    assert torch.equal(out_2[inactive], torch.full_like(out_2[inactive], 23.0))


@pytest.mark.parametrize("n,m,dimension,near_solution", [(17, 23, 15, False), (65, 97, 37, True)])
def test_scalar_marginals_and_row_screen_match_independent_double_plan(
    n: int, m: int, dimension: int, near_solution: bool
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(13)
    batch = 3
    scale = 0.05 if near_solution else 1.0
    x = scale * torch.randn(batch, n, dimension, device=device)
    y = scale * torch.randn(batch, m, dimension, device=device)
    prepared = prepare_geometry(x, y)
    a = torch.rand(batch, n, device=device) + 0.1
    masses = torch.tensor([2.0, 0.7, 1.3], device=device)
    a = masses[:, None] * a / a.sum(dim=1, keepdim=True)
    b = torch.rand(batch, m, device=device) + 0.1
    b = masses[:, None] * b / b.sum(dim=1, keepdim=True)
    epsilon = torch.tensor([0.1, 0.5, 0.2], device=device)
    f = torch.randn(batch, n, device=device)
    g = torch.randn(batch, m, device=device)
    if near_solution:
        solved = solve_batch(prepared, a, b, epsilon, iterations=20)
        # A small perturbation tests cancellation near a convergence threshold,
        # rather than only comparing large errors far from a solution.
        f, g = solved.f + 1e-5, solved.g
    active_ids = torch.tensor([2, 0], device=device, dtype=torch.long)

    row_mass = torch.full((batch, n), -3.0, device=device)
    column_mass = torch.full((batch, m), -5.0, device=device)
    geometry_marginal_prepared(prepared, f, g, epsilon, row_mass, active_ids)
    geometry_marginal_prepared(
        prepared.swapped(), g, f, epsilon, column_mass, active_ids
    )
    balanced_f = torch.empty_like(f)
    screen = _geometry_row_screen(
        prepared,
        f,
        g,
        a,
        a.log(),
        epsilon,
        balanced_f,
        active_ids,
    )

    cost = (
        prepared.x.double()[:, :, None, :] - prepared.y.double()[:, None, :, :]
    ).square().sum(dim=-1)
    plan = torch.exp(
        (
            f.double()[:, :, None]
            + g.double()[:, None, :]
            - cost
        )
        / epsilon.double()[:, None, None]
    )
    row_ref = plan.sum(dim=2)
    column_ref = plan.sum(dim=1)
    row_error_ref = (row_ref - a.double()).abs().sum(dim=1)
    with patch(
        "drainsinkhorn._geometry_consumer_triton.apply_geometry_transport",
        side_effect=AssertionError("scalar verifier must not call P@V"),
    ):
        row_error, column_error, residual = _geometry_residuals(
            prepared, f, g, a, b, epsilon, active_ids
        )

    inactive = torch.ones(batch, dtype=torch.bool, device=device)
    inactive[active_ids] = False
    torch.testing.assert_close(
        row_mass[active_ids].double(), row_ref[active_ids], atol=3e-4, rtol=3e-4
    )
    torch.testing.assert_close(
        column_mass[active_ids].double(),
        column_ref[active_ids],
        atol=3e-4,
        rtol=3e-4,
    )
    torch.testing.assert_close(
        screen.double(), row_error_ref[active_ids],
        atol=3e-6 if near_solution else 3e-4, rtol=3e-4
    )
    torch.testing.assert_close(
        row_error[active_ids].double(),
        row_error_ref[active_ids],
        atol=3e-4,
        rtol=3e-4,
    )
    torch.testing.assert_close(
        column_error[active_ids].double(),
        (column_ref - b.double()).abs().sum(dim=1)[active_ids],
        atol=3e-4,
        rtol=3e-4,
    )
    torch.testing.assert_close(
        residual[active_ids].double(),
        torch.maximum(row_error_ref, (column_ref - b.double()).abs().sum(dim=1))[active_ids],
        atol=3e-4,
        rtol=3e-4,
    )
    assert torch.equal(row_mass[inactive], torch.full_like(row_mass[inactive], -3.0))
    assert torch.equal(column_mass[inactive], torch.full_like(column_mass[inactive], -5.0))


def test_geometry_entry_contract_rejects_unequal_mass_empty_support_and_nonfinite_prepare() -> None:
    device = torch.device("cuda")
    x = torch.randn(1, 17, 3, device=device)
    y = torch.randn(1, 23, 3, device=device)
    a = torch.full((1, 17), 1.0 / 17, device=device)
    b = torch.full((1, 23), 2.0 / 23, device=device)
    with pytest.raises(ValueError, match="equal source and target mass"):
        solve_batch(SquaredEuclideanGeometry(x, y), a, b, epsilon=0.3, iterations=1)

    with pytest.raises(ValueError, match="support"):
        solve_batch(
            SquaredEuclideanGeometry(torch.empty(1, 0, 3, device=device), y),
            epsilon=0.3,
            iterations=1,
        )

    nonfinite = x.clone()
    nonfinite[0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        prepare_geometry(nonfinite, y)


def test_geometry_static_reports_true_final_state_residuals() -> None:
    device = torch.device("cuda")
    torch.manual_seed(17)
    batch, n, m, dimension = 2, 17, 23, 3
    x = torch.randn(batch, n, dimension, device=device)
    y = torch.randn(batch, m, dimension, device=device)
    a = torch.rand(batch, n, device=device) + 0.1
    b = torch.rand(batch, m, device=device) + 0.1
    masses = torch.tensor([1.3, 0.8], device=device)
    a = masses[:, None] * a / a.sum(dim=1, keepdim=True)
    b = masses[:, None] * b / b.sum(dim=1, keepdim=True)
    epsilon = torch.tensor([0.1, 0.5], device=device)
    tolerance = 1e-4
    result = solve_batch(
        SquaredEuclideanGeometry(x, y),
        a,
        b,
        epsilon,
        tolerance=tolerance,
        max_iterations=2,
        check_every=1,
        completion="static",
    )
    cost = (
        x.double()[:, :, None, :] - y.double()[:, None, :, :]
    ).square().sum(dim=-1)
    plan = torch.exp(
        (
            result.f.double()[:, :, None]
            + result.g.double()[:, None, :]
            - cost
        )
        / epsilon.double()[:, None, None]
    )
    row = (plan.sum(dim=2) - a.double()).abs().sum(dim=1)
    column = (plan.sum(dim=1) - b.double()).abs().sum(dim=1)
    residual = torch.maximum(row, column)
    torch.testing.assert_close(result.row_residual.double(), row, atol=3e-4, rtol=3e-4)
    torch.testing.assert_close(
        result.column_residual.double(), column, atol=3e-4, rtol=3e-4
    )
    torch.testing.assert_close(result.residual.double(), residual, atol=3e-4, rtol=3e-4)
    assert torch.equal(result.converged, residual <= tolerance)


def test_geometry_screen_negative_does_not_call_release_verifier() -> None:
    device = torch.device("cuda")
    torch.manual_seed(14)
    x = torch.randn(2, 65, 3, device=device)
    y = torch.randn(2, 71, 3, device=device)
    a = torch.full((2, 65), 2.0 / 65, device=device)
    b = torch.full((2, 71), 2.0 / 71, device=device)
    epsilon = torch.full((2,), 0.3, device=device)

    def negative_screen(*args, **kwargs):
        _geometry_row_screen(*args, **kwargs)
        candidate_ids = args[-1]
        return torch.full(
            (candidate_ids.numel(),), 1.0, device=candidate_ids.device
        )

    original_residuals = _geometry_residuals

    def final_only_residuals(*args, active_ids=None, **kwargs):
        base_args = args
        if active_ids is None and len(args) == 7:
            base_args = args[:6]
            active_ids = args[6]
        return original_residuals(*base_args, active_ids=active_ids, **kwargs)

    with (
        patch("drainsinkhorn.batch._geometry_row_screen", side_effect=negative_screen),
        patch("drainsinkhorn.batch._geometry_residuals", side_effect=final_only_residuals) as verifier,
    ):
        result = solve_batch(
            SquaredEuclideanGeometry(x, y),
            a,
            b,
            epsilon,
            tolerance=1e-8,
            max_iterations=1,
            check_every=1,
            completion="active",
            _route="geometry",  # indexed path; 65 points would otherwise go resident
        )
    assert result.active_ids_trace[-1] == (0, 1)
    assert verifier.call_count == 1  # Cap verification only, no release scan.
    assert torch.equal(result.iterations_per_problem, torch.ones(2, device=device, dtype=torch.long))


def test_geometry_failed_release_verification_continues_active_lanes() -> None:
    device = torch.device("cuda")
    torch.manual_seed(15)
    x = torch.randn(2, 65, 3, device=device)
    y = torch.randn(2, 71, 3, device=device)
    a = torch.full((2, 65), 2.0 / 65, device=device)
    b = torch.full((2, 71), 2.0 / 71, device=device)
    epsilon = torch.full((2,), 0.3, device=device)
    original_residuals = _geometry_residuals
    verifier_ids: list[torch.Tensor] = []

    def positive_screen(*args, **kwargs):
        _geometry_row_screen(*args, **kwargs)
        candidate_ids = args[-1]
        return torch.zeros(candidate_ids.numel(), device=candidate_ids.device)

    def failed_verifier(*args, active_ids=None, **kwargs):
        base_args = args
        if active_ids is None and len(args) == 7:
            base_args = args[:6]
            active_ids = args[6]
        if active_ids is None:
            return original_residuals(*base_args, active_ids=active_ids, **kwargs)
        verifier_ids.append(active_ids.detach().clone())
        size = base_args[3].shape[0]
        failed = torch.ones(size, device=active_ids.device)
        return failed, failed, failed

    with (
        patch("drainsinkhorn.batch._geometry_row_screen", side_effect=positive_screen),
        patch("drainsinkhorn.batch._geometry_residuals", side_effect=failed_verifier),
    ):
        result = solve_batch(
            SquaredEuclideanGeometry(x, y),
            a,
            b,
            epsilon,
            tolerance=1e-4,
            max_iterations=2,
            check_every=1,
            completion="active",
            _route="geometry",  # indexed path; 65 points would otherwise go resident
        )
    assert [ids.tolist() for ids in verifier_ids] == [[0, 1], [0, 1], [0, 1]]
    assert result.active_ids_trace[-1] == (0, 1)
    assert torch.equal(result.iterations_per_problem, torch.full((2,), 2, device=device, dtype=torch.long))


def test_geometry_fixed_k_skips_periodic_screen() -> None:
    device = torch.device("cuda")
    torch.manual_seed(16)
    x = torch.randn(1, 17, 3, device=device)
    y = torch.randn(1, 23, 3, device=device)
    with patch(
        "drainsinkhorn.batch._geometry_row_screen",
        side_effect=AssertionError("fixed K must not run periodic screen"),
    ):
        result = solve_batch(
            SquaredEuclideanGeometry(x, y),
            epsilon=0.3,
            iterations=2,
        )
    assert result.iterations_per_problem.item() == 2


@pytest.mark.parametrize("n,m", [(17, 23), (65, 71)])
@pytest.mark.parametrize("check_every", [1, 4])
def test_adaptive_fusion_preserves_retired_and_cap_iterates(n, m, check_every):
    """Independent fp64 recurrence catches stale ping-pong slots/extra cap half-steps."""
    torch.manual_seed(91)
    device = "cuda"
    scale = torch.tensor([0.01, 1.0, 0.03, 2.0], device=device)[:, None, None]
    x = scale * torch.randn(4, n, 3, device=device)
    y = scale * torch.randn(4, m, 3, device=device)
    a = torch.rand(4, n, device=device) + 0.1
    b = torch.rand(4, m, device=device) + 0.1
    a, b = a / a.sum(1, keepdim=True), b / b.sum(1, keepdim=True)
    eps, cap, tolerance = 0.3, 13, 1e-4
    result = solve_batch(
        SquaredEuclideanGeometry(x, y), a, b, eps,
        max_iterations=cap, check_every=check_every, tolerance=tolerance,
        completion="active", _route="auto" if n <= 64 else "geometry",
    )
    steps = result.iterations_per_problem
    assert (steps < cap).any() and (steps == cap).any()
    cost = (x.double()[:, :, None] - y.double()[:, None]).square().sum(-1)
    f, g = torch.zeros_like(a, dtype=torch.float64), torch.zeros_like(b, dtype=torch.float64)
    for step in range(1, cap + 1):
        next_f = eps * (a.double().log() - torch.logsumexp((g[:, None] - cost) / eps, dim=2))
        next_g = eps * (b.double().log() - torch.logsumexp((next_f[:, :, None] - cost) / eps, dim=1))
        f = torch.where((steps >= step)[:, None], next_f, f)
        g = torch.where((steps >= step)[:, None], next_g, g)
    torch.testing.assert_close(result.f.double(), f, atol=3e-4, rtol=3e-4)
    torch.testing.assert_close(result.g.double(), g, atol=3e-4, rtol=3e-4)
    plan = ((result.f.double()[:, :, None] + result.g.double()[:, None] - cost) / eps).exp()
    row = (plan.sum(2) - a.double()).abs().sum(1)
    col = (plan.sum(1) - b.double()).abs().sum(1)
    torch.testing.assert_close(result.row_residual.double(), row, atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(result.column_residual.double(), col, atol=3e-5, rtol=3e-4)
    if n <= 64:
        assert result.active_width_trace == (4,)
        assert result.host_synchronizations == 0
    else:
        assert (1, 3) in result.active_ids_trace


def test_public_geometry_solver_and_matrix_free_transport_match_reference() -> None:
    device = torch.device("cuda")
    torch.manual_seed(31)
    batch, n, m, dimension, steps = 2, 17, 23, 3, 5
    x = torch.randn(batch, n, dimension, device=device)
    y = torch.randn(batch, m, dimension, device=device)
    a = torch.rand(batch, n, device=device) + 0.1
    a = a / a.sum(dim=1, keepdim=True)
    b = torch.rand(batch, m, device=device) + 0.1
    b = b / b.sum(dim=1, keepdim=True)
    epsilon = torch.tensor([0.1, 0.5], device=device)

    result = solve_batch(
        SquaredEuclideanGeometry(x, y), a, b, epsilon, iterations=steps
    )
    expected_f, expected_g = torch.zeros_like(a), torch.zeros_like(b)
    x64, y64 = x.double(), y.double()
    cost = (x64[:, :, None, :] - y64[:, None, :, :]).square().sum(dim=-1)
    for _ in range(steps):
        expected_f = epsilon.double()[:, None] * (
            a.double().log()
            - torch.logsumexp(
                (expected_g[:, None, :] - cost) / epsilon.double()[:, None, None],
                dim=-1,
            )
        )
        expected_g = epsilon.double()[:, None] * (
            b.double().log()
            - torch.logsumexp(
                (expected_f[:, :, None] - cost) / epsilon.double()[:, None, None],
                dim=1,
            )
        )
    torch.testing.assert_close(result.f.double(), expected_f, atol=3e-4, rtol=3e-4)
    torch.testing.assert_close(result.g.double(), expected_g, atol=3e-4, rtol=3e-4)
    assert result.plan is None
    assert result.backend == "triton-geometry-non-autograd"

    plan = torch.exp(
        (
            result.f.double()[:, :, None]
            + result.g.double()[:, None, :]
            - cost
        )
        / epsilon.double()[:, None, None]
    )
    for channels in (1, 15, 37):
        values = torch.randn(batch, m, channels, device=device)
        observed = apply_geometry_transport(
            SquaredEuclideanGeometry(x, y), result.f, result.g, epsilon, values
        )
        expected_values = torch.einsum("bij,bjk->bik", plan, values.double())
        torch.testing.assert_close(
            observed.double(), expected_values, atol=3e-4, rtol=3e-4
        )


def test_public_matrix_free_transport_preserves_nonprefix_active_slots() -> None:
    device = torch.device("cuda")
    torch.manual_seed(32)
    batch, n, m, dimension = 8, 17, 23, 3
    x = torch.randn(batch, n, dimension, device=device)
    y = torch.randn(batch, m, dimension, device=device)
    f = torch.zeros(batch, n, device=device)
    g = torch.zeros(batch, m, device=device)
    epsilon = torch.full((batch,), 0.3, device=device)
    values = torch.randn(batch, m, 1, device=device)
    active_ids = torch.tensor([6, 1, 7], device=device, dtype=torch.long)

    observed = apply_geometry_transport(
        SquaredEuclideanGeometry(x, y),
        f,
        g,
        epsilon,
        values,
        active_ids=active_ids,
    )
    cost = (x.double()[:, :, None, :] - y.double()[:, None, :, :]).square().sum(-1)
    plan = torch.exp(-cost / epsilon.double()[:, None, None])
    expected = torch.einsum("bij,bjk->bik", plan, values.double())
    torch.testing.assert_close(
        observed[active_ids].double(), expected[active_ids], atol=3e-4, rtol=3e-4
    )
    inactive = torch.ones(batch, dtype=torch.bool, device=device)
    inactive[active_ids] = False
    assert torch.equal(observed[inactive], torch.zeros_like(observed[inactive]))


@pytest.mark.parametrize("shared_source", [False, True])
def test_prepared_geometry_is_reused_by_solver_and_consumer(shared_source: bool) -> None:
    device = torch.device("cuda")
    torch.manual_seed(33)
    batch = 3 if shared_source else 1
    x = torch.randn(1, 17, 3, device=device).expand(batch, -1, -1)
    y = torch.randn(batch, 23, 3, device=device)
    a = torch.full((batch, 17), 1 / 17, device=device)
    b = torch.full((batch, 23), 1 / 23, device=device)
    epsilon = torch.full((batch,), 0.3, device=device)
    prepared = prepare_geometry(x, y, shared_source=shared_source)
    prepared_ptrs = (prepared.x.data_ptr(), prepared.y.data_ptr())

    with patch(
        "drainsinkhorn._geometry_triton.prepare_geometry",
        side_effect=AssertionError("prepared input must not be prepared again"),
    ):
        result = solve_batch(prepared, a, b, epsilon, iterations=1)
        observed = apply_geometry_transport(
            prepared,
            result.f,
            result.g,
            epsilon,
            torch.ones_like(b),
        )

    assert (prepared.x.data_ptr(), prepared.y.data_ptr()) == prepared_ptrs
    assert torch.isfinite(observed).all()
    cost = (x.double()[:, :, None] - y.double()[:, None]).square().sum(-1)
    plan = torch.exp((result.f.double()[:, :, None] + result.g.double()[:, None] - cost) / 0.3)
    torch.testing.assert_close(observed.double(), plan.sum(2), atol=3e-5, rtol=3e-4)


@pytest.mark.parametrize("transpose", [False, True])
def test_shared_geometry_indexed_updates_and_marginals(transpose: bool) -> None:
    torch.manual_seed(78)
    batch, n, m, dimension = 3, 17, 23, 15
    x = (torch.randn(1, n, dimension, device="cuda") * 0.1 + 10000).expand(batch, -1, -1)
    y = torch.randn(batch, m, dimension, device="cuda") * 0.1 + 10000
    prepared = prepare_geometry(x, y, shared_source=True)
    assert prepared.x.stride(0) == prepared.x_squared.stride(0) == 0
    assert prepared.x.untyped_storage().nbytes() == n * dimension * 4
    assert prepared.x_squared.untyped_storage().nbytes() == n * 4
    if transpose:
        prepared, x, y = prepared.swapped(), y, x
        n, m = m, n
    epsilon = torch.tensor([0.1, 0.3, 0.5], device="cuda")
    other = torch.randn(batch, m, device="cuda") * 0.1
    log_marginal = torch.randn(batch, n, device="cuda") * 0.1
    ids = torch.tensor([2, 0], device="cuda")
    out = torch.full((batch, n), 19.0, device="cuda")
    geometry_lse_update_prepared(prepared, other, log_marginal, epsilon, out, ids)
    expected = _reference(x, y, other, log_marginal, epsilon)
    torch.testing.assert_close(out[ids].double(), expected[ids], atol=3e-5, rtol=3e-4)
    assert torch.equal(out[1], torch.full_like(out[1], 19.0))
    observed = geometry_marginal_prepared(
        prepared, out, other, epsilon, torch.zeros_like(out), ids
    )
    torch.testing.assert_close(observed[ids], log_marginal[ids].exp(), atol=3e-5, rtol=3e-4)


def test_shared_geometry_rejects_independent_sources() -> None:
    x = torch.randn(3, 17, 3, device="cuda")
    y = torch.randn(3, 23, 3, device="cuda")
    with pytest.raises(ValueError, match="broadcast"):
        prepare_geometry(x, y, shared_source=True)


def test_geometry_solver_supports_grad_epsilon() -> None:
    device = torch.device("cuda")
    x = torch.randn(1, 3, 2, device=device)
    y = torch.randn(1, 4, 2, device=device)
    a = torch.full((1, 3), 1 / 3, device=device)
    b = torch.full((1, 4), 1 / 4, device=device)
    epsilon = torch.tensor(0.3, device=device, requires_grad=True)

    result = solve_batch(SquaredEuclideanGeometry(x, y), a, b, epsilon, iterations=1)
    result.compute_transport_cost().sum().backward()
    assert epsilon.grad is not None and torch.isfinite(epsilon.grad)


def test_geometry_masked_freeze_matches_active_and_reports_two_widths() -> None:
    device = torch.device("cuda")
    torch.manual_seed(34)
    batch, n, m, dimension = 4, 4, 4, 2
    x = torch.randn(batch, n, dimension, device=device)
    y = torch.randn(batch, m, dimension, device=device)
    a = torch.full((batch, n), 1 / n, device=device)
    b = torch.full((batch, m), 1 / m, device=device)
    epsilon = torch.full((batch,), 0.2, device=device)
    kwargs = dict(
        tolerance=0.2,
        max_iterations=12,
        check_every=1,
    )
    active = solve_batch(
        SquaredEuclideanGeometry(x, y), a, b, epsilon, completion="active", **kwargs
    )
    masked = solve_batch(
        SquaredEuclideanGeometry(x, y), a, b, epsilon, completion="masked", **kwargs
    )
    torch.testing.assert_close(masked.f, active.f, atol=3e-4, rtol=3e-4)
    torch.testing.assert_close(masked.g, active.g, atol=3e-4, rtol=3e-4)
    torch.testing.assert_close(masked.residual, active.residual, atol=3e-4, rtol=3e-4)
    assert torch.equal(masked.iterations_per_problem, active.iterations_per_problem)
    assert masked.logical_active_width_trace == active.logical_active_width_trace
    assert masked.active_width_trace == tuple(batch for _ in masked.active_width_trace)
