"""Contract used by K-7 adaptive geometry candidate admission."""

from types import SimpleNamespace

import torch

from drainsinkhorn._geometry_execution import _adaptive_candidate_assessment


def _result(depths, f, g, row, col, *, spills=0):
    row, col = torch.tensor(row), torch.tensor(col)
    return SimpleNamespace(
        f=torch.tensor(f), g=torch.tensor(g), row_residual=row, column_residual=col,
        converged=torch.maximum(row, col) <= 1e-4,
        iterations_per_problem=torch.tensor(depths),
        execution_details={"registers": 100, "spills": spills},
    )


def test_different_first_passing_step_and_potential_do_not_reject_verified_candidate():
    reference = _result([20, 30], [1.0, 1.0], [1.0, 1.0], [8e-5, 8e-5], [7e-5, 7e-5])
    candidate = _result([25, 35], [1.1, 1.1], [0.9, 0.9], [9e-5, 9e-5], [8e-5, 8e-5])
    assessment = _adaptive_candidate_assessment(reference, candidate, 1e-4)
    assert assessment["accepted"]
    assert not assessment["depths_match_reference"]
    assert not assessment["field_differences_from_reference"]["f"]["allclose_to_reference"]


def test_two_sided_status_and_spills_reject_candidate():
    reference = _result([20], [1.0], [1.0], [8e-5], [7e-5])
    candidate = _result([20], [1.0], [1.0], [8e-5], [2e-4], spills=1)
    assessment = _adaptive_candidate_assessment(reference, candidate, 1e-4)
    assert set(assessment["rejection_reasons"]) == {"spills", "converged_mismatch"}
