"""Small CPU checks against analytic fields and independent dense least squares."""

import importlib
import json

import numpy as np
import pytest
import torch


@pytest.fixture
def solver():
    try:
        return importlib.import_module("field_solver")
    except ModuleNotFoundError as exc:
        if exc.name != "field_solver":
            raise
        pytest.fail("shared field_solver has not been implemented")


@pytest.mark.parametrize("component", range(3))
def test_positive_xyz_ramps_on_unequal_dimensions(solver, component):
    shape = (3, 4, 7)
    target = np.zeros((*shape, 3))
    target[..., component] = 0.3
    field, info = solver.solve_field(target, np.ones(shape), rtol=1e-6)
    expected = np.indices(shape)[2 - component] * 0.3
    np.testing.assert_allclose(field, expected, atol=1e-3)
    assert field.dtype == np.float32
    assert info["converged"] and info["relative_residual"] <= 1e-6
    assert info["gauge"] == {"kind": "zero", "flat_index": 0, "value": 0.0}
    assert field.flat[0] == 0
    assert info["elapsed_s"] >= 0


def test_anisotropic_spacing_and_nonuniform_weights(solver):
    shape = (3, 5, 7)
    z, y, x = np.indices(shape)
    target = np.broadcast_to([0.2, -0.3, 0.4], (*shape, 3))
    field, info = solver.solve_field(target, 1 + x + 2 * y + z, spacing_xyz=(2, 3, 5), rtol=1e-6)
    np.testing.assert_allclose(field, 0.4 * x - 0.9 * y + 2 * z, atol=1e-3)
    assert info["converged"]


def dense_system(target, weights, spacing, pairs=(), lam=0, reference=None, rw=0):
    """Build incidence rows, not the production stencil."""
    shape = weights.shape
    size = weights.size
    rows, values = [], []
    for point in np.ndindex(shape):
        for axis in range(3):
            neighbour = list(point)
            neighbour[axis] += 1
            if neighbour[axis] == shape[axis]:
                continue
            neighbour = tuple(neighbour)
            row = np.zeros(size)
            weight = np.sqrt((weights[point] + weights[neighbour]) / 2)
            row[np.ravel_multi_index(point, shape)] = -weight
            row[np.ravel_multi_index(neighbour, shape)] = weight
            rows.append(row)
            values.append(weight * spacing[2 - axis] * (target[point][2 - axis] + target[neighbour][2 - axis]) / 2)
    for a, b in pairs:
        row = np.zeros(size)
        row[a] += np.sqrt(lam)
        row[b] -= np.sqrt(lam)
        rows.append(row)
        values.append(0.0)
    if rw:
        rows.extend(np.sqrt(rw) * np.eye(size))
        values.extend(np.sqrt(rw) * reference.ravel())
    design = np.asarray(rows)
    return design.T @ design, design.T @ np.asarray(values)


def test_operator_matches_dense_matrix_is_symmetric_and_preserves_constants(solver):
    shape = (2, 3, 4)
    weights = np.arange(24, dtype=float).reshape(shape) / 10 + 0.2
    pairs = np.array([[0, 23], [7, 3], [7, 3], [2, 2]])
    operator = solver._FieldOperator(torch.tensor(weights), torch.tensor(pairs), 2.5)
    matrix, _ = dense_system(np.zeros((*shape, 3)), weights, (1, 1, 1), pairs, 2.5)
    rng = np.random.default_rng(10)
    u, v = [torch.tensor(rng.normal(size=shape)) for _ in range(2)]
    np.testing.assert_allclose(operator.matvec(u).numpy().ravel(), matrix @ u.numpy().ravel(), atol=1e-12)
    np.testing.assert_allclose(operator.diagonal.numpy().ravel(), matrix.diagonal(), atol=1e-12)
    torch.testing.assert_close((u * operator.matvec(v)).sum(), (v * operator.matvec(u)).sum())
    torch.testing.assert_close(operator.matvec(torch.ones_like(u)), torch.zeros_like(u))
    # No periodic edge joining the two X faces.
    plain = solver._FieldOperator(torch.ones(shape, dtype=torch.float64), None, 0)
    impulse = torch.zeros(shape, dtype=torch.float64)
    impulse[0, 0, 0] = 1
    assert plain.matvec(impulse)[0, 0, -1] == 0


def test_fixed_nonzero_values_are_exact_even_against_conflicting_reference(solver):
    shape = (2, 3, 5)
    fixed = np.full(shape, np.nan, dtype=np.float32)
    fixed[..., 0] = 3.25
    fixed[..., -1] = -1.75
    before = fixed.copy()
    field, info = solver.solve_field(
        np.zeros((*shape, 3)),
        np.ones(shape),
        fixed=fixed,
        reference=np.full(shape, 100.0),
        reference_weight=2,
        rtol=1e-6,
    )
    mask = np.isfinite(fixed)
    np.testing.assert_array_equal(field[mask], fixed[mask])
    np.testing.assert_array_equal(fixed, before)
    assert info["converged"] and info["gauge"]["kind"] == "fixed"


def test_solution_matches_independent_dense_elimination(solver):
    rng = np.random.default_rng(3)
    shape = (2, 3, 4)
    target = rng.normal(size=(*shape, 3))
    weights = rng.uniform(0.1, 2, shape)
    pairs = np.array([[0, 23], [1, 17], [2, 2], [0, 23]])
    reference = rng.normal(size=shape)
    fixed = np.full(shape, np.nan)
    fixed.flat[[3, 22]] = [1.25, -0.5]
    initial = np.full(shape, 71.0)
    matrix, rhs = dense_system(target, weights, (2, 3, 4), pairs, 1.7, reference, 0.2)
    constrained = np.isfinite(fixed.ravel())
    free = ~constrained
    expected = fixed.ravel().copy()
    expected[free] = np.linalg.solve(
        matrix[np.ix_(free, free)], rhs[free] - matrix[np.ix_(free, constrained)] @ expected[constrained]
    )
    field, info = solver.solve_field(target, weights, (2, 3, 4), pairs, 1.7, fixed, reference, 0.2, initial, rtol=1e-6)
    np.testing.assert_allclose(field.ravel(), expected, atol=1e-4)
    residual = (rhs - matrix @ field.ravel())[free]
    scale = np.linalg.norm(rhs[free] - matrix[np.ix_(free, constrained)] @ expected[constrained])
    assert np.linalg.norm(residual) / scale < 2e-6
    assert info["converged"]
    np.testing.assert_array_equal(initial, np.full(shape, 71.0))


def test_reference_alone_fixes_gauge_without_recentering(solver):
    shape = (2, 3, 4)
    field, info = solver.solve_field(
        np.zeros((*shape, 3)), np.ones(shape), reference=np.full(shape, 7.5), reference_weight=0.3
    )
    np.testing.assert_allclose(field, 7.5, atol=1e-4)
    assert info["converged"] and info["gauge"]["kind"] == "reference"


@pytest.mark.parametrize("shape", [(2, 3, 4), (1, 1, 1)])
def test_zero_rhs_converges_without_a_cg_division(solver, shape):
    field, info = solver.solve_field(np.zeros((*shape, 3)), np.ones(shape))
    np.testing.assert_array_equal(field, np.zeros(shape))
    assert info["converged"] and info["iterations"] == 0
    assert info["relative_residual"] == 0


def test_all_fixed_is_exact_with_no_free_equations(solver):
    fixed = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    field, info = solver.solve_field(np.zeros((*fixed.shape, 3)), np.ones_like(fixed), fixed=fixed)
    np.testing.assert_array_equal(field, fixed)
    assert info["converged"] and info["iterations"] == 0


def test_zero_rhs_with_nonzero_initial_still_solves(solver):
    shape = (2, 3, 4)
    field, info = solver.solve_field(np.zeros((*shape, 3)), np.ones(shape), initial=np.ones(shape))
    np.testing.assert_allclose(field, 0, atol=1e-4)
    assert info["converged"]


def test_tensor_inputs_are_detached_without_mutation(solver):
    target = torch.zeros((2, 3, 4, 3), requires_grad=True)
    weights = torch.ones((2, 3, 4), requires_grad=True)
    reference = torch.full((2, 3, 4), 4.0, requires_grad=True)
    field, info = solver.solve_field(target, weights, reference=reference, reference_weight=0.5)
    np.testing.assert_allclose(field, 4, atol=1e-4)
    assert info["converged"]
    assert target.grad is weights.grad is reference.grad is None
    assert target.requires_grad and weights.requires_grad and reference.requires_grad


def test_noncontiguous_arrays_preserve_flat_zyx_pair_indexing(solver):
    weights = np.ones((5, 3, 2), np.float32).transpose(2, 1, 0)
    target = np.broadcast_to([0.25, 0, 0], (*weights.shape, 3)).astype(np.float32)
    initial = np.zeros((5, 3, 2), np.float32).transpose(2, 1, 0)
    field, info = solver.solve_field(target, weights, pairs=[[0, 5], [2, 17]], initial=initial)
    np.testing.assert_allclose(field, np.indices(weights.shape)[2] * 0.25, atol=1e-3)
    assert info["converged"]


@pytest.mark.parametrize("weight", [1e-25, 1e25])
def test_uniform_weight_scaling_cannot_create_false_zero_residual(solver, weight):
    shape = (2, 3, 4)
    target = np.broadcast_to([1.0, 0.0, 0.0], (*shape, 3))
    field, info = solver.solve_field(target, np.full(shape, weight))
    np.testing.assert_allclose(field, np.indices(shape)[2], atol=1e-3)
    assert info["converged"]


@pytest.mark.parametrize("pairs", [[], np.empty((0, 2)), np.empty((0, 2), dtype=np.int64)])
def test_empty_pairs_are_a_noop(solver, pairs):
    field, info = solver.solve_field(np.zeros((2, 3, 4, 3)), np.ones((2, 3, 4)), pairs=pairs)
    np.testing.assert_array_equal(field, np.zeros((2, 3, 4)))
    assert info["converged"]


@pytest.mark.parametrize("maxiter", [0, 1])
def test_iteration_exhaustion_is_reported_as_failure(solver, maxiter):
    rng = np.random.default_rng(1)
    field, info = solver.solve_field(rng.normal(size=(3, 4, 7, 3)), np.ones((3, 4, 7)), rtol=1e-7, maxiter=maxiter)
    assert not info["converged"]
    assert info["iterations"] == maxiter
    assert info["reason"] == "maxiter"
    assert info["relative_residual"] > 1e-7
    assert np.isfinite(field).all()


def test_underflowed_cg_curvature_is_failure_not_false_convergence(solver):
    target = np.broadcast_to([1e-25, 0, 0], (2, 3, 4, 3))
    field, info = solver.solve_field(target, np.ones((2, 3, 4)))
    assert not info["converged"]
    assert info["reason"] == "nonpositive_curvature"
    assert info["relative_residual"] > 0.9
    assert np.isfinite(field).all()


def test_overflowed_cg_curvature_has_an_explicit_failure_receipt(solver):
    field, info = solver.solve_field(np.zeros((2, 3, 4, 3)), np.ones((2, 3, 4)), initial=np.full((2, 3, 4), 1e30))
    assert not info["converged"]
    assert info["reason"] == "nonfinite_curvature"
    assert np.isfinite(field).all()
    json.dumps(info, allow_nan=False)


def test_nonfinite_residual_does_not_break_failure_receipt_serialization(solver):
    initial = np.where(np.indices((2, 3, 4))[2] % 2, 1e38, -1e38)
    _, info = solver.solve_field(np.zeros((2, 3, 4, 3)), np.ones((2, 3, 4)), initial=initial)
    assert not info["converged"]
    assert info["reason"] == "nonfinite_residual"
    assert info["relative_residual"] is None
    json.dumps(info, allow_nan=False)


@pytest.mark.parametrize(
    "changes",
    [
        {"target_xyz": np.zeros((2, 3, 4, 2))},
        {"target_xyz": np.full((2, 3, 4, 3), np.nan)},
        {"weights": np.ones((4, 3, 2))},
        {"weights": np.zeros((2, 3, 4))},
        {"weights": np.full((2, 3, 4), -1)},
        {"weights": np.full((2, 3, 4), np.inf)},
        {"spacing_xyz": (1, 0, 1)},
        {"spacing_xyz": (1, 2)},
        {"spacing_xyz": (1, np.nan, 1)},
        {"lam": -1},
        {"lam": np.inf},
        {"lam": "not-a-number"},
        {"pairs": [[0, 24]]},
        {"pairs": [[-1, 3]]},
        {"pairs": [[0.5, 3]]},
        {"pairs": [[1, 2, 3]]},
        {"fixed": np.full((2, 3, 4), np.inf)},
        {"fixed": np.zeros((3, 4, 2))},
        {"reference_weight": -1},
        {"reference_weight": 1},
        {"reference": np.full((2, 3, 4), np.nan)},
        {"initial": np.ones((3, 4, 2))},
        {"initial": np.full((2, 3, 4), np.inf)},
        {"rtol": 0},
        {"rtol": np.nan},
        {"maxiter": -1},
        {"maxiter": 1.5},
    ],
)
def test_invalid_inputs_fail_before_solving(solver, changes):
    args = dict(target_xyz=np.zeros((2, 3, 4, 3)), weights=np.ones((2, 3, 4)))
    args.update(changes)
    with pytest.raises(ValueError):
        solver.solve_field(**args)


def test_nodal_reference_weights_match_dense_matrix_with_exact_fixed_overlap(solver):
    rng = np.random.default_rng(42)
    shape = (2, 3, 4)
    target, weights = rng.normal(size=(*shape, 3)), rng.uniform(0.2, 2, shape)
    pairs = np.array([[0, 23], [4, 13], [4, 13]])
    rw, reference = np.zeros(shape), rng.normal(size=shape) + 7
    rw.flat[[0, 4, 9, 20]] = [3, 6, 12, 3]
    fixed = np.full(shape, np.nan)
    fixed.flat[[0, 22]] = [2.25, -0.75]  # node 0 also has a reference penalty
    matrix, rhs = dense_system(target, weights, (1, 2, 3), pairs, 2.0)
    matrix += np.diag(rw.ravel())
    rhs += (rw * reference).ravel()
    constrained = np.isfinite(fixed.ravel())
    free = ~constrained
    expected = fixed.ravel().copy()
    expected[free] = np.linalg.solve(
        matrix[np.ix_(free, free)], rhs[free] - matrix[np.ix_(free, constrained)] @ expected[constrained]
    )
    field, info = solver.solve_field(target, weights, (1, 2, 3), pairs, 2.0, fixed, reference, rw, rtol=1e-6)
    assert info["converged"]
    np.testing.assert_allclose(field.ravel(), expected, atol=1e-4)
    np.testing.assert_array_equal(field.ravel()[constrained], fixed.ravel()[constrained])
    np.testing.assert_array_equal(rw.ravel()[[0, 4, 9, 20]], [3, 6, 12, 3])


def test_sparse_nodal_reference_preserves_constant_without_zero_gauge(solver):
    shape = (2, 3, 4)
    rw = np.zeros(shape)
    rw[1, 1, 2] = 3
    field, info = solver.solve_field(
        np.zeros((*shape, 3)), np.ones(shape), reference=np.full(shape, 123.0), reference_weight=rw, rtol=1e-6
    )
    assert info["converged"] and info["gauge"]["kind"] == "reference"
    np.testing.assert_allclose(field, 123.0, atol=1e-3)


def test_zero_nodal_reference_weight_keeps_explicit_zero_gauge(solver):
    field, info = solver.solve_field(np.zeros((2, 3, 4, 3)), np.ones((2, 3, 4)), reference_weight=np.zeros((2, 3, 4)))
    assert info["converged"] and info["gauge"]["kind"] == "zero"
    np.testing.assert_array_equal(field, np.zeros((2, 3, 4)))


@pytest.mark.parametrize(
    "rw",
    [
        np.ones((3, 2, 4)),
        np.ones(24),
        np.full((2, 3, 4), np.nan),
        np.full((2, 3, 4), np.inf),
        np.full((2, 3, 4), -1),
        np.full((2, 3, 4), 1j),
    ],
)
def test_bad_nodal_reference_weights_are_rejected(solver, rw):
    with pytest.raises(ValueError):
        solver.solve_field(
            np.zeros((2, 3, 4, 3)), np.ones((2, 3, 4)), reference=np.ones((2, 3, 4)), reference_weight=rw
        )


def test_positive_nodal_weights_require_reference(solver):
    with pytest.raises(ValueError, match="requires reference"):
        solver.solve_field(np.zeros((2, 3, 4, 3)), np.ones((2, 3, 4)), reference_weight=np.ones((2, 3, 4)))


@pytest.mark.parametrize("weight", [1e-200, 1e200])
def test_float64_extreme_objective_scales_recover_the_ramp(solver, weight):
    shape = (1, 1, 5)
    target = np.broadcast_to([1, 0, 0], (*shape, 3))
    field, receipt = solver.solve_field(target, np.full(shape, weight), dtype="float64")
    assert receipt["converged"] and receipt["iterations"] > 0
    assert receipt["residual_scale"] == weight
    np.testing.assert_allclose(field.ravel(), np.arange(5), rtol=1e-12)


@pytest.mark.parametrize(
    "reference_weight", [1e-50, np.full((1, 1, 3), 1e-50), torch.full((1, 1, 3), 1e-50, dtype=torch.float64)]
)
def test_unrepresentable_soft_anchor_cannot_claim_to_fix_the_gauge(solver, reference_weight):
    shape = (1, 1, 3)
    args = (np.zeros((*shape, 3)), np.ones(shape))
    kwargs = dict(reference=np.full(shape, 3.0), reference_weight=reference_weight)
    with pytest.raises(ValueError, match="representable"):
        solver.solve_field(*args, **kwargs)
    result, info = solver.solve_field(*args, dtype="float64", **kwargs)
    assert info["converged"] and info["gauge"]["kind"] == "reference"
    np.testing.assert_allclose(result, 3)


@pytest.mark.parametrize("grouped", [True, False])
def test_absolute_observations_determine_level_without_an_extra_zero_pin(solver, grouped):
    from scipy.sparse import csr_matrix

    from field_constraints import QuadraticConstraints

    # The grouped rows fix the same absolute level through their difference.
    matrix = [[0, 1], [1, 1]] if grouped else [[0, 1]]
    rows = QuadraticConstraints(
        csr_matrix(matrix), targets=[0, 10] if grouped else [10], groups=[0, 0] if grouped else None
    )
    field, info = solver.solve_field(
        np.zeros((1, 1, 2, 3)), np.ones((1, 1, 2)), constraints=rows, field_atol=0.01, dtype="float64"
    )
    assert info["converged"] and info["gauge"]["kind"] == "constraints"
    np.testing.assert_allclose(field, 10, rtol=0, atol=info["field_error_bound"])


def test_field_tolerance_controls_drift_across_weakly_observed_gap(solver):
    n = 600
    i = np.arange(n)
    weights = np.where((i < 100) | (i >= 500), 1.0, 0.001).reshape(1, 1, n)
    target = np.zeros((*weights.shape, 3))
    target[..., 0] = weights == 1
    gx = target[..., 0].ravel()
    expected = np.r_[0, np.cumsum((gx[:-1] + gx[1:]) / 2)]
    u = np.clip((i - 101) / 397.0, 0, 1)
    initial = (expected + 10 * u**2 * (3 - 2 * u)).reshape(weights.shape)
    kwargs = dict(initial=initial, dtype="float64")
    _, ordinary = solver.solve_field(target, weights, **kwargs)
    assert ordinary["converged"] and ordinary["iterations"] == 0
    assert ordinary["convergence_criterion"] == "residual" and "field_error_bound" not in ordinary
    field, rejected = solver.solve_field(target, weights, field_atol=0.01, maxiter=0, **kwargs)
    assert not rejected["converged"] and rejected["field_error_bound"] >= np.max(abs(field - expected)) == 10
    field, checked = solver.solve_field(target, weights, field_atol=0.01, **kwargs)
    assert checked["converged"] and checked["iterations"] > 0
    assert checked["convergence_criterion"] == "residual_and_field_error_bound"
    assert np.max(abs(field.ravel() - expected)) <= checked["field_error_bound"] <= 0.01


@pytest.mark.parametrize("dtype, anchor", [("float32", 1e8), ("float64", 1e16)])
def test_field_tolerance_checks_output_flux_at_large_fixed_offset(solver, dtype, anchor):
    # A quarter-turn cannot be represented on top of this fixed value.
    shape = (1, 1, 2)
    fixed = np.array([[[anchor, np.nan]]])
    field, info = solver.solve_field(
        np.broadcast_to([0.25, 0, 0], (*shape, 3)),
        np.ones(shape),
        fixed=fixed,
        initial=np.full(shape, anchor),
        field_atol=0.01,
        dtype=dtype,
    )
    assert info["relative_residual"] == 0 and not info["converged"]
    assert info["reason"] == "field_accuracy" and 0.25 <= info["field_error_bound"] < 0.250000001
    np.testing.assert_array_equal(field, anchor)


def test_field_bound_with_soft_ground_and_all_fixed(solver):
    shape = (1, 1, 3)
    target, weight = np.zeros((*shape, 3)), np.ones(shape)
    for rw in (2.0, np.array([[[0.0, 2.0, 0.0]]])):
        field, info = solver.solve_field(
            target, weight, reference=np.full(shape, 3.0), reference_weight=rw, field_atol=0.01, maxiter=0
        )
        assert not info["converged"] and info["field_error_bound"] >= np.max(np.abs(field - 3))
    _, info = solver.solve_field(target, weight, fixed=np.ones(shape), field_atol=0.01)
    assert info["converged"] and info["field_error_bound"] == 0


def test_rounding_away_row_sum_cannot_claim_an_absolute_gauge(solver):
    from scipy.sparse import csr_matrix

    from field_constraints import QuadraticConstraints

    rows = QuadraticConstraints(csr_matrix([[1.0, -1.0 + 1e-8]]), targets=1)
    with pytest.raises(ValueError, match="gauge is not representable"):
        solver.solve_field(np.zeros((1, 1, 2, 3)), np.ones((1, 1, 2)), constraints=rows)


def test_field_tolerance_scales_with_the_physical_residual_and_preserves_legacy_rows(solver):
    from scipy.sparse import csr_matrix

    from field_constraints import QuadraticConstraints

    class LegacyRows(QuadraticConstraints):
        def operator(self, device):
            return super().operator(device)

    target = np.zeros((1, 1, 2, 3))
    target[..., 0] = 1
    for scale in (1.0, 16.0):
        weight = np.full((1, 1, 2), scale)
        rows = LegacyRows(csr_matrix([[1.0, -1.0]]), weights=scale)
        _, info = solver.solve_field(target, weight, constraints=rows, maxiter=0, field_atol=0.01)
        assert info["field_residual_norm"] == scale
        assert 1 <= info["field_error_bound"] < 1.000000001 and not info["converged"]


@pytest.mark.parametrize("step", [1e-200, 1e200])
def test_extreme_fp64_field_units_survive_cg_scalar_products(solver, step):
    weights = np.ones((1, 1, 5))
    target = np.broadcast_to([step, 0, 0], (*weights.shape, 3))
    field, info = solver.solve_field(target, weights, dtype="float64")
    assert info["converged"] and info["iterations"] == 4
    np.testing.assert_allclose(field.ravel() / step, np.arange(5), rtol=1e-12)


@pytest.mark.parametrize("kind, exact_error", [("edge", 1.0), ("centered", 1 / 3)])
def test_intervals_reject_large_offset_false_zero_residual(solver, kind, exact_error):
    from scipy.sparse import csr_matrix

    from field_constraints import QuadraticConstraints

    base = float(2**54)
    target = np.zeros((1, 1, 2, 3))
    if kind == "edge":
        target[..., 0] = [2, 2 * base]
        anchor, trial, rows = -base, 0.0, None
    else:
        rows = QuadraticConstraints(csr_matrix(np.eye(2)), targets=[1, 0], groups=[0, 0])
        anchor = trial = base
    _, receipt = solver.solve_field(
        target,
        np.ones((1, 1, 2)),
        fixed=np.array([[[anchor, np.nan]]]),
        initial=np.array([[[anchor, trial]]]),
        constraints=rows,
        maxiter=0,
        rtol=1e-12,
        field_atol=0.01,
        dtype="float64",
    )
    assert receipt["field_residual_norm"] == 0 and receipt["field_error_bound"] >= exact_error
    assert not receipt["converged"] and receipt["reason"] == "field_accuracy"


@pytest.mark.parametrize("what", ["gradient", "spacing", "reference", "pair_weight", "grid_weight", "reference_weight"])
def test_strict_fp32_check_uses_original_objective_before_narrowing(solver, what):
    step = 2.0**-25
    shape = (1, 1, 2)
    gradient = np.broadcast_to([1.0, 0.0, 0.0], (*shape, 3)).copy()
    weights = np.ones(shape)
    args = {}
    if what == "gradient":
        gradient[..., 0] += step
    elif what == "spacing":
        args["spacing_xyz"] = [1 + step, 1, 1]
    elif what == "reference":
        gradient[:] = 0
        args.update(reference=np.full(shape, 1 + step), reference_weight=1.0)
    elif what == "pair_weight":
        args.update(pairs=[[0, 1]], lam=1 + step)
    elif what == "grid_weight":
        weights[:] = 1 + step
        args.update(pairs=[[0, 1]], lam=1.0)
    else:
        gradient[:] = 0
        args.update(fixed=np.array([[[0.0, np.nan]]]), reference=np.ones(shape), reference_weight=1 + step)
    field, ordinary = solver.solve_field(gradient, weights, **args)
    strict_field, checked = solver.solve_field(gradient, weights, field_atol=1e-10, **args)
    assert ordinary["converged"] and ordinary["convergence_criterion"] == "residual"
    np.testing.assert_array_equal(strict_field, field)
    assert not checked["converged"] and checked["reason"] == "field_accuracy"
    assert checked["field_error_bound"] > checked["field_atol"] and checked["max_anchor_error"] == 0


@pytest.mark.parametrize("all_fixed", [True, False])
def test_strict_fp32_hard_values_are_exact_even_if_rounded_anchor_is_in_budget(solver, all_fixed):
    fixed = [[[16777217, 16777217 if all_fixed else np.nan]]]
    gradient, weights = np.zeros((1, 1, 2, 3)), np.ones((1, 1, 2))
    field, checked = solver.solve_field(gradient, weights, fixed=fixed, field_atol=10)
    assert field.flat[0] == 16777216
    assert checked["max_anchor_error"] == 1 and checked["field_error_bound"] is None
    assert checked["reason"] == "anchor_precision" and not checked["converged"]


@pytest.mark.parametrize(
    "fixed",
    [
        [[[2**53 + 1, np.nan]]],
        np.array([[[2**53 + 1, 0]]], dtype=np.int64),
        torch.tensor([[[2**53 + 1, 0]]], dtype=torch.int64),
    ],
)
def test_strict_inputs_must_be_exactly_readable_in_binary64(solver, fixed):
    shape = (1, 1, 2)
    with pytest.raises(ValueError, match="declared fixed exactly in float64"):
        solver.solve_field(np.zeros((*shape, 3)), np.ones(shape), fixed=fixed, dtype="float64", field_atol=1)
    _, checked = solver.solve_field(
        np.zeros((*shape, 3)), np.ones(shape), fixed=[[[2**53 + 2, np.nan]]], dtype="float64", field_atol=1
    )
    assert checked["max_anchor_error"] == 0


@pytest.mark.parametrize("field_atol", [None, 1e-9])
def test_near_cancelling_absolute_row_cannot_add_a_zero_pin(solver, field_atol):
    from scipy.sparse import csr_matrix

    from field_constraints import QuadraticConstraints

    # The true zero-energy field is constant 2**52. A pin at zero changes
    # the optimum to [0, about -0.5] and used to pass even a field-error check.
    rows = QuadraticConstraints(csr_matrix([[1, -1 + 2**-52]]), targets=1)
    with pytest.raises(ValueError, match="absolute constraint gauge"):
        solver.solve_field(
            np.zeros((1, 1, 2, 3)), np.ones((1, 1, 2)), constraints=rows, dtype="float64", field_atol=field_atol
        )


def test_unresolved_group_difference_compares_coefficients_before_rounding():
    from scipy.sparse import csr_matrix

    from field_constraints import QuadraticConstraints

    rows = QuadraticConstraints(csr_matrix([[1, 0], [1, 2**-54]]), groups=[7, 7], weights=[0.5, 2.0])
    assert np.array_equal(rows.matrix @ np.ones(2), [1.0, 1.0])
    with pytest.raises(ValueError, match="absolute constraint gauge"):
        _ = rows.anchors_constant
    relative = QuadraticConstraints(rows.matrix, groups=rows.groups, weights=[0, 2.0])
    assert not relative.anchors_constant


def test_normal_curvature_underflow_cannot_supply_a_gauge(solver):
    from scipy.sparse import csr_matrix

    from field_constraints import QuadraticConstraints

    rows = QuadraticConstraints(csr_matrix([[1e-200, 0]]), targets=1e-200)
    with pytest.raises(ValueError, match="absolute constraint gauge"):
        solver.solve_field(np.zeros((1, 1, 2, 3)), np.ones((1, 1, 2)), constraints=rows, dtype="float64")


def test_hard_anchor_permits_an_unresolved_secondary_observation(solver):
    from scipy.sparse import csr_matrix

    from field_constraints import QuadraticConstraints

    shape = (1, 1, 2)
    k = -1 + 2**-52
    rows = QuadraticConstraints(csr_matrix([[1, k]]), targets=1)
    field, info = solver.solve_field(
        np.zeros((*shape, 3)),
        np.ones(shape),
        constraints=rows,
        fixed=np.array([0, np.nan]).reshape(shape),
        dtype="float64",
        field_atol=1e-10,
    )
    assert info["gauge"] == {"kind": "fixed", "count": 1} and info["converged"]
    np.testing.assert_allclose(field.ravel(), [0, k / (1 + k * k)], rtol=0, atol=info["field_error_bound"])
