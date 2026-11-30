import numpy as np
import pytest
import torch


def impl():
    import importlib.util

    assert importlib.util.find_spec("field_constraints"), "continuous constraint operator missing"
    import field_constraints

    return field_constraints


def test_stencil_affine_anisotropic_and_boundary_support():
    import physical_grid as p

    assert hasattr(p, "point_stencils"), "physical point stencils missing"
    nodes, weights, valid = p.point_stencils(
        [[13, 27.5, 40], [22, 35, 46], [9, 20, 30]], [10, 20, 30], [2, 3, 4], [5, 6, 7]
    )
    z, y, x = np.indices((5, 6, 7))
    f = 2 * x + 3 * y + 5 * z
    assert valid.tolist() == [True, True, False]
    np.testing.assert_allclose((f.ravel()[nodes[:2]] * weights[:2]).sum(1), [23, 47])
    support = np.ones(f.shape, bool)
    support[2, 2, 1] = False
    assert not p.point_stencils([[13, 27.5, 40]], [10, 20, 30], [2, 3, 4], f.shape, support)[2][0]


def test_pair_diagonal_coalesces_shared_stencil_and_annihilates_constants():
    m = impl()
    from scipy.sparse import csr_matrix

    c = m.QuadraticConstraints(csr_matrix([[0.75, -0.75, 0], [0.5, 0.5, -1]]), weights=[2, 3])
    op = c.operator("cpu", np.float32)
    matrix = c.matrix.toarray()
    want = matrix.T @ np.diag([2, 3]) @ matrix
    np.testing.assert_allclose(op.diagonal.numpy(), np.diag(want), atol=1e-6)
    for i in range(3):
        np.testing.assert_allclose(op.matvec(torch.eye(3)[i]).numpy(), want[:, i], atol=1e-6)
    np.testing.assert_allclose(op.matvec(torch.ones(3)).numpy(), 0, atol=1e-6)


def test_consensus_diagonal_and_matvec_match_eliminated_dense_system():
    m = impl()
    from scipy.sparse import csr_matrix

    a = np.array([[1, 0, 0], [0.5, 0.5, 0], [0, 0, 1.0]])
    w = np.array([1, 2, 3.0])
    c = m.QuadraticConstraints(csr_matrix(a), w, groups=[0, 0, 0])
    want = a.T @ (np.diag(w) - np.outer(w, w) / w.sum()) @ a
    op = c.operator("cpu", np.float32)
    np.testing.assert_allclose(op.diagonal.numpy(), np.diag(want), atol=1e-6)
    np.testing.assert_allclose(op.matvec(torch.tensor([1.0, 2.0, 4.0])).numpy(), want @ [1, 2, 4], atol=1e-6)


def test_tile_restriction_keeps_external_consensus_samples_and_rhs():
    m = impl()
    from scipy.sparse import csr_matrix

    c = m.QuadraticConstraints(csr_matrix(np.eye(4)), weights=[1, 2, 3, 4], groups=[0] * 4)
    previous = np.array([1, 2, 7, 11.0])
    local = c.restrict([0, 1], previous)
    full = c.operator("cpu", np.float32)
    op = local.operator("cpu", np.float32)
    x = torch.tensor([3.0, 5.0])
    assembled = previous.copy()
    assembled[:2] = x.numpy()
    residual = op.matvec(x) - op.rhs()
    np.testing.assert_allclose(
        residual.numpy(), full.matvec(torch.tensor(assembled, dtype=torch.float32)).numpy()[:2], atol=1e-5
    )


def test_constraint_solver_actually_applies_continuous_rows():
    m = impl()
    import inspect

    from scipy.sparse import csr_matrix

    from field_solver import solve_field

    assert "constraints" in inspect.signature(solve_field).parameters, "solver does not consume continuous constraints"
    g = np.zeros((1, 1, 3, 3), np.float32)
    g[..., 0] = 1
    c = m.QuadraticConstraints(csr_matrix([[1, 0, -1]]), weights=[3])
    field, info = solve_field(g, np.ones((1, 1, 3)), constraints=c, rtol=1e-6)
    assert info["converged"]
    np.testing.assert_allclose(field.ravel(), [0, 1 / 7, 2 / 7], atol=1e-5)


def test_trilinear_pair_does_not_disappear_in_same_rounded_node():
    m = impl()
    c = m.pair_constraints([[0.1, 0, 0]], [[0.4, 0, 0]], [0, 0, 0], [1, 1, 1], [2, 2, 2], weight=1)
    assert c.matrix.nnz > 0 and c.trace > 0
    same = m.pair_constraints([[0.1, 0, 0]], [[0.1, 0, 0]], [0, 0, 0], [1, 1, 1], [2, 2, 2], weight=1)
    assert same.trace == 0


def test_invalid_rows_targets_weights_groups_are_rejected():
    m = impl()
    from scipy.sparse import csr_matrix

    for kwargs in ({"weights": [-1]}, {"targets": [np.nan]}, {"groups": [-2]}):
        with pytest.raises(ValueError):
            m.QuadraticConstraints(csr_matrix([[1, -1]]), **kwargs)
    with pytest.raises(ValueError):
        m.pair_constraints([[99, 0, 0]], [[0.4, 0, 0]], [0, 0, 0], [1] * 3, [2] * 3)


def test_robust_consensus_records_downweighting_without_deleting_samples():
    m = impl()
    from scipy.sparse import csr_matrix

    c = m.QuadraticConstraints(csr_matrix(np.eye(4)), weights=np.ones(4), groups=[0] * 4)
    robust, factors = c.robust_weights(np.array([0, 0, 0, 10.0]), delta=1)
    assert robust.matrix.shape[0] == 4 and factors[-1] < factors[0]
    assert (factors > 0).all()


def test_separation_preserves_signed_minimum_and_detects_nonconvergence():
    m = impl()
    from scipy.sparse import csr_matrix

    g = np.zeros((1, 1, 3, 3), np.float32)
    relation = m.QuadraticConstraints(csr_matrix([[-1, 0, 1]]), weights=[100], targets=[1])
    field, info = m.solve_with_relations(g, np.ones((1, 1, 3)), separation=relation, rtol=1e-6)
    assert info["converged"] and field.ravel()[-1] > 0.99
    assert info["separation_violations"] == 1  # Soft hinge retains its finite violation.
    _, failed = m.solve_with_relations(g, np.ones((1, 1, 3)), separation=relation, maxiter=0)
    assert not failed["converged"]


def test_continuous_consensus_pilot_uses_same_global_equations(tmp_path):
    impl()  # asserts the module exists; the equations come from the helpers below
    from coarse_reference import run_pilot_arrays
    from coherence_pipeline import compile_fibres
    from paris_data import save_field

    shape = (5, 8, 10)
    z, y, x = np.indices(shape)
    g = np.zeros((*shape, 3), np.float32)
    g[..., 0] = 1
    ref = tmp_path / "ref.npy"
    metadata = dict(frame="fixture", origin_xyz=[0, 0, 0], spacing_xyz=[1] * 3, shape_zyx=list(shape))
    save_field(ref, x.astype(np.float32), metadata, dict(converged=True, gauge={"kind": "fixed"}), step=1)
    _, c, _ = compile_fibres(
        [dict(fibre_id=1, points_xyz=np.array([[4, 1, 1], [4, 6, 3]]))], [0] * 3, [1] * 3, shape, voxel_mm=1
    )
    _, assembled, _, receipt = run_pilot_arrays(
        g,
        np.ones(shape),
        1,
        halo=1,
        sweeps=4,
        external_reference=ref,
        external_metadata=tmp_path / "ref.npy.json",
        metadata={"frame": "fixture"},
        constraints=c,
    )
    assert receipt["status"] == "PASS"
    assert receipt["input_hashes"]["continuous_constraints"] == c.digest
    np.testing.assert_allclose(assembled, x, atol=1e-4)


def test_robust_consensus_center_solves_asymmetric_huber_objective():
    m = impl()
    from scipy.sparse import csr_matrix

    shape = (1, 1, 5)
    fixed = np.array([0, 0, np.nan, 0, 10.0]).reshape(shape)
    c = m.QuadraticConstraints(csr_matrix(np.eye(5)), weights=np.full(5, 10.0), groups=[0] * 5)
    field, info = m.solve_with_relations(
        np.zeros((*shape, 3)),
        np.ones(shape),
        constraints=c,
        robust_delta=1,
        outer_iterations=100,
        fixed=fixed,
        rtol=1e-6,
    )
    assert info["converged"]
    # Independent derivative: free x=5c/6, 4c-x=1 => x=5/19.
    assert abs(field.ravel()[2] - 5 / 19) < 0.002


def test_constraint_serialization_roundtrip_rejects_object_payload(tmp_path):
    m = impl()
    from scipy.sparse import csr_matrix

    c = m.QuadraticConstraints(csr_matrix([[1, -1, 0], [0, 1, -1]]), weights=[2, 3], groups=[0, 0])
    assert hasattr(m.QuadraticConstraints, "load"), "constraint loader missing"
    p = tmp_path / "c.npz"
    c.save(p)
    restored = m.QuadraticConstraints.load(p)
    assert restored.digest == c.digest
    np.savez(
        tmp_path / "bad.npz",
        data=np.array([{}], object),
        indices=[0],
        indptr=[0, 1],
        shape=[1, 3],
        weights=[1],
        targets=[0],
        groups=[-1],
    )
    with pytest.raises(ValueError):
        m.QuadraticConstraints.load(tmp_path / "bad.npz")


def test_operator_checks_csr_invariants_without_the_global_torch_flag():
    import scipy.sparse as sp
    import torch

    from field_constraints import _check_csr

    good = sp.random(50, 40, density=0.2, format="csr", random_state=0)
    good.sort_indices()
    _check_csr(good.indptr, good.indices, good.shape)
    empty = sp.csr_matrix((3, 3))
    _check_csr(empty.indptr, empty.indices, empty.shape)
    row = int(np.flatnonzero(np.diff(good.indptr) >= 2)[0])
    start = good.indptr[row]
    for swap in (True, False):
        bad = good.copy()
        if swap:
            bad.indices[[start, start + 1]] = bad.indices[[start + 1, start]]
        else:
            bad.indices[start + 1] = bad.indices[start]
        with pytest.raises(RuntimeError, match="sorted and distinct"):
            _check_csr(bad.indptr, bad.indices, bad.shape)
    with pytest.raises(RuntimeError, match="out of bounds"):
        _check_csr(good.indptr, good.indices, (50, 10))
    assert not torch.sparse.check_sparse_tensor_invariants.is_enabled()


@pytest.mark.parametrize("labels", [[0.5, 1.5], [True, 0], np.array([2**63, 1], dtype=np.uint64)])
def test_group_ids_checked_before_narrowing_in_dense_and_template_paths(labels):
    from scipy.sparse import eye

    from constraint_templates import StencilConstraints

    m = impl()
    positions = [[0, 0, 0], [1, 0, 0]]
    args = positions, labels, [1, 1], [0] * 3, [1] * 3, [2] * 3
    for build in (m.consensus_constraints, StencilConstraints.consensus):
        with pytest.raises(ValueError, match="integer|int64"):
            build(*args)
    with pytest.raises(ValueError, match="integer|int64"):
        m.QuadraticConstraints(eye(2), groups=labels)
    largest = np.array([np.iinfo(np.int64).max] * 2, dtype=np.uint64)
    accepted = m.QuadraticConstraints(eye(2), groups=largest)
    np.testing.assert_array_equal(accepted.groups, [0, 0])


def test_constant_anchor_witnesses_ignore_zero_mass_and_roundoff_in_interpolation():
    from scipy.sparse import csr_matrix

    m = impl()
    c = m.QuadraticConstraints(
        csr_matrix([[1, -1], [2, 0], [1, 0], [0, 1], [3, 0]]), weights=[1, 0, 2, 3, 1], groups=[-1, -1, 0, 0, 1]
    )
    assert not c.anchors_constant and np.isinf(c.constant_anchor_resistance(1))
    # Distinct signed sums lift the constant even though both rows share a center.
    grouped = m.QuadraticConstraints(csr_matrix([[1, 0], [0, 2]]), weights=[1, 4], groups=[3, 3])
    assert grouped.anchors_constant
    assert grouped.constant_anchor_resistance(0) == pytest.approx(1 + 1 / 4)
    tiny = m.QuadraticConstraints(csr_matrix([[1e-10, 0]]), weights=2)
    assert tiny.anchors_constant
    assert tiny.constant_anchor_resistance(0) == pytest.approx(1 / (2 * 1e-20))
    pair = m.pair_constraints([[0.173, 0.859, 0.332]], [[0.823, 0.285, 0.029]], [0] * 3, [1] * 3, [2] * 3)
    assert not pair.anchors_constant


def test_float32_constraint_anchor_survives_conversion_or_errors_explicitly():
    from scipy.sparse import csr_matrix

    m = impl()
    for coefficient, weight, message in [(1.0, 1e-50, "weight"), (1e-50, 1.0, "coefficient")]:
        c = m.QuadraticConstraints(csr_matrix([[coefficient]]), weights=weight)
        with pytest.raises(ValueError, match=message):
            c.operator("cpu", np.float32)
    ignored = m.QuadraticConstraints(csr_matrix([[1e-50]]), weights=0)
    assert ignored.operator("cpu", np.float32).matvec(torch.ones(1)).item() == 0
    for dtype, scalar in [(np.float32, 1e-40), (np.float64, 1e-310)]:
        centered = m.QuadraticConstraints(csr_matrix(np.eye(2)), weights=[scalar, scalar], groups=[0, 0])
        np.testing.assert_allclose(centered.diagonal / scalar, [0.5, 0.5], atol=1e-12)
        op = centered.operator("cpu", dtype)
        np.testing.assert_array_equal(op.matvec(torch.from_numpy(np.ones(2, dtype=dtype))).numpy(), [0, 0])


def test_huber_convergence_checks_returned_field_and_reports_outer_budget():
    from scipy.sparse import csr_matrix

    m = impl()
    shape = (1, 1, 2)
    delta, epsilon = 1e-5, 1e-9
    targets = np.array([0, 0, 0, 1])
    constraints = m.QuadraticConstraints(csr_matrix([[0, 1]] * 4), targets=targets)
    opts = dict(
        constraints=constraints,
        robust_delta=delta,
        rtol=1e-12,
        dtype="float64",
        fixed=np.array([0, np.nan]).reshape(shape),
    )
    for budget in (2, 100):
        field, info = m.solve_with_relations(
            np.zeros((*shape, 3)), np.full(shape, epsilon), outer_iterations=budget, **opts
        )
        x = field.ravel()[1]
        score = abs(epsilon * x + np.clip(x - targets, -delta, delta).sum())
        assert info["residual_norm"] == pytest.approx(score, abs=2e-20)
        assert info["inner_converged"]
        if budget == 2:
            assert not info["converged"] and info["reason"] == "outer_iteration_limit"
            assert info["relative_residual"] > opts["rtol"]
        else:
            assert info["converged"] and info["relative_residual"] <= opts["rtol"]
            assert x == pytest.approx(delta / (3 + epsilon), abs=1e-12)
    # The fixed node and positive edge weights give a uniform bound for Huber as well.
    strict, strict_info = m.solve_with_relations(
        np.zeros((*shape, 3)), np.full(shape, epsilon), field_atol=1e-7, outer_iterations=100, **opts
    )
    assert strict_info["converged"] and strict_info["field_error_bound"] <= 1e-7
    assert abs(strict.ravel()[1] - delta / (3 + epsilon)) <= strict_info["field_error_bound"] + 1e-19
    with pytest.raises(ValueError, match="absolute Huber or hinge"):
        m.solve_with_relations(
            np.zeros((*shape, 3)), np.full(shape, epsilon), field_atol=1e-7, **{**opts, "fixed": None}
        )


def test_weighted_huber_location_and_factors_match_actual_centered_scores():
    from scipy.sparse import eye

    m = impl()
    c = m.QuadraticConstraints(
        eye(6), targets=[0, 0, 0, 0, 0, 2], weights=[3, 2, 1, 0, 1, 2], groups=[4, 4, 4, 4, 9, -1]
    )
    # In group 4, the inliers at 0,1 have weights 3,2, the outlier at 100 has weight 1.
    # With delta=2 the group center solves 3*c+2*(c-1)-2=0, yielding c=4/5.
    x = np.array([0.0, 1.0, 100.0, -5.0, 8.0, 9.0])
    weighted, factors = c.robust_weights(x, 2)
    expected = np.array([-0.8, 0.2, 99.2, -5.8, 0, 7])
    np.testing.assert_allclose(factors, np.minimum(1, 2 / np.maximum(abs(expected), 2)))
    np.testing.assert_allclose(weighted.weights * weighted.residual(x), c.weights * np.clip(expected, -2, 2))


def test_absolute_hinge_boundary_converges_before_the_inactive_surrogate_can_repin():
    from scipy.sparse import csr_matrix

    m = impl()
    shape = (1, 1, 2)
    relation = m.QuadraticConstraints(csr_matrix([[1, 0]]), targets=1.0)
    result, info = m.solve_with_relations(
        np.zeros((*shape, 3)), np.ones(shape), separation=relation, dtype="float64", rtol=1e-12
    )
    assert info["converged"] and info["residual_norm"] < 1e-12
    assert result.ravel()[0] >= 1 - 1e-12
    assert result.ravel()[1] == pytest.approx(result.ravel()[0])


@pytest.mark.parametrize(
    ("anchor", "expected"),
    [("invariant", [0, 1]), ("reference", [2 / 3, 4 / 3]), ("absolute_quadratic", [8 / 3, 7 / 3])],
)
def test_hinge_field_budget_uses_only_the_persistent_quadratic_anchor(anchor, expected):
    from scipy.sparse import csr_matrix

    m = impl()
    shape = (1, 1, 2)
    opts = {}
    if anchor == "invariant":
        separation = m.QuadraticConstraints(csr_matrix([[-1, 1]]), targets=2)
    elif anchor == "reference":
        opts["reference"] = np.zeros(shape)
        opts["reference_weight"] = np.array([1, 0]).reshape(shape)
        separation = m.QuadraticConstraints(csr_matrix([[0, 1]]), targets=2)
    else:
        opts["constraints"] = m.QuadraticConstraints(csr_matrix([[0, 1]]), targets=2)
        separation = m.QuadraticConstraints(csr_matrix([[1, 0]]), targets=3)
    field, info = m.solve_with_relations(
        np.zeros((*shape, 3)),
        np.ones(shape),
        separation=separation,
        field_atol=1e-9,
        dtype="float64",
        rtol=1e-10,
        **opts,
    )
    assert info["converged"] and info["field_error_bound"] <= 1e-9
    assert info["convergence_criterion"] == "nonlinear_residual_and_field_error_bound"
    assert np.max(abs(field.ravel() - expected)) <= info["field_error_bound"] + 1e-14


def test_nonlinear_bound_accounts_for_rounding_of_returned_dirichlet_value():
    from scipy.sparse import csr_matrix

    m = impl()
    shape = (1, 1, 2)
    pin = 1 + 2**-26
    term = m.QuadraticConstraints(csr_matrix([[-1, 1]]), targets=0)
    field, info = m.solve_with_relations(
        np.zeros((*shape, 3)),
        np.ones(shape),
        fixed=np.array([pin, np.nan]).reshape(shape),
        constraints=term,
        robust_delta=1.0,
        field_atol=1e-10,
        outer_iterations=2,
        dtype="float32",
    )
    assert not info["converged"]
    assert info["field_anchor_error"] == pin - field.ravel()[0].item()
    assert info["field_error_bound"] is None and info["reason"] == "anchor_precision"
    assert info["max_anchor_error"] == info["field_anchor_error"] > info["field_atol"]


def test_huber_interval_contains_true_profiled_gradient_even_for_an_inexact_trial_center():
    from scipy.sparse import eye

    m = impl()
    shape = (1, 1, 3)
    x = np.array([0.0, 1.0, 100.0]).reshape(shape)
    rows = m.QuadraticConstraints(eye(3), weights=[3, 2, 1], groups=[0, 0, 0])
    objective = m._RelationObjective(
        np.zeros((*shape, 3)),
        np.ones(shape),
        (1, 1, 1),
        rows,
        None,
        2,
        {"fixed": np.array([0, np.nan, np.nan]).reshape(shape), "field_atol": 1e-4},
    )
    # Weighted Huber center is 4/5. Free scores are [-98+2/5, 99+2].
    exact_norm = np.hypot(-98 + 2 / 5, 101)
    at_root = objective.norm_upper(x, np.array([0.8]))
    assert exact_norm <= at_root <= exact_norm + 1e-10
    assert objective.norm_upper(x, np.array([-20.0])) >= exact_norm


def test_nonlinear_budget_refuses_an_unresolvable_roundoff_margin():
    from scipy.sparse import csr_matrix

    m = impl()
    shape = (1, 1, 2)
    rows = m.QuadraticConstraints(csr_matrix([[0, 1]]), targets=1)
    _, info = m.solve_with_relations(
        np.zeros((*shape, 3)),
        np.ones(shape),
        constraints=rows,
        fixed=np.array([0, np.nan]).reshape(shape),
        robust_delta=2,
        rtol=1e-12,
        dtype="float64",
        outer_iterations=2,
        field_atol=1e-24,
    )
    assert info["residual_norm"] == 0
    assert info["field_residual_upper"] > 0
    assert info["field_error_bound"] > info["field_atol"]
    assert not info["converged"] and info["reason"] == "field_accuracy"


@pytest.mark.parametrize("loss", ["huber", "hinge"])
def test_all_declared_nodes_must_be_exact_even_with_wide_nonlinear_field_budget(loss):
    from scipy.sparse import csr_matrix

    m = impl()
    shape = (1, 1, 2)
    pins = np.array([16777217.0, -3.0]).reshape(shape)
    term = m.QuadraticConstraints(csr_matrix([[0, 1]]), targets=0)
    nonlinear = {"constraints": term, "robust_delta": 1} if loss == "huber" else {"separation": term}
    field, info = m.solve_with_relations(
        np.zeros((*shape, 3)), np.ones(shape), fixed=pins, field_atol=2, dtype="float32", **nonlinear
    )
    assert field.ravel()[0] == 16777216 and info["max_anchor_error"] == 1
    assert not info["converged"] and info["reason"] == "anchor_precision"
    assert info["field_error_bound"] is None


@pytest.mark.parametrize(
    "source",
    [
        "target",
        "spacing",
        "nodal_weight",
        "row_target",
        "row_coeff",
        "reference",
        "reference_weight",
        "pair_weight",
        "huber_delta",
    ],
)
def test_nonlinear_fp32_budget_checks_original_real_valued_inputs(source):
    from scipy.sparse import csr_matrix

    m = impl()
    shape = (1, 1, 2)
    e = 2.0**-26
    grad, spacing, weight, coefficient, target, delta = 1.0, 1.0, 1.0, 1.0, 1.0, 10.0
    ref, rw, pair = 0.0, 0.0, 0.0
    if source == "target":
        grad += e
    elif source == "spacing":
        spacing += e
    elif source == "nodal_weight":
        grad, target, weight = 2.0, 0.0, 1.0 + e
    elif source == "row_target":
        target += e
    elif source == "row_coeff":
        coefficient += e
    elif source == "reference":
        grad, target, ref, rw = 0.0, 0.0, 3.0 + e, 1.0
    elif source == "reference_weight":
        grad, target, ref, rw = 0.0, 1.0, 2.0, 1.0 + e
    elif source == "pair_weight":
        grad, target, pair = 0.0, 3.0, 1.0 + e
    else:
        grad, target, delta = 0.0, 4.0, 1.0 + e
    gradients = np.zeros((*shape, 3))
    gradients[..., 0] = grad
    rows = m.QuadraticConstraints(csr_matrix([[0.0, coefficient]]), targets=target)
    field, info = m.solve_with_relations(
        gradients,
        np.full(shape, weight),
        spacing=(spacing, 1.0, 1.0),
        fixed=np.array([0.0, np.nan]).reshape(shape),
        reference=np.full(shape, ref),
        reference_weight=rw,
        pairs=[[0, 1]],
        lam=pair,
        constraints=rows,
        robust_delta=delta,
        field_atol=1e-10,
        rtol=1e-4,
        outer_iterations=30,
        dtype="float32",
    )
    # All but the deliberately saturated delta case are inside the quadratic part.
    exact = (weight * grad * spacing + coefficient * target + rw * ref) / (weight + coefficient**2 + rw + pair)
    if source == "huber_delta":
        exact = delta
    error = abs(float(field.ravel()[1]) - exact)
    assert error > 1e-10
    assert not info["converged"] and info["field_error_bound"] >= error
    assert info["max_anchor_error"] == 0


def test_nonlinear_strict_input_rejects_a_hard_value_beyond_binary64_integer_precision():
    from scipy.sparse import csr_matrix

    m = impl()
    shape = (1, 1, 2)
    rows = m.QuadraticConstraints(csr_matrix([[0, 1]]), targets=1)
    with pytest.raises(ValueError, match="represent|binary64|float64|exact"):
        m.solve_with_relations(
            np.zeros((*shape, 3)),
            np.ones(shape),
            constraints=rows,
            robust_delta=1,
            fixed=np.array([2**53 + 1, 0], dtype=np.int64).reshape(shape),
            field_atol=2,
        )


def test_fractional_pairs_and_centered_samples_remain_exactly_relative_in_archives(tmp_path):
    from fractions import Fraction

    from constraint_templates import StencilConstraints

    m = impl()
    a = [[0.173, 0.859, 0.332], [0.999, 0.128, 0.946]]
    b = [[0.823, 0.285, 0.029], [0.616, 0.212, 0.059]]
    grid = [0] * 3, [1] * 3, [2] * 3
    for plain, stencil, want in (
        (m.pair_constraints(a, b, *grid), StencilConstraints.pairs(a, b, *grid), 0),
        (m.consensus_constraints(a, [1, 1], [1, 2], *grid), StencilConstraints.consensus(a, [1, 1], [1, 2], *grid), 1),
    ):
        for i in range(2):
            assert sum(map(Fraction, plain.matrix.getrow(i).data)) == want
        for rows in (plain, stencil):
            path = tmp_path / f"{type(rows).__name__}-{want}.npz"
            rows.save(path)
            restored = type(rows).load(path)
            assert not restored.anchors_constant


def test_positive_physical_sample_corner_cannot_quietly_disappear():
    # Below half a lattice unit, the corner keeps one unit (2**-53) instead of rounding to zero,
    # so a point just off a node stays on its side and the partition of unity stays exact.
    m = impl()
    rows = m.pair_constraints([[1e-20, 0, 0]], [[1, 0, 0]], [0] * 3, [1] * 3, [2] * 3)
    coefficients = rows.matrix.toarray()[0]
    assert coefficients[0] == 1 - 2**-53 and coefficients[1] == 2**-53 - 1
    assert coefficients.sum() == 0


def test_declared_integer_offset_must_survive_coefficient_conversion():
    from scipy.sparse import csr_matrix

    from constraint_templates import StencilConstraints

    data = np.array([[2**53, -(2**53 + 1)]], np.int64)
    for build in (
        lambda: impl().QuadraticConstraints(csr_matrix(data)),
        lambda: StencilConstraints([[0, 1]], data, [1, 1, 2]),
    ):
        with pytest.raises(ValueError, match="represent.*exactly"):
            build()


@pytest.mark.parametrize(
    "values,nodes,expected",
    [
        ([1.0, 2**-54, -1.0], [0, 0, 0], [2**-54, 0.0]),
        ([2**54, 1.0, -(2**54), -1.0], [0, 0, 0, 1], [1.0, -1.0]),
    ],
)
def test_duplicate_nodal_coefficients_preserve_gauge_and_exterior_value(values, nodes, expected):
    from scipy.sparse import coo_matrix, csr_matrix

    from constraint_templates import StencilConstraints

    coo = coo_matrix((values, (np.zeros(len(nodes)), nodes)), shape=(1, 2))
    csr = csr_matrix((values, nodes, [0, len(nodes)]), shape=(1, 2))
    stencil = StencilConstraints([nodes], [values], (1, 1, 2))
    for rows in (
        impl().QuadraticConstraints(coo),
        impl().QuadraticConstraints(csr),
        stencil.restrict([0, 0, 0], [1, 1, 2], lambda _: pytest.fail("no exterior")),
    ):
        np.testing.assert_array_equal(rows.matrix.toarray(), [expected])
        assert rows.anchors_constant == (sum(expected) != 0)
    assert stencil.anchors_constant == (sum(expected) != 0)
    if expected[1]:
        local = stencil.restrict([0, 0, 1], [1, 1, 2], lambda nodes: np.full(len(nodes), 4.0))
        assert local.targets.item() == -4 * expected[0]


def test_duplicate_sum_that_cannot_be_represented_refuses_without_rounding():
    from scipy.sparse import coo_matrix

    from constraint_templates import StencilConstraints

    values = [1.0, 2**-54]
    for build in (
        lambda: impl().QuadraticConstraints(coo_matrix((values, ([0, 0], [0, 0])), shape=(1, 1))),
        lambda: StencilConstraints([[0, 0]], [values], (1, 1, 1)),
    ):
        with pytest.raises(ValueError, match="repeated constraint coefficients"):
            build()


@pytest.mark.parametrize("builder", ["monolithic", "stencil"])
def test_distinct_endpoint_pair_cannot_turn_into_an_empty_row(builder):
    from constraint_templates import StencilConstraints

    make = impl().pair_constraints if builder == "monolithic" else StencilConstraints.pairs
    point = 0.25
    with pytest.raises(ValueError, match="indistinguishable"):
        make([[point, 0, 0]], [[np.nextafter(point, 1), 0, 0]], [0] * 3, [1] * 3, [2] * 3)


@pytest.mark.parametrize("relation", ["huber", "hinge"])
def test_unresolved_offset_cannot_change_a_nonlinear_problem(relation):
    from scipy.sparse import csr_matrix

    m = impl()
    rows = m.QuadraticConstraints(csr_matrix([[1, -1 + 2**-52]]), targets=1)
    options = dict(constraints=rows, robust_delta=1) if relation == "huber" else dict(separation=rows)
    with pytest.raises(ValueError, match="absolute constraint gauge"):
        m.solve_with_relations(np.zeros((1, 1, 2, 3)), np.ones((1, 1, 2)), dtype="float64", **options)


def test_denormal_flushing_cannot_turn_an_absolute_row_into_a_relative_one():
    from scipy.sparse import csr_matrix

    from constraint_templates import StencilConstraints

    # Use the bit pattern so neither Python nor scipy can flush the coefficient
    # while building the test. Check both construction and a later gauge query.
    data = np.array([1, 0xBFF0000000000000, 0x3FF0000000000000], np.uint64).view(np.float64)
    matrix = csr_matrix((data, [0, 1, 2], [0, 3]), shape=(1, 3))
    factories = (
        lambda: impl().QuadraticConstraints(matrix),
        lambda: StencilConstraints([[0, 1, 2]], data[None, :], (1, 1, 3)),
    )
    rows = [factory() for factory in factories]
    for c in rows:
        with pytest.raises(ValueError, match="absolute constraint gauge"):
            c.constant_gauge(np.float64)
    try:
        if not torch.set_flush_denormal(True):
            pytest.skip("the host cannot enable denormal flushing")
        for factory in factories:
            with pytest.raises(ValueError, match="gradual underflow"):
                factory()
        for c in rows:
            with pytest.raises(ValueError, match="gradual underflow"):
                c.constant_gauge(np.float64)
    finally:
        torch.set_flush_denormal(False)
