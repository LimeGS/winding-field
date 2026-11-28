"""Two-level Schwarz with flexible CG solves the solve_field system, only faster in sweeps."""

import numpy as np
import pytest

from field_schwarz import solve_schwarz, trilinear_prolongation
from field_solver import solve_field


def _problem(shape=(24, 16, 16), seed=0, pairs=True):
    rng = np.random.default_rng(seed)
    z, y, x = np.indices(shape)
    r = np.hypot(y - shape[1] / 2 + 0.5, x - shape[2] / 2 + 0.5)
    sheets = (np.abs(r / 3 - np.round(r / 3)) < 0.3) & (rng.random(shape) > 0.2)
    weights = np.where(sheets, 1.0, 1e-3)
    target = np.zeros((*shape, 3))
    target[..., 0] = (x - shape[2] / 2) / np.maximum(r, 1e-6) / 3
    target[..., 1] = (y - shape[1] / 2) / np.maximum(r, 1e-6) / 3
    target += 0.05 * rng.standard_normal(target.shape)
    if not pairs:
        return target, weights, None
    # Short pairs on the sheets, some crossing core and crop boundaries.
    start = rng.choice(np.flatnonzero(sheets), size=sheets.size // 40)
    zz, yy, xx = np.unravel_index(start, shape)
    offset = rng.integers(-2, 3, size=(3, start.size))
    end = np.ravel_multi_index(tuple(np.clip(c + o, 0, n - 1) for c, o, n in zip((zz, yy, xx), offset, shape)), shape)
    return target, weights, np.stack([start, end], 1)


def _reference(target, weights, pairs, lam, fixed=None):
    field, info = solve_field(
        target, weights, pairs=pairs, lam=lam, fixed=fixed, dtype="float64", rtol=1e-12, maxiter=100000
    )
    assert info["converged"]
    return field


def test_trilinear_prolongation_is_a_partition_of_unity_and_exact_for_linear_fields():
    shape = (9, 7, 5)
    p = trilinear_prolongation(shape, 3)
    np.testing.assert_allclose(np.asarray(p.sum(axis=1)).ravel(), 1.0)
    coarse_axes = [np.unique(np.append(np.arange(0, n, 3), n - 1)) for n in shape]
    cz, cy, cx = np.meshgrid(*coarse_axes, indexing="ij")
    z, y, x = np.indices(shape)
    np.testing.assert_allclose(p @ (2 * cz - cy + 0.5 * cx).ravel(), (2 * z - y + 0.5 * x).ravel(), atol=1e-12)


def test_single_tile_is_the_global_solve():
    target, weights, pairs = _problem((10, 8, 9))
    expected = _reference(target, weights, pairs, 10.0)
    field, info = solve_schwarz(
        target,
        weights,
        pairs=pairs,
        lam=10.0,
        chunk=16,
        halo=0,
        coarse_factor=None,
        rtol=1e-9,
        local_preconditioner="jacobi",
    )
    assert info["converged"] and info["tiles"] == 1 and info["sweeps"] == 1
    np.testing.assert_allclose(field, expected, atol=1e-7)


@pytest.mark.parametrize("kind", ["trilinear", "aggregation"])
def test_two_level_schwarz_reaches_the_global_solution(kind):
    target, weights, pairs = _problem()
    expected = _reference(target, weights, pairs, 10.0)
    field, info = solve_schwarz(
        target,
        weights,
        pairs=pairs,
        lam=10.0,
        chunk=8,
        halo=2,
        coarse_factor=4,
        coarse_kind=kind,
        rtol=1e-9,
        maxiter=40,
        local_preconditioner="jacobi",
    )
    assert info["converged"], info["residual_history"]
    assert info["tiles"] == 12 and info["coarse"]["kind"] == kind
    assert info["local"]["nonconverged"] == 0
    np.testing.assert_allclose(field, expected, atol=1e-5)


def test_coarse_level_cuts_sweeps():
    target, weights, _ = _problem(pairs=False)
    options = dict(chunk=8, halo=2, rtol=1e-8, maxiter=60, local_preconditioner="jacobi")
    _, one = solve_schwarz(target, weights, coarse_factor=None, **options)
    _, two = solve_schwarz(target, weights, coarse_factor=4, **options)
    assert two["converged"]
    assert two["sweeps"] < one["sweeps"] or not one["converged"]


def test_fixed_nodes_are_exact_and_gauge_is_reported():
    target, weights, pairs = _problem()
    fixed = np.full(weights.shape, np.nan)
    fixed[0] = 1.25
    fixed[-1, :, :4] = -3.0
    expected = _reference(target, weights, pairs, 10.0, fixed)
    field, info = solve_schwarz(
        target,
        weights,
        pairs=pairs,
        lam=10.0,
        fixed=fixed,
        chunk=8,
        halo=2,
        coarse_factor=4,
        rtol=1e-9,
        maxiter=40,
        local_preconditioner="jacobi",
    )
    assert info["converged"] and info["gauge"] == dict(kind="fixed", count=int(np.isfinite(fixed).sum()))
    assert np.array_equal(field[np.isfinite(fixed)], fixed[np.isfinite(fixed)])
    np.testing.assert_allclose(field, expected, atol=1e-5)


def test_restricted_writes_stay_available():
    target, weights, _ = _problem(pairs=False)
    expected = _reference(target, weights, None, 0.0)
    field, info = solve_schwarz(
        target,
        weights,
        chunk=8,
        halo=2,
        coarse_factor=4,
        rtol=1e-9,
        maxiter=60,
        restricted=True,
        local_preconditioner="jacobi",
    )
    assert info["converged"]
    np.testing.assert_allclose(field, expected, atol=1e-5)


@pytest.mark.parametrize(
    "options",
    [
        dict(chunk=0, halo=1),
        dict(chunk=4, halo=-1),
        dict(chunk=4, halo=0),
        dict(chunk=4, halo=1, coarse_factor=1),
        dict(chunk=4, halo=1, maxiter=-1),
        dict(chunk=4, halo=1, rtol=0.0),
        dict(chunk=4, halo=1, coarse_kind="spectral"),
    ],
)
def test_invalid_arguments_are_rejected(options):
    target, weights, _ = _problem((8, 8, 8), pairs=False)
    with pytest.raises(ValueError):
        solve_schwarz(target, weights, local_preconditioner="jacobi", **options)


def test_amg_coarse_solve_and_progress_callback():
    target, weights, _ = _problem(pairs=False)
    expected = _reference(target, weights, None, 0.0)
    seen = []
    field, info = solve_schwarz(
        target,
        weights,
        chunk=8,
        halo=2,
        coarse_factor=2,
        direct_coarse_limit=0,
        rtol=1e-8,
        maxiter=40,
        local_preconditioner="jacobi",
        callback=seen.append,
    )
    assert info["converged"] and info["coarse"]["method"] == "amg-pcg"
    assert [event["iteration"] for event in seen] == list(range(1, info["iterations"] + 1))
    np.testing.assert_allclose(field, expected, atol=1e-4)


def test_reused_local_workspaces_give_the_same_field():
    target, weights, pairs = _problem()
    options = dict(
        pairs=pairs, lam=10.0, chunk=8, halo=2, coarse_factor=4, rtol=1e-9, maxiter=40, local_preconditioner="amg"
    )
    fresh, a = solve_schwarz(target, weights, reuse_local=False, **options)
    reused, b = solve_schwarz(target, weights, reuse_local=True, **options)
    assert a["converged"] and b["converged"] and a["iterations"] == b["iterations"]
    np.testing.assert_allclose(reused, fresh, atol=1e-7)


@pytest.mark.parametrize(
    "damage",
    [
        {"weights": [[[0.0, 1.0]]]},
        {"weights": [[[1.0, np.inf]]]},
        {"target_xyz": np.zeros((1, 1, 2, 3), complex)},
        {"spacing_xyz": (1, -1, 1)},
        {"spacing_xyz": (1, 1)},
        {"pairs": [0, 1]},
        {"pairs": [[0.4, 1.0]]},
        {"pairs": [[True, False]]},
        {"lam": -1},
        {"local_maxiter": -1},
        {"local_rtol": np.nan},
        {"field_atol": np.inf},
        {"local_preconditioner": "unknown"},
        {"coarse_kind": "other"},
        {"direct_coarse_limit": -1},
        {"initial": np.zeros((2, 1, 1))},
        {"initial": [[[np.nan, 0.0]]]},
        {"restricted": 1},
        {"reuse_local": "yes"},
        {"callback": True},
    ],
)
def test_invalid_data_and_settings_rejected_at_a_stationary_initial_field(damage):
    kwargs = dict(
        target_xyz=np.zeros((1, 1, 2, 3)), weights=np.ones((1, 1, 2)), chunk=2, halo=0, maxiter=0, coarse_factor=None
    )
    with pytest.raises(ValueError):
        solve_schwarz(**(kwargs | damage))


@pytest.mark.parametrize("weight", [1e-200, 1.0, 1e200])
@pytest.mark.parametrize("with_pair", [False, True])
def test_relative_residual_and_field_budget_are_invariant_to_uniform_weights(weight, with_pair):
    g = np.zeros((1, 1, 2, 3))
    g[..., 0] = 1
    options = dict(chunk=2, halo=0, coarse_factor=None, local_preconditioner="jacobi", rtol=1e-6)
    if with_pair:
        options.update(pairs=[[0, 1]], lam=weight)
    field, receipt = solve_schwarz(g, np.full(g.shape[:3], weight), maxiter=0, **options)
    assert not receipt["converged"] and receipt["reason"] == "maxiter"
    assert receipt["relative_residual"] == pytest.approx(1)
    assert receipt["residual_scale"] / weight == pytest.approx(1)
    assert receipt["residual_norm"] / weight == pytest.approx(1)
    assert receipt["sweeps"] == receipt["local"]["local_solves"] == 0
    assert receipt["convergence_criterion"] == "residual"
    field, receipt = solve_schwarz(g, np.full(g.shape[:3], weight), field_atol=1e-12, maxiter=3, **options)
    assert receipt["converged"] and receipt["field_error_bound"] <= 1e-12
    assert receipt["convergence_criterion"] == "residual_and_field_error_bound"
    np.testing.assert_allclose(field.ravel(), [0, 0.5 if with_pair else 1.0], rtol=0, atol=1e-12)


def test_report_uses_recomputed_residual_and_does_not_spend_an_extra_sweep():
    rng = np.random.default_rng(0)
    shape = (3, 3, 6)
    weight = rng.uniform(0.5, 2, shape)
    target = rng.normal(size=(*shape, 3))
    for rtol, budget in ((2e-16, 8), (1e-14, 1)):
        _, info = solve_schwarz(
            target,
            weight,
            chunk=3,
            halo=1,
            coarse_factor=2,
            local_rtol=1e-17,
            local_preconditioner="jacobi",
            rtol=rtol,
            maxiter=budget,
        )
        assert info["sweeps"] <= budget
        assert info["relative_residual"] == info["residual_history"][-1]
        assert info["converged"] == (info["relative_residual"] <= rtol)
        assert (info["reason"] == "converged") == info["converged"]


def test_absolute_field_gate_uses_edge_misfit_of_returned_field_at_a_large_anchor():
    g = np.zeros((1, 1, 2, 3))
    g[..., 0] = 1
    fixed = np.array([[[2.0**54, np.nan]]])
    _, receipt = solve_schwarz(
        g,
        np.ones(g.shape[:-1]),
        fixed=fixed,
        chunk=2,
        halo=0,
        coarse_factor=None,
        local_preconditioner="jacobi",
        field_atol=0.1,
    )
    assert not receipt["converged"] and receipt["reason"] == "field_accuracy"
    assert receipt["field_residual_norm"] == 1
    assert receipt["field_error_bound"] >= 1


def test_rounded_observation_mean_cannot_certify_zero_field_error():
    big = 2.0**54
    g = np.zeros((1, 1, 2, 3))
    g[0, 0, :, 0] = [2.0, 2 * big]
    # The exact target increment is big+1; adding the prescribed -big gives free value 1.
    field, receipt = solve_schwarz(
        g,
        np.ones(g.shape[:-1]),
        fixed=[[[-big, np.nan]]],
        initial=[[[-big, 0.0]]],
        chunk=2,
        halo=0,
        coarse_factor=None,
        local_preconditioner="jacobi",
        field_atol=0.01,
        maxiter=0,
    )
    assert not receipt["converged"]
    assert receipt["field_error_bound"] >= abs(field[0, 0, 1] - 1.0)
    assert receipt["field_residual_upper"] >= 1.0


def test_field_gate_checks_prescribed_integer_before_float64_conversion():
    options = dict(chunk=2, halo=0, coarse_factor=None, maxiter=0, field_atol=1e-6)
    target, weights = np.zeros((1, 1, 1, 3)), np.ones((1, 1, 1))
    with pytest.raises(ValueError, match=r"declared fixed exactly in float64"):
        solve_schwarz(target, weights, fixed=[[[2**53 + 1]]], **options)
    field, receipt = solve_schwarz(target, weights, fixed=[[[2**53 + 2]]], **options)
    assert int(field.item()) == 2**53 + 2
    assert receipt["converged"] and receipt["max_anchor_error"] == receipt["field_error_bound"] == 0
