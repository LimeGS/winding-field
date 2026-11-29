import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

spec = importlib.util.spec_from_file_location(
    "compare_schwarz_tiles", Path(__file__).with_name("compare_schwarz_tiles.py")
)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def test_external_surface_metric_counts_missing_and_measures_a_subvoxel_shift():
    _, y, x = np.indices((9, 9, 17))
    # A tilted prediction is exact at the phase anchor and off by 0.5 voxel at y=4.
    field = 7 + (x - y / 8) / 4
    observed = np.ones(field.shape, bool)
    observed[6] = False
    meta = dict(frame="analytic", source=dict(metadata_sha256="data-sha"), spacing_xyz=[1] * 3, origin_xyz=[0] * 3)

    def row(xyz, level):
        return dict(xyz_um=xyz, level=level, normal_xyz=[1, 0, 0], half_gap_um=2)

    case = dict(
        schema="winding-surface-points-v1",
        frame="analytic",
        ct_metadata_sha256="data-sha",
        provenance="independent analytic planes X=4k in unit voxels",
        sign=1,
        anchor=dict(xyz_um=[0, 0, 0], level=0),
        samples=[row([4, 4, 4], 1), row([8, 4, 6], 2), row([4, 4, 45], 1)],
    )
    result = comparison.surface_errors(field, observed, meta, case)
    assert result["crossings_covered"] == result["phase_covered"] == 1
    assert result["crossing_coverage"] == result["within_half_gap_fraction_all"] == pytest.approx(1 / 3)
    assert result["p95_distance_vox_on_crossings"] == pytest.approx(0.5)
    assert result["p95_distance_over_half_gap_on_crossings"] == pytest.approx(0.25)
    assert result["winding_class_mismatches"] == 0
    # The deliberately wrong layer is four voxels away, outside the two-voxel half-gap.
    wrong = comparison.surface_errors(field, observed, meta, dict(case, samples=[row([4, 0, 4], 2)]))
    assert wrong["winding_class_mismatches"] == 1
    assert wrong["p95_distance_vox_on_crossings"] == pytest.approx(4)
    assert wrong["within_half_gap_fraction_all"] == 0
    with pytest.raises(ValueError, match="frame"):
        comparison.surface_errors(field, observed, meta, dict(case, frame="another scan"))


def test_two_residuals_distinguish_an_arbitrary_offset_from_error_in_the_anchored_system():
    laplace = sparse.csr_matrix([[1.0, -1.0], [-1.0, 1.0]])
    ref = np.array([0.0, 1.0])
    seen = np.ones(2, bool)
    rhs = laplace @ ref
    free = np.array([False, True])
    exact = comparison.errors(ref, seen, ref, seen, laplace, rhs, free, 1.0)
    assert all(comparison.numerical_checks(exact, "absolute").values())
    metrics = comparison.errors(ref + 100, seen, ref, seen, laplace, rhs, free, 1.0)
    assert metrics["reference_pin_error_turns"] == metrics["raw_max_abs_turns"] == 100
    assert metrics["relative_global_residual"] == metrics["aligned_p95_abs_turns"] == 0
    assert metrics["relative_dirichlet_residual_without_shift"] == 100
    assert all(comparison.numerical_checks(metrics, "shape").values())
    assert comparison.numerical_checks(metrics, "absolute") == dict(
        coverage=True, raw_max=False, pin=False, residual=False
    )
    # Even a pin outside the expected observations must have the prescribed stored value.
    only_free = comparison.errors(ref + [100, 0], free, ref, free, laplace, rhs, free, 1.0)
    assert comparison.numerical_checks(only_free, "absolute") == dict(
        coverage=True, raw_max=True, pin=False, residual=True
    )
    zero = comparison.errors(ref * 0, seen, ref * 0, seen, laplace, rhs * 0, free, 0.0)
    assert zero["absolute_global_residual"] == 0
    assert zero["relative_global_residual"] is None
    assert not comparison.numerical_checks(zero, "absolute")["residual"]


def test_reference_with_integer_pin_keeps_fractional_free_solution():
    laplace = sparse.csr_matrix([[1.0, -1.0], [-1.0, 1.0]])
    solution, _, _ = comparison.solve_reference(laplace, np.array([-0.25, 0.25]), (2,), dict(index_zyx=[0], value=0))
    np.testing.assert_array_equal(solution, [0, 0.25])
