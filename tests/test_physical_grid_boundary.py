import numpy as np
import pytest

from physical_grid import point_stencils


def test_translated_native_nodes_require_only_their_own_support():
    from coherence_pipeline import compile_fibres

    origin = np.array([52375.68, 34888.32, 12985.92])
    h = np.full(3, 8.64)
    shape = (32, 32, 32)
    support = np.ones(shape, bool)
    support[:, :, 30] = False
    for offset in (origin, np.zeros(3)):
        fibres = [
            dict(fibre_id=i, points_xyz=offset + h * np.array([[x, 2, 2], [x, 6, 2]]))
            for i, x in [(1, 31), (2, 25), (3, 30)]
        ]
        _, _, audit = compile_fibres(fibres, offset, h, shape, voxel_mm=0.1, pitch_mm=0.2, support=support)
        assert audit["fibre_ids"] == [1, 2]
        assert audit["unsupported_input_points"] == 2 and audit["unusable_fibres"] == 1
        point = offset + h * np.array([31, 6, 2])
        just_inside = point.copy()
        just_inside[0] = np.nextafter(point[0], -np.inf)
        nodes, coefficients, valid = point_stencils([point, just_inside], offset, h, shape, support)
        assert valid.tolist() == [True, False]
        assert np.count_nonzero(coefficients[0]) == 1
        assert nodes[0, coefficients[0] > 0].item() == np.ravel_multi_index((2, 6, 31), shape)


def test_volume_sampling_agrees_at_physical_final_node_and_rejects_next_float_outside():
    from physical_grid import sample_volume

    origin = np.array([52375.68, 34888.32, 12985.92])
    h = np.full(3, 8.64)
    field = np.zeros((32, 32, 32), np.float32)
    field[-1, -1, -1] = 123.125
    end = origin + h * 31
    np.testing.assert_array_equal(sample_volume(field, end, h, (1, 1, 1), h, origin), [[[123.125]]])
    for axis in range(3):
        p = end.copy()
        p[axis] = np.nextafter(p[axis], np.inf)
        with pytest.raises(ValueError, match="outside"):
            sample_volume(field, p, h, (1, 1, 1), h, origin)


@pytest.mark.parametrize(
    "origin,point,axis,last",
    [
        (
            [22567.68, 33315.840000000004, 14791.68],
            [23137.920000000002, 33795.06780029992, 15080.501872644045],
            0,
            33,
        ),
        (
            [23086.08, 33315.840000000004, 14791.68],
            [23144.457887893528, 33769.60688689749, 15327.36],
            2,
            31,
        ),
    ],
)
def test_real_175a_boundary_keeps_exact_value_and_support(origin, point, axis, last):
    shape = (32, 34, 34)
    spacing = np.full(3, 17.28)
    assert (np.array(point) - origin)[axis] / spacing[axis] > last
    support = np.ones(shape, dtype=bool)
    # The preceding plane has zero interpolation weight at the final node.
    plane = [slice(None)] * 3
    plane[2 - axis] = -2
    support[tuple(plane)] = False
    nodes, weights, valid = point_stencils([point], origin, spacing, shape, support)
    assert valid.tolist() == [True]
    assert (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(1), [1], atol=1e-15, rtol=0)
    ramp = np.indices(shape)[2 - axis].ravel()
    np.testing.assert_allclose((ramp[nodes] * weights).sum(1), [last], atol=1e-13, rtol=0)
    plane[2 - axis] = -1
    support[tuple(plane)] = False
    assert not point_stencils([point], origin, spacing, shape, support)[2][0]


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("upper", [False, True])
def test_one_representable_step_outside_physical_boundary_is_rejected(axis, upper):
    origin = np.array([22567.68, 33315.840000000004, 14791.68])
    spacing = np.full(3, 17.28)
    shape = (32, 34, 34)
    high = origin + (np.array(shape)[::-1] - 1) * spacing
    point = origin + spacing
    point[axis] = np.nextafter(high[axis] if upper else origin[axis], np.inf if upper else -np.inf)
    _, weights, valid = point_stencils([point], origin, spacing, shape)
    assert valid.tolist() == [False]
    assert not weights.any()


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_boundary_points_remain_invalid(value):
    _, weights, valid = point_stencils([[value, 1, 1]], [0] * 3, [1] * 3, (3, 3, 3))
    assert valid.tolist() == [False]
    assert not weights.any()


def test_imported_stride_172_8um_pair_retains_exact_final_node():
    from field_constraints import pair_constraints

    origin = np.array([137.8, 254.0, 364.8])
    spacing = np.full(3, 172.8)
    end = np.array([[656.2, 599.6, 1056.0]])
    assert ((end - origin) / spacing)[0, 0] > 3
    rows = pair_constraints([[397.0, 599.6, 1056.0]], end, origin, spacing, (6, 6, 4))
    # X ramp: 1.5 at the first endpoint, exactly 3 at the final node.
    ramp = np.indices((6, 6, 4))[2].ravel()
    np.testing.assert_allclose(rows.matrix @ ramp, [-1.5], atol=1e-14, rtol=0)


@pytest.mark.parametrize("dtype", [None, np.float32])
def test_nearest_uses_physical_midpoint_despite_coordinate_cancellation(dtype):
    from physical_grid import sample_volume

    src = np.array([[[255, 0]]], np.uint8)
    for point, expected in [(-(2.0**-54), 255), (0, 0), (2.0**-54, 0)]:
        result = sample_volume(src, [point, 0, 0], [1] * 3, [1] * 3, [2, 1, 1], [-1, 0, 0], order=0, dtype=dtype)
        assert result.item() == expected


def test_nearest_compares_to_exact_nonrepresentable_midpoint_at_later_voxels():
    from fractions import Fraction

    from physical_grid import sample_volume

    src = np.arange(8, dtype=np.uint64).reshape(1, 1, -1)
    origin, step = -3.0, float(np.nextafter(2.0, np.inf))
    # The midpoint between voxels 6 and 7 does not fit in binary64.
    midpoint = Fraction(origin) + Fraction(13, 2) * Fraction(step)
    middle = float(midpoint)
    for point in [np.nextafter(middle, -np.inf), middle, np.nextafter(middle, np.inf)]:
        result = sample_volume(src, [point, 0, 0], [1] * 3, [1] * 3, [step, 1, 1], [origin, 0, 0], order=0, dtype=None)
        assert result.item() == (6 if Fraction(point) < midpoint else 7)


def test_native_nearest_keeps_exact_integer_crop_bounds_at_large_offsets():
    from physical_grid import sample_volume

    class IndexVolume:
        shape = (1, 1, 2**53 + 10)

        def __getitem__(self, slices):
            x = slices[-1]
            return np.arange(x.start, x.stop, dtype=np.uint64).reshape(1, 1, -1)

    result = sample_volume(IndexVolume(), [2**53, 0, 0], [1] * 3, [1] * 3, [1] * 3, [-1, 0, 0], order=0, dtype=None)
    assert result.item() == 2**53 + 1


@pytest.mark.parametrize("first,expected", [(np.nextafter(0.25, 0), 255), (0.25, 0), (np.nextafter(0.25, 1), 0)])
def test_destination_affine_sum_selects_same_ct_voxel_for_volume_and_face(first, expected):
    from physical_grid import sample_volume

    ct = np.array([[[255, 0]]], np.uint8)
    args = dict(origin_xyz=[first, 0, 0], spacing_xyz=[0.25, 1, 1], source_spacing_xyz=[1] * 3, order=0, dtype=None)
    full = sample_volume(ct, shape_zyx=[1, 1, 2], **args)
    reads = []
    face = sample_volume(ct, shape_zyx=[1, 1, 1], start_zyx=[0, 0, 1], receipts=reads, **args)
    assert face.item() == full[0, 0, 1] == expected
    assert reads[0]["crop_hi_zyx"][2] - reads[0]["crop_lo_zyx"][2] == 1


@pytest.mark.parametrize(
    "origin,spacing,start,native_origin",
    [(np.nextafter(0.25, 1), 0.75, 1, 0), (np.nextafter(0.25, 0), 0.25, 1, 0.5)],
)
def test_nearest_rejects_exact_outside_even_if_float_point_rounds_to_endpoint(origin, spacing, start, native_origin):
    from physical_grid import sample_volume

    with pytest.raises(ValueError, match="outside source support"):
        sample_volume(
            np.ones((1, 1, 2)),
            [origin, 0, 0],
            [spacing, 1, 1],
            [1] * 3,
            [1] * 3,
            [native_origin, 0, 0],
            order=0,
            dtype=None,
            start_zyx=[0, 0, start],
        )
