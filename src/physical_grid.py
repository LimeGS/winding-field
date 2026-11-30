"""Physical XYZ grids over ZYX arrays, with no implicit resize or edge clamping."""

import hashlib
import itertools
import math

import numpy as np
from scipy.ndimage import map_coordinates


def _node_indices(points, origin, spacing):
    """Recognize canonical world coordinates exactly, without admitting adjacent floats."""
    with np.errstate(invalid="ignore", over="ignore"):
        grid = (points - origin) / spacing
        nearest = np.rint(grid)
        world_node = origin + nearest * spacing
        at_node = points == world_node
        # If division erases an actual displacement, retain which side of the node it lies on.
        neighboring = (grid == nearest) & ~at_node
        result = np.where(at_node, nearest, grid)
        if neighboring.any():
            toward = np.where(points < world_node, -np.inf, np.inf)
            np.nextafter(nearest, toward, out=result, where=neighboring)
        return result


def point_stencils(xyz, origin_xyz, spacing_xyz, shape_zyx, support=None):
    """Flat ZYX nodes and positive trilinear weights, no outside clamping.

    At the final node the preceding cell gives the exact boundary value. Only
    nodes with nonzero coefficients require support; invalid rows carry zero weights.
    """
    xyz = np.asarray(xyz, float)
    origin = np.asarray(origin_xyz, float)
    h = np.asarray(spacing_xyz, float)
    shape = np.asarray(shape_zyx)
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or origin.shape != (3,)
        or h.shape != (3,)
        or shape.shape != (3,)
        or shape.dtype.kind not in "iu"
        or (shape < 2).any()
        or not np.isfinite([origin, h]).all()
        or (h <= 0).any()
    ):
        raise ValueError("invalid physical XYZ grid/stencil input")
    if support is not None and (support.shape != tuple(shape) or support.dtype.kind != "b"):
        raise ValueError("support must be a matching boolean array")
    grid = _node_indices(xyz, origin, h)
    last = shape[::-1] - 1
    valid = np.isfinite(grid).all(1) & (xyz >= origin).all(1) & (xyz <= origin + last * h).all(1)
    # Validate physical bounds first: division can round an exact boundary past the last node.
    grid = np.clip(grid, 0, last)
    base = np.zeros_like(grid, dtype=np.int64)
    base[valid] = np.minimum(np.floor(grid[valid]).astype(int), shape[::-1] - 2)
    fraction = np.where(valid[:, None], grid - base, 0)
    nodes = []
    weights = []
    for corner in itertools.product((0, 1), repeat=3):
        q = base + corner
        node = np.ravel_multi_index(q[:, ::-1].T, shape)
        w = np.prod(np.where(corner, fraction, 1 - fraction), axis=1)
        if support is not None:
            valid &= (w == 0) | support.ravel()[node]
        nodes.append(node)
        weights.append(w)
    nodes = np.stack(nodes, axis=1)
    weights = np.stack(weights, axis=1)
    weights[~valid] = 0
    return nodes, weights, valid


def constraint_stencils(xyz, origin_xyz, spacing_xyz, shape_zyx, support=None):
    """Trilinear observation coefficients with an exact partition of unity in binary64.

    Round corners to a common 2**-53 lattice. Assign the shortfall to the
    largest corner using integer arithmetic. Differences at shared nodes are
    then exactly representable too, including after serialization.
    """
    nodes, weights, valid = point_stencils(xyz, origin_xyz, spacing_xyz, shape_zyx, support)
    scale = 2**53
    units = np.rint(weights * scale).astype(np.int64)
    # A positive corner below half a lattice unit keeps one unit instead of vanishing: a point
    # one ulp from a node plane (a physical boundary, a nextafter endpoint) stays on its side.
    units[(weights > 0) & (units == 0)] = 1
    units[np.arange(len(units)), np.argmax(weights, axis=1)] += valid.astype(np.int64) * scale - units.sum(axis=1)
    normalized = units / scale
    # Bound the change even at the compensating corner. At a shared node the
    # difference of two normalized samples can thus change by at most 16 units.
    if np.any(np.abs(normalized - weights) > 8 / scale):
        raise ValueError("constraint interpolation normalization exceeds eight binary64 lattice units")
    return nodes, normalized, valid


def check_pair_resolution(a_xyz, b_xyz, empty):
    """A point difference can vanish after two separately rounded interpolations."""
    if np.any(empty & np.any(np.asarray(a_xyz) != np.asarray(b_xyz), axis=1)):
        raise ValueError("distinct constraint endpoints have indistinguishable interpolation weights")


def grid_shape(lo_xyz, hi_xyz, spacing_xyz, shape_zyx=None):
    lo, hi, spacing = (np.asarray(a, float) for a in (lo_xyz, hi_xyz, spacing_xyz))
    if any(a.shape != (3,) for a in (lo, hi, spacing)) or not np.isfinite([lo, hi, spacing]).all():
        raise ValueError("expected finite XYZ vectors")
    if (hi <= lo).any() or (spacing <= 0).any():
        raise ValueError("nonpositive extent/spacing")
    if shape_zyx is not None:
        shape = np.asarray(shape_zyx)
        if shape.shape != (3,) or shape.dtype.kind not in "iu" or (shape < 1).any():
            raise ValueError("declared shape must contain positive integer ZYX dimensions")
        expected_hi = lo + shape[::-1] * spacing
        tolerance = 4 * np.spacing(np.maximum(np.abs(hi), np.abs(expected_hi)))
        if not np.isfinite(expected_hi).all() or (np.abs(hi - expected_hi) > tolerance).any():
            raise ValueError("declared shape disagrees with physical bounds")
        return tuple(int(v) for v in shape)
    extent = (hi - lo) / spacing
    nearest = np.rint(extent)
    near_integer = (nearest >= 1) & (np.abs(extent - nearest) <= 4 * np.spacing(np.maximum(np.abs(nearest), 1)))
    extent = np.where(near_integer, nearest, extent)
    return tuple(int(v) for v in np.ceil(extent)[::-1])


def _nearest_indices(origin, spacing, start, length, source_origin, source_spacing, size):
    """Map both affine lattices exactly; the higher native index owns a midpoint tie."""
    ratios = [value.as_integer_ratio() for value in (origin, spacing, source_origin, source_spacing)]
    # IEEE denominators are powers of two. A shared denominator gives integer
    # world coordinates without rounding either destination or source nodes.
    scale = max(d for _, d in ratios)
    origin, spacing, source_origin, source_spacing = (n * (scale // d) for n, d in ratios)
    offset = origin + int(start) * spacing - source_origin
    length = int(length)
    if offset < 0 or offset + (length - 1) * spacing > (int(size) - 1) * source_spacing:
        raise ValueError("requested grid extends outside source support")
    first = 2 * offset + source_spacing
    step = 2 * spacing
    divisor = 2 * source_spacing
    return np.fromiter(((first + i * step) // divisor for i in range(length)), dtype=np.intp, count=length)


def _source_crop(
    volume,
    origin_xyz,
    spacing_xyz,
    shape_zyx,
    source_spacing_xyz,
    source_origin_xyz,
    receipts,
    *,
    nearest=False,
    start_zyx=(0, 0, 0),
):
    """Read the enclosing native crop and return indices per destination axis (ZYX)."""
    if nearest:
        from field_accuracy import _require_gradual_underflow

        _require_gradual_underflow()
    origin, spacing, src_spacing, src_origin = (
        np.asarray(a, float) for a in (origin_xyz, spacing_xyz, source_spacing_xyz, source_origin_xyz)
    )
    if any(a.shape != (3,) for a in (origin, spacing, src_spacing, src_origin)):
        raise ValueError("expected XYZ vectors")
    if (
        not np.isfinite([origin, spacing, src_spacing, src_origin]).all()
        or (spacing <= 0).any()
        or (src_spacing <= 0).any()
    ):
        raise ValueError("invalid physical grid")
    shape = np.asarray(shape_zyx)
    if shape.shape != (3,) or shape.dtype.kind not in "iu" or (shape < 1).any():
        raise ValueError("invalid ZYX shape")
    start = np.asarray(start_zyx)
    if start.shape != (3,) or start.dtype.kind not in "iu" or (start < 0).any():
        raise ValueError("invalid ZYX destination grid offset")
    axes = []
    for i, length in enumerate(shape):
        a = 2 - i
        if nearest:
            axes.append(
                _nearest_indices(
                    origin[a], spacing[a], start[i], length, src_origin[a], src_spacing[a], volume.shape[i]
                )
            )
        else:
            points = origin[a] + (start[i] + np.arange(length)) * spacing[a]
            high = src_origin[a] + (volume.shape[i] - 1) * src_spacing[a]
            if not np.isfinite(points).all() or points[0] < src_origin[a] or points[-1] > high:
                raise ValueError("requested grid extends outside source support")
            axes.append(np.clip(_node_indices(points, src_origin[a], src_spacing[a]), 0, volume.shape[i] - 1))
    lo = np.array([int(axis[0]) for axis in axes])
    hi = [math.ceil(axis[-1].item()) + 1 for axis in axes]
    crop = _read_crop(volume, lo, hi, src_spacing, receipts)
    return crop, tuple(axis - a for axis, a in zip(axes, lo)), lo


def _read_crop(volume, lo, hi, src_spacing, receipts):
    crop = np.asarray(volume[tuple(slice(int(a), b) for a, b in zip(lo, hi))])
    if receipts is not None:
        digest = hashlib.sha256()
        for plane in crop:
            digest.update(np.ascontiguousarray(plane))
        receipts.append(
            dict(
                source_shape_zyx=list(volume.shape),
                crop_lo_zyx=lo.tolist(),
                crop_hi_zyx=[int(b) for b in hi],
                source_spacing_xyz=src_spacing.tolist(),
                dtype=str(crop.dtype),
                crop_sha256=digest.hexdigest(),
            )
        )
    return crop


def _sample_axes(crop, axes, order, dtype=np.float32):
    shape = tuple(len(a) for a in axes)
    if dtype == np.float64 and (crop.dtype.kind in "iu" and crop.dtype.itemsize > 4 or crop.dtype.itemsize > 8):
        from field_accuracy import declared_float64

        crop = declared_float64(crop, "reference samples")
    if order in (0, 1) and all(np.all(axis == np.rint(axis)) for axis in axes):
        return crop[np.ix_(*(axis.astype(np.intp) for axis in axes))].astype(dtype, copy=False)
    if crop.dtype.kind == "f" and crop.dtype.itemsize not in (4, 8):
        crop = crop.astype(dtype)  # ndimage does not accept float16 or longdouble.
    # A single plane of coordinates bounds temporary memory and preserves corrected node positions.
    coords = np.empty((3, *shape[1:]), float)
    coords[1] = axes[1][:, None]
    coords[2] = axes[2][None, :]
    result = np.empty(shape, dtype)
    for z, value in enumerate(axes[0]):
        coords[0].fill(value)
        map_coordinates(crop, coords, output=result[z], order=order, mode="constant", cval=np.nan, prefilter=False)
    return result


def sample_volume(
    volume,
    origin_xyz,
    spacing_xyz,
    shape_zyx,
    source_spacing_xyz,
    source_origin_xyz=(0, 0, 0),
    order=1,
    receipts=None,
    *,
    dtype=np.float32,
    start_zyx=(0, 0, 0),
):
    if dtype is None and order != 0:
        raise ValueError("native dtype sampling requires nearest neighbours")
    crop, axes, _ = _source_crop(
        volume,
        origin_xyz,
        spacing_xyz,
        shape_zyx,
        source_spacing_xyz,
        source_origin_xyz,
        receipts,
        nearest=order == 0,
        start_zyx=start_zyx,
    )
    if dtype is None:
        # Gather native values directly. Even with integer output, ndimage can
        # round a 64-bit intensity through double at a fractional coordinate.
        result = crop[np.ix_(*axes)]
    else:
        result = _sample_axes(crop, axes, order, dtype)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite sampled volume")
    return result
