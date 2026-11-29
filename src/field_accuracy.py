"""Roundoff enclosure of the free quadratic gradient at a delivered field.

This optional CPU check uses outward-rounded binary64 intervals for the grid
and weighted centers. Sparse reductions include a forward-error allowance for
any order of floating-point sums. Arrays and sparse matrices stay linear in
the number of nodes and nonzeros.
"""

import math

import numpy as np
from scipy.sparse import coo_matrix

_EPS = np.finfo(np.float64).eps
_TINY = np.finfo(np.float64).tiny


def _require_gradual_underflow():
    """Reject host arithmetic which flushes nonzero subnormals to zero."""
    # Check with *runtime arithmetic* and inspect the resulting bits: comparisons
    # against a subnormal can themselves treat it as zero under DAZ/FTZ.
    for unsigned, scalar in ((np.uint32, np.float32), (np.uint64, np.float64)):
        least = np.array([1], dtype=unsigned).view(scalar)
        if (least + least).view(unsigned)[0] != 2:
            raise ValueError("numeric checks require gradual underflow; disable denormal flushing")


def declared_float64(value, name):
    """Read a declared objective operand without losing information before certification.

    A binary32/64 array is already exactly representable in binary64. Integer,
    wider floating and mixed sequence inputs must survive a round trip as well.
    """
    if hasattr(value, "detach"):
        cpu = value.detach().cpu()
        # NumPy cannot view bfloat16; widening a floating tensor is exact.
        value = cpu.double().numpy() if cpu.is_floating_point() else cpu.numpy()
    # Mixed Python lists can silently narrow an integer during NumPy's common
    # dtype inference. Keep their individual scalars until the round-trip test.
    source = np.asarray(value, dtype=object if isinstance(value, (list, tuple)) else None)
    if np.iscomplexobj(source):
        raise ValueError(f"{name} must be real")
    try:
        with np.errstate(invalid="ignore", over="ignore"):
            converted = np.asarray(source, dtype=np.float64)
            if source.dtype.kind in "iu":
                preserved = np.array_equal(converted.astype(source.dtype), source)
            elif source.dtype.kind == "f" and source.dtype.itemsize > 8:
                preserved = np.array_equal(converted.astype(source.dtype), source, equal_nan=True)
            elif source.dtype.kind == "O":
                preserved = True
                for before, after in zip(source.flat, converted.flat):
                    if isinstance(before, (int, np.integer)):
                        same = math.isfinite(after) and int(before) == int(after)
                    elif isinstance(before, (float, np.floating)):
                        same = before == after or (np.isnan(before) and np.isnan(after))
                    else:
                        same = isinstance(before, (bool, np.bool_)) and bool(before) == after
                    if not same:
                        preserved = False
                        break
            else:
                preserved = source.dtype.kind in "fb"
    except (ValueError, OverflowError, TypeError) as exc:
        raise ValueError(f"cannot represent declared {name} exactly in float64") from exc
    if not preserved:
        raise ValueError(f"cannot represent declared {name} exactly in float64")
    return converted if converted.flags.writeable else converted.copy()


def outward_field_factor(factor):
    """Allow for the arithmetic used to compute a nonnegative anchoring factor."""
    return math.nextafter(factor * (1 + 16 * _EPS), math.inf) if factor else 0.0


def field_error_upper(factor, residual_upper):
    """Round the product of two upper bounds toward positive infinity."""
    return math.nextafter(factor * residual_upper, math.inf) if factor and residual_upper else 0.0


def _cpu(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _down(value):
    return np.nextafter(value, -np.inf)


def _up(value):
    return np.nextafter(value, np.inf)


def _point(value):
    value = np.asarray(value, dtype=np.float64)
    return value, value


def _add(a, b):
    return _down(a[0] + b[0]), _up(a[1] + b[1])


def _sub(a, b):
    return _down(a[0] - b[1]), _up(a[1] - b[0])


def _scale(a, factor):
    """Multiply by a known nonnegative binary64 scalar or vector."""
    return _down(a[0] * factor), _up(a[1] * factor)


def _mul(a, b):
    # A deliberately unbounded intermediate must never become a finite receipt.
    ends = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return _down(np.minimum.reduce(ends)), _up(np.maximum.reduce(ends))


def _positive_dot(matrix, value):
    """Enclose a CSR product with nonnegative coefficients and signed values."""
    mid = matrix @ value
    size = np.diff(matrix.indptr).astype(np.float64) + 2
    gamma = 8 * size * _EPS
    if (gamma >= 0.25).any():
        raise ArithmeticError("unbounded sparse reduction")
    # Each output has at most k products and k accumulations. The same
    # gamma_(2k) bound applies to the computed sum of absolute products.
    # The factor 8 covers both reductions and rounding in the radius; the
    # additive term covers underflow in products and accumulations.
    magnitude = matrix @ np.abs(value)
    radius = _up(gamma * magnitude + (8 * size) * _TINY)
    return _down(mid - radius), _up(mid + radius)


def _sparse_interval(matrix, vector):
    positive = matrix.tocsr(copy=True)
    negative = positive.copy()
    positive.data = np.maximum(0.0, positive.data)
    negative.data = np.maximum(0.0, -negative.data)
    positive.eliminate_zeros()
    negative.eliminate_zeros()
    lo = _down(_positive_dot(positive, vector[0])[0] - _positive_dot(negative, vector[1])[1])
    hi = _up(_positive_dot(positive, vector[1])[1] - _positive_dot(negative, vector[0])[0])
    return lo, hi


def _row_residual(rows, field):
    matrix = rows.matrix
    misfit = _sub(_point(rows.targets), _sparse_interval(matrix, _point(field.ravel())))
    active = (rows.groups >= 0) & (rows.weights > 0)
    if active.any():
        group = rows.groups[active]
        numerator = _sparse_interval(rows.members, misfit)
        total_lo, total_hi = _positive_dot(rows.members, np.ones(len(rows.weights)))
        if (total_lo[group] <= 0).any():
            raise ArithmeticError("group mass cannot be separated from zero")
        inverse = _down(1 / total_hi[group]), _up(1 / total_lo[group])
        center = _mul((numerator[0][group], numerator[1][group]), inverse)
        misfit[0][active], misfit[1][active] = _sub((misfit[0][active], misfit[1][active]), center)
    return _sparse_interval(matrix.T, _scale(misfit, rows.weights))


def _norm_endpoint(values, upper):
    peak = float(values.max(initial=0))
    if peak == 0:
        return 0.0
    if not math.isfinite(peak):
        return math.inf if upper else 0.0
    # Divide by the peak before squaring, so the sum is >= 1. The conservative
    # gamma also covers division, multiplication and the reduction's roundoff.
    delta = (8 * (values.size + 4)) * _EPS
    if delta >= 0.25:
        raise ArithmeticError("unbounded norm reduction")
    squared = float(np.sum((values / peak) ** 2))
    if upper:
        return float(_up(peak * _up(np.sqrt(_up(squared * (1 + delta))))))
    return max(0.0, float(_down(peak * _down(np.sqrt(_down(squared * (1 - delta)))))))


def _flux_interval(
    operator, target, spacing, field, mask, reference, reference_weight, constraints, nodal_weights, added_interval
):
    x = _cpu(field).astype(np.float64, copy=False)
    g = _cpu(target)
    mask = _cpu(mask)
    weights = None if nodal_weights is None else _cpu(nodal_weights)
    lo, hi = np.zeros_like(x), np.zeros_like(x)
    # Work in Z slabs to limit temporary binary64 arrays on a large volume.
    slab = max(1, (1 << 18) // (x.shape[1] * x.shape[2]))
    for axis in range(3):
        depth = x.shape[0] - (axis == 0)
        if weights is None:
            edge = _cpu(operator.edges[axis][2])
        for start in range(0, depth, slab):
            stop = min(depth, start + slab)
            left, right = [slice(start, stop), slice(None), slice(None)], [slice(start, stop), slice(None), slice(None)]
            if axis == 0:
                right[0] = slice(start + 1, stop + 1)
            else:
                left[axis], right[axis] = slice(None, -1), slice(1, None)
            a, b = tuple(left), tuple(right)
            grad = g[..., 2 - axis]
            mean = _add(_scale(_point(grad[a]), 0.5), _scale(_point(grad[b]), 0.5))
            error = _sub(_scale(mean, spacing[2 - axis]), _sub(_point(x[b]), _point(x[a])))
            if weights is None:
                flux = _scale(error, edge[start:stop])
            else:
                w = _add(_scale(_point(weights[a]), 0.5), _scale(_point(weights[b]), 0.5))
                flux = _mul(error, w)
            lo[a], hi[a] = _sub((lo[a], hi[a]), flux)
            lo[b], hi[b] = _add((lo[b], hi[b]), flux)
    if operator is not None and operator.pairs is not None:
        p, q = map(_cpu, operator.pairs)
        delta = _scale(_sub(_point(x.ravel()[q]), _point(x.ravel()[p])), operator.lam)
        ids = np.arange(len(p))
        incidence = coo_matrix(
            (np.r_[np.ones(len(p)), -np.ones(len(q))], (np.r_[p, q], np.r_[ids, ids])), shape=(x.size, len(p))
        )
        d = _sparse_interval(incidence, delta)
        lo, hi = _add((lo, hi), (d[0].reshape(x.shape), d[1].reshape(x.shape)))
    if reference is not None:
        ref = _scale(_sub(_point(_cpu(reference)), _point(x)), _cpu(reference_weight))
        lo, hi = _add((lo, hi), ref)
    if constraints is not None:
        if not all(hasattr(constraints, key) for key in ("matrix", "weights", "targets", "members", "groups")):
            raise ArithmeticError("missing original constraint rows")
        rows = _row_residual(constraints, x)
        lo, hi = _add((lo, hi), (rows[0].reshape(x.shape), rows[1].reshape(x.shape)))
    if added_interval is not None:
        left, right = (_cpu(a) for a in added_interval)
        if (left > right).any():
            raise ValueError("invalid added residual interval")
        lo, hi = _add((lo, hi), (left, right))
    lo[mask] = hi[mask] = 0
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise ArithmeticError("interval overflow")
    return lo, hi


def _calculate(operator, target, spacing, field, mask, *args):
    if _cpu(mask).all():
        return 0.0, 0.0
    lo, hi = _flux_interval(operator, target, spacing, field, mask, *args)
    lower = np.maximum(0, np.maximum(lo, -hi))
    upper = np.maximum(np.abs(lo), np.abs(hi))
    return _norm_endpoint(lower, False), _norm_endpoint(upper, True)


def flux_norm_bounds(
    operator,
    target,
    spacing,
    field,
    mask,
    *,
    reference=None,
    reference_weight=0.0,
    constraints=None,
    nodal_weights=None,
    added_interval=None,
):
    """Lower and upper L2 norms of the exact free residual of these represented inputs."""
    try:
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            return _calculate(
                operator,
                target,
                spacing,
                field,
                mask,
                reference,
                reference_weight,
                constraints,
                nodal_weights,
                added_interval,
            )
    except ArithmeticError:
        return 0.0, math.inf


def decoded_energy_change_upper(target, weights, spacing, start, end, owned, rows, original_rows=None):
    """Enclose the increase in the unhalved quadratic on the represented crop.

    Outside the owned core the displacement is zero. For the two endpoint free
    residuals the energy change is exactly -(end-start)·(r_start+r_end).
    Original stencil slots supply reactions before exterior folding when available.
    An unbounded or ambiguous computation cannot authorize a move.
    """
    before, after = start[owned], end[owned]
    changed = before != after
    if not changed.any():
        return 0.0
    try:
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            added = original_rows(start, end) if original_rows is not None else (None, None)
            mask = np.ones(start.shape, dtype=bool)
            mask[owned] = ~changed
            residuals = []
            for values, extra in zip((start, end), added):
                lo, hi = _flux_interval(None, target, spacing, values, mask, None, 0, rows, weights, extra)
                residuals.append((lo[owned][changed], hi[owned][changed]))
            displacement = _sub(_point(after[changed]), _point(before[changed]))
            gain = _mul(displacement, _add(*residuals))
            terms = -gain[0]
            # Allow for an arbitrary order in sum and in its sum-of-magnitudes.
            n = terms.size + 2
            gamma = 8 * n * _EPS
            if gamma >= 0.25:
                return math.inf
            radius = _up(gamma * np.sum(np.abs(terms)) + (8 * n) * _TINY)
            upper = float(_up(np.sum(terms) + radius))
            return upper if math.isfinite(upper) else math.inf
    except ArithmeticError:
        return math.inf
