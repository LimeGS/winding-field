"""Physical sample constraints, eliminated segment means, exact tile restriction."""

import hashlib
import math
import warnings
from copy import copy
from itertools import chain

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.sparse import coo_matrix, csr_matrix, vstack

from field_accuracy import _require_gradual_underflow, declared_float64, field_error_upper, outward_field_factor
from physical_grid import check_pair_resolution, constraint_stencils


def checked_integers(value: ArrayLike) -> NDArray[np.int64]:
    raw = np.asarray(value)
    if not raw.size and not isinstance(value, np.ndarray):
        return raw.astype(np.int64)
    if raw.dtype.kind not in "iu" or (
        not isinstance(value, np.ndarray)
        and any(isinstance(v, (bool, np.bool_)) for v in np.asarray(value, dtype=object).flat)
    ):
        raise ValueError("integer coordinates/groups required")
    if raw.dtype.kind == "u" and raw.size and int(raw.max()) > np.iinfo(np.int64).max:
        raise ValueError("indices exceed int64")
    return raw.astype(np.int64, copy=False)


def _constant_witnesses(response, magnitude, error, weights, group_ids, group_count):
    """Independent and centered rows that determine the uniform offset beyond roundoff."""
    positive = weights > 0
    plain = np.flatnonzero(positive & (group_ids < 0) & (abs(response) > error))
    rows = np.flatnonzero(positive & (group_ids >= 0))
    # Use the nonoverlapping intervals of two positive-weight rows in a
    # group. A singleton or equal-response group absorbs the constant shift.
    groups = group_ids[rows]
    lower, upper = response[rows] - error[rows], response[rows] + error[rows]
    maximum = np.full(group_count, -np.inf)
    minimum = np.full(group_count, np.inf)
    np.maximum.at(maximum, groups, lower)
    np.minimum.at(minimum, groups, upper)
    first = np.zeros(len(maximum), dtype=np.intp)
    second = first.copy()
    lo, hi = maximum[groups] == lower, minimum[groups] == upper
    first[groups[lo]], second[groups[hi]] = rows[lo], rows[hi]
    different = maximum > minimum
    return response, magnitude, error, plain, first[different], second[different]


def _coalesce_slots(rows, nodes, values):
    """Fold each repeated (row, node) into its first slot without losing an exact coefficient."""
    order = np.lexsort((nodes, rows))
    repeats = (rows[order[1:]] == rows[order[:-1]]) & (nodes[order[1:]] == nodes[order[:-1]])
    if not repeats.any():
        return values
    starts = np.r_[0, 1 + np.flatnonzero(~repeats)]
    counts = np.diff(np.r_[starts, len(order)])
    starts, counts = starts[counts > 1], counts[counts > 1]
    merged = values.copy()
    merged[order[1:][repeats]] = 0
    # Two slots cover overlapping trilinear endpoints. FastTwoSum gives the
    # exact rounding remainder when |a| >= |b|, in a single vectorized pass.
    pairs = starts[counts == 2]
    x, y = values[order[pairs]], values[order[pairs + 1]]
    swap = abs(x) < abs(y)
    a, b = np.where(swap, y, x), np.where(swap, x, y)
    with np.errstate(over="ignore", invalid="ignore"):
        total = a + b
        if not np.isfinite(total).all() or np.any(b - (total - a) != 0):
            raise ValueError("repeated constraint coefficients do not sum exactly to a float64")
    merged[order[pairs]] = total
    # A large intermediate can lose a term even when the final coefficient
    # is exactly representable. Keep the low parts until all slots are added.
    for start, count in zip(starts[counts > 2], counts[counts > 2]):
        group = values[order[start : start + count]]
        try:
            total = math.fsum(group)
            if math.fsum(chain(group, [-total])) != 0:
                raise ValueError("repeated constraint coefficients do not sum exactly to a float64")
        except OverflowError as exc:
            raise ValueError("repeated constraint coefficients exceed float64 range") from exc
        merged[order[start]] = total
    return merged


def _row_statistics(matrix, precision=np.float64):
    response = np.asarray(matrix.sum(axis=1)).ravel()
    magnitude = np.asarray(abs(matrix).sum(axis=1)).ravel()
    error = (np.diff(matrix.indptr) + 2) * np.finfo(precision).eps * magnitude
    return response, magnitude, error


def _constant_gauge(batches, weights, groups, group_count, precision):
    """Resolve an absolute witness, or establish exact shift invariance of the stored rows."""
    _require_gradual_underflow()
    response, magnitude, error = (np.empty(len(weights)) for _ in range(3))
    for start, matrix in batches():
        sl = slice(start, start + matrix.shape[0])
        response[sl], magnitude[sl], error[sl] = _row_statistics(matrix, precision)
    _, _, _, plain, first, second = _constant_witnesses(response, magnitude, error, weights, groups, group_count)
    # The normal equations must also retain the curvature of the witnessing
    # observation. Use a single row, or the smaller mass of a centered pair.
    # sqrt before multiplying avoids squaring a tiny row sum prematurely.
    floor = math.sqrt(float(np.finfo(precision).smallest_subnormal))
    with np.errstate(over="ignore"):
        if np.any(np.sqrt(weights[plain]) * (abs(response[plain]) - error[plain]) >= floor):
            return True
        gap = (response[first] - error[first]) - (response[second] + error[second])
        if np.any(np.sqrt(np.minimum(weights[first], weights[second])) * (gap / math.sqrt(2)) >= floor):
            return True

    # An overlapping rounding interval does not prove equality. Subtract the
    # two *lists of binary64 coefficients* before the accurate sum: individually
    # rounded sums can agree even when the mathematical row responses differ.
    relevant = weights > 0
    grouped = relevant & (groups >= 0)
    counts = np.bincount(groups[grouped], minlength=group_count)
    relevant[grouped] = counts[groups[grouped]] > 1
    reference = {}
    for start, matrix in batches():
        for local in np.flatnonzero(relevant[start : start + matrix.shape[0]]):
            group = groups[start + local]
            values = matrix.data[matrix.indptr[local] : matrix.indptr[local + 1]]
            if group < 0:
                nonzero = math.fsum(values) != 0
            elif group not in reference:
                reference[group] = -values
                continue
            else:
                nonzero = math.fsum(chain(values, reference[group])) != 0
            if nonzero:
                raise ValueError("the absolute constraint gauge is not representable reliably in the selected dtype")
    return False


class QuadraticConstraints:
    """Energy sum w_i*(A_i phi-target_i-c_group)^2; group=-1 means c=0."""

    def __init__(self, matrix, weights=1.0, targets=0.0, groups=None):
        _require_gradual_underflow()
        # Validate source operands before scipy can erase a small absolute
        # response by narrowing an integer or wider floating coefficient.
        if hasattr(matrix, "tocoo"):
            canonical = getattr(matrix, "has_canonical_format", False)
            if not canonical or matrix.dtype.kind != "f" or matrix.dtype.itemsize > 8:
                entries = matrix.tocoo(copy=False)
                coefficients = declared_float64(entries.data, "constraint coefficients")
                if not canonical:
                    coefficients = _coalesce_slots(entries.row, entries.col, coefficients)
                matrix = coo_matrix((coefficients, (entries.row, entries.col)), shape=entries.shape)
        else:
            matrix = declared_float64(matrix, "constraint coefficients")
        self.matrix = csr_matrix(matrix, dtype=np.float64, copy=True)
        self.matrix.sum_duplicates()
        self.matrix.eliminate_zeros()
        n = self.matrix.shape[0]
        self.weights = np.broadcast_to(declared_float64(weights, "constraint weights"), (n,)).copy()
        self.targets = np.broadcast_to(declared_float64(targets, "constraint targets"), (n,)).copy()
        raw = np.full(n, -1, np.int64) if groups is None else checked_integers(groups)
        if (
            raw.shape != (n,)
            or (raw < -1).any()
            or not np.isfinite(self.matrix.data).all()
            or not np.isfinite(self.weights).all()
            or not np.isfinite(self.targets).all()
            or (self.weights < 0).any()
        ):
            raise ValueError("invalid constraint coefficients, weights, targets or groups")
        self.groups = raw.astype(np.int64).copy()
        use = self.groups >= 0
        self.groups[use] = np.unique(self.groups[use], return_inverse=True)[1]
        ng = int(self.groups.max() + 1) if use.any() else 0
        self.group_sum = np.bincount(self.groups[use], weights=self.weights[use], minlength=ng)
        if not np.isfinite(self.group_sum).all():
            raise ValueError("nonfinite constraint group weight")
        self.members = coo_matrix((self.weights[use], (self.groups[use], np.flatnonzero(use))), shape=(ng, n)).tocsr()
        # Exact diagonal after coalescing shared interpolation nodes and eliminating means.
        diagonal = np.asarray(self.matrix.power(2).T @ self.weights).ravel()
        if ng:
            means = self.members @ self.matrix
            # Divide before squaring to retain very small nonzero group masses.
            normalized = means.copy()
            nonzero_rows = np.repeat(np.arange(ng), np.diff(means.indptr))
            normalized.data /= self.group_sum[nonzero_rows]
            diagonal -= np.asarray(means.multiply(normalized).sum(axis=0)).ravel()
        if not np.isfinite(diagonal).all() or np.min(diagonal, initial=0) < -1e-8:
            raise ValueError("invalid quadratic diagonal")
        self.diagonal = np.maximum(diagonal, 0)

    @property
    def trace(self):
        return float(self.diagonal.sum())

    def _constant_witnesses(self):
        response, magnitude, error = _row_statistics(self.matrix)
        return _constant_witnesses(response, magnitude, error, self.weights, self.groups, len(self.group_sum))

    def constant_gauge(self, precision):
        return _constant_gauge(lambda: [(0, self.matrix)], self.weights, self.groups, len(self.group_sum), precision)

    @property
    def anchors_constant(self) -> bool:
        """Whether the rows resolve a uniform offset; an unresolved nonzero response raises."""
        return self.constant_gauge(np.float64)

    def constant_anchor_resistance(self, path_resistance: float) -> float:
        """Bound max nodal error squared / total quadratic error energy.

        The path argument bounds the sum of reciprocal edge weights between any
        two grid nodes. Each absolute observation controls the remaining constant.
        For a group, subtract two observations to cancel the eliminated center.
        """
        if not np.isfinite(path_resistance) or path_resistance < 0:
            return np.inf
        response, magnitude, error, plain, first, second = self._constant_witnesses()
        radius = np.sqrt(path_resistance)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            absolute = (1 / np.sqrt(self.weights[plain]) + (magnitude[plain] + error[plain]) * radius) / (
                abs(response[plain]) - error[plain]
            )
            group_noise = np.hypot(1 / np.sqrt(self.weights[first]), 1 / np.sqrt(self.weights[second]))
            group_magnitude = magnitude[first] + error[first] + magnitude[second] + error[second]
            gap = (response[first] - error[first]) - (response[second] + error[second])
            centered = (group_noise + group_magnitude * radius) / gap
            bound = min(np.min(absolute, initial=np.inf), np.min(centered, initial=np.inf)) ** 2
            return float(np.nextafter(bound * (1 + 16 * np.finfo(float).eps), np.inf))

    @property
    def digest(self):
        h = hashlib.sha256()
        for a in (
            np.array(self.matrix.shape, np.int64),
            self.matrix.indptr.astype(np.int64),
            self.matrix.indices.astype(np.int64),
            self.matrix.data,
            self.weights,
            self.targets,
            self.groups,
        ):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()

    def save(self, path):
        np.savez_compressed(
            path,
            data=self.matrix.data,
            indices=self.matrix.indices,
            indptr=self.matrix.indptr,
            shape=np.array(self.matrix.shape),
            weights=self.weights,
            targets=self.targets,
            groups=self.groups,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            shape = f["shape"]
            if shape.shape != (2,) or shape.dtype.kind not in "iu" or (shape < 0).any():
                raise ValueError("invalid matrix shape")
            data, indices, indptr = f["data"], f["indices"], f["indptr"]
            if (
                data.ndim != 1
                or indices.shape != data.shape
                or indices.dtype.kind not in "iu"
                or indptr.ndim != 1
                or indptr.dtype.kind not in "iu"
                or len(indptr) != int(shape[0]) + 1
                or indptr[0] != 0
                or indptr[-1] != len(data)
                or (np.diff(indptr.astype(np.int64)) < 0).any()
                or (indices < 0).any()
                or (indices >= shape[1]).any()
            ):
                raise ValueError("invalid CSR coordinate inventory")
            a = csr_matrix((data, indices, indptr), shape=tuple(map(int, shape)))
            a.check_format(full_check=True)
            return cls(a, f["weights"], f["targets"], f["groups"])

    def residual(self, field, center_weights=None):
        r = np.asarray(self.matrix @ np.asarray(field).ravel()).ravel() - self.targets
        use = self.groups >= 0
        if use.any():
            w = self.weights if center_weights is None else np.asarray(center_weights, float)
            if w.shape != self.weights.shape or not np.isfinite(w).all() or (w < 0).any():
                raise ValueError("invalid robust center weights")
            sums = np.bincount(self.groups[use], weights=w[use] * r[use], minlength=len(self.group_sum))
            total = np.bincount(self.groups[use], weights=w[use], minlength=len(self.group_sum))
            mean = np.divide(sums, total, out=np.zeros_like(sums), where=total > 0)
            r[use] -= mean[self.groups[use]]
        return r

    def restrict(self, local_nodes, previous):
        local_nodes = np.asarray(local_nodes)
        if (
            local_nodes.ndim != 1
            or local_nodes.dtype.kind not in "iu"
            or len(np.unique(local_nodes)) != len(local_nodes)
            or (local_nodes < 0).any()
            or (local_nodes >= self.matrix.shape[1]).any()
        ):
            raise ValueError("invalid local node selection")
        previous = np.asarray(previous, float).ravel()
        if len(previous) != self.matrix.shape[1] or not np.isfinite(previous).all():
            raise ValueError("finite global previous field required")
        outside = previous.copy()
        outside[local_nodes] = 0
        # Zero-column outside rows stay: their mass and target affect eliminated means.
        return QuadraticConstraints(
            self.matrix[:, local_nodes], self.weights, self.targets - self.matrix @ outside, self.groups
        )

    def _huber_deviations(self, field, delta, centers=None):
        """Eliminate each group's weighted Huber location at this actual field."""
        residual = np.asarray(self.matrix @ np.asarray(field).ravel()).ravel() - self.targets
        grouped = np.flatnonzero(self.groups >= 0)
        if not len(grouped):
            return residual
        # Group together and sort by residual so a weighted median brackets a
        # Huber center within ±delta, even with a very distant outlier.
        order = grouped[np.lexsort((residual[grouped], self.groups[grouped]))]
        boundaries = np.flatnonzero(np.diff(self.groups[order])) + 1
        for rows in np.split(order, boundaries):
            w = self.weights[rows]
            if not w.any():
                continue
            if len(rows) == 1:
                if centers is not None:
                    centers[self.groups[rows[0]]] = residual[rows[0]]
                residual[rows] = 0.0
                continue
            w = w / w.max()
            values = residual[rows]
            cumulative = np.cumsum(w)
            median = values[np.searchsorted(cumulative, cumulative[-1] / 2)]
            with np.errstate(over="ignore"):
                offsets = values - median
                clipped = np.clip(offsets / delta, -2, 2)

            def score(offset):
                return float(w @ np.clip(clipped - offset, -1, 1))

            if score(0) == 0:
                center = 0.0
            elif score(-1) <= 0:
                center = -1.0
            elif score(1) >= 0:
                center = 1.0
            else:
                center = brentq(score, -1.0, 1.0, xtol=1e-15)
            if centers is not None:
                centers[self.groups[rows[0]]] = median + center * delta
            residual[rows] = offsets - center * delta
        return residual

    def _robust_state(self, field, delta, center_weights=None):
        if not np.isfinite(delta) or delta <= 0:
            raise ValueError("positive robust delta required")
        centers = np.zeros(len(self.group_sum))
        r = (
            self._huber_deviations(field, delta, centers)
            if center_weights is None
            else self.residual(field, center_weights)
        )
        factors = np.minimum(1, delta / np.maximum(abs(r), delta))
        effective = self.weights * factors
        if not np.isfinite(r).all() or ((self.weights > 0) & (effective == 0)).any():
            raise ValueError("Huber deviation or positive effective weight is not representable")
        score = self.weights * np.clip(r, -delta, delta)
        return QuadraticConstraints(self.matrix, effective, self.targets, self.groups), factors, score, centers

    def robust_weights(self, field, delta, center_weights=None):
        rows, factors, _, _ = self._robust_state(field, delta, center_weights)
        return rows, factors

    def _structural_arrays(self):
        return (
            self.matrix.data,
            self.matrix.indices,
            self.matrix.indptr,
            self.weights,
            self.groups,
            self.group_sum,
            self.members.data,
            self.members.indices,
            self.members.indptr,
            self.diagonal,
        )

    def with_targets(self, targets: ArrayLike) -> "QuadraticConstraints":
        """Own new finite targets while sharing/sealing the existing static structure.

        Neither source nor result structural arrays may subsequently be modified.
        PreparedField additionally snapshots/checks them against writable aliases.
        """
        if np.iscomplexobj(targets):
            raise ValueError("constraint targets must be real")
        targets = np.broadcast_to(declared_float64(targets, "constraint targets"), (self.matrix.shape[0],)).copy()
        if not np.isfinite(targets).all():
            raise ValueError("invalid constraint targets")
        for array in self._structural_arrays():
            array.setflags(write=False)
        result = copy(self)
        result.targets = targets
        return result

    def operator(self, device: str | torch.device, dtype=np.float32, *, layout: str = "coo") -> "_QuadraticOperator":
        return _QuadraticOperator(self, device, dtype, layout=layout)


def _check_csr(indptr, indices, shape) -> None:
    """The invariants ``torch.sparse_csr_tensor(check_invariants=True)`` checks, in NumPy."""
    indptr, indices = np.asarray(indptr), np.asarray(indices)
    n = len(indices)
    if len(indptr) != shape[0] + 1 or indptr[0] != 0 or indptr[-1] != n or (np.diff(indptr) < 0).any():
        raise RuntimeError("constraint operator row pointers are invalid")
    if n and (indices.min() < 0 or indices.max() >= shape[1]):
        raise RuntimeError("constraint operator column index out of bounds")
    inside = np.ones(max(n - 1, 0), bool)
    starts = indptr[1:-1]
    inside[starts[(starts > 0) & (starts < n)] - 1] = False  # Steps across a row boundary.
    if (np.diff(indices)[inside] <= 0).any():
        raise RuntimeError("constraint operator columns are not sorted and distinct within a row")


class _QuadraticOperator:
    def __init__(self, c, device, dtype=np.float32, *, layout="coo"):
        _require_gradual_underflow()
        try:
            precision = np.dtype(dtype)
        except TypeError as error:
            raise ValueError("unsupported operator dtype") from error
        if precision not in (np.dtype("float32"), np.dtype("float64")) or layout not in ("coo", "csr"):
            raise ValueError("operator requires float32/float64 and coo/csr layout")
        scalar = torch.float64 if precision == np.float64 else torch.float32

        if precision == np.float32:
            # A narrowed-away coefficient or weight can remove the only absolute
            # observation and turn a constrained system into a singular one.
            with np.errstate(over="ignore", under="ignore"):
                for values in (c.weights, c.group_sum, c.targets, c.matrix.data, c.diagonal):
                    cast = values.astype(precision)
                    if not np.isfinite(cast).all():
                        raise ValueError("constraint data exceed float32 range")
                    if values is c.weights and np.any((values != 0) & (cast == 0)):
                        raise ValueError("positive constraint weight underflows float32")
                    if values is c.matrix.data and np.any((values != 0) & (cast == 0)):
                        active_slot = np.repeat(c.weights > 0, np.diff(c.matrix.indptr))
                        if np.any(active_slot & (values != 0) & (cast == 0)):
                            raise ValueError("active constraint coefficient underflows float32")

        def tensor(a, dtype=scalar):
            return torch.tensor(a, dtype=dtype, device=device)

        def sparse(a):
            if layout == "csr":
                a = a.tocsr()
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state.*")
                    _check_csr(a.indptr, a.indices, a.shape)
                    return torch.sparse_csr_tensor(
                        tensor(a.indptr, torch.long),
                        tensor(a.indices, torch.long),
                        tensor(a.data),
                        size=a.shape,
                        check_invariants=False,
                    )
            a = a.tocoo()
            if len(a.row) and (
                min(a.row.min(), a.col.min()) < 0 or a.row.max() >= a.shape[0] or a.col.max() >= a.shape[1]
            ):
                raise RuntimeError("constraint operator index out of bounds")
            indices = torch.as_tensor(np.stack([a.row, a.col]), dtype=torch.long, device=device)
            return torch.sparse_coo_tensor(indices, tensor(a.data), a.shape, check_invariants=False).coalesce()

        # Invariants are checked in NumPy, not by torch: torch's check (the constructor argument
        # or the context manager) sets a process-wide flag while it runs, so threads building
        # operators at once (the coarse residual pass) could leave it on for the process.
        self.a = sparse(c.matrix)
        self.at = sparse(c.matrix.T) if layout == "csr" else self.a.transpose(0, 1).coalesce()
        self.w = tensor(c.weights)
        self.target = tensor(c.targets)
        self.groups = tensor(c.groups, torch.long)
        self.use = self.groups >= 0
        # Use the represented weights and the same accumulation as center_weight.
        # Converting the FP64 group sum separately can leave a spurious constant
        # response even for two identical FP32 subnormal weights.
        self.sum = torch.zeros(len(c.group_sum), dtype=scalar, device=device)
        self.sum.index_add_(0, self.groups[self.use], self.w[self.use])
        self.diagonal = tensor(c.diagonal)
        self.denominator = torch.where(self.sum > 0, self.sum, torch.ones_like(self.sum))
        self.active_rows = None
        if self.w.device.type == "cpu":
            self.active_rows = torch.nonzero(self.use, as_tuple=True)[0]
            self.active_groups = self.groups.index_select(0, self.active_rows)
            self.active_weights = self.w.index_select(0, self.active_rows)

    def center_weight(self, r):
        v = self.w * r
        if len(self.sum):
            total = torch.zeros_like(self.sum)
            if self.active_rows is not None:
                active = v.index_select(0, self.active_rows)
                total.index_add_(0, self.active_groups, active)
                mean = total / self.denominator
                # v owns its storage; preserve the legacy multiply/subtract order.
                v.index_copy_(
                    0, self.active_rows, active - self.active_weights * mean.index_select(0, self.active_groups)
                )
                return v
            total.index_add_(0, self.groups[self.use], v[self.use])
            mean = total / self.denominator
            v = v.clone()
            v[self.use] -= self.w[self.use] * mean[self.groups[self.use]]
        return v

    def matvec(self, x):
        y = torch.sparse.mm(self.a, x.reshape(-1, 1)).reshape(-1)
        return torch.sparse.mm(self.at, self.center_weight(y).reshape(-1, 1)).reshape(x.shape)

    def rhs(self):
        return torch.sparse.mm(self.at, self.center_weight(self.target).reshape(-1, 1)).reshape(-1)


def sample_matrix(points, origin, spacing, shape, support=None):
    nodes, w, valid = constraint_stencils(points, origin, spacing, shape, support)
    if not valid.all():
        raise ValueError("constraint point outside valid support")
    n = len(nodes)
    a = coo_matrix((w.ravel(), (np.repeat(np.arange(n), 8), nodes.ravel())), shape=(n, int(np.prod(shape)))).tocsr()
    a.eliminate_zeros()
    return a


def pair_constraints(a, b, origin, spacing, shape, weight=1.0, targets=0.0, support=None):
    if np.asarray(a).shape != np.asarray(b).shape:
        raise ValueError("pair endpoints differ")
    difference = sample_matrix(a, origin, spacing, shape, support) - sample_matrix(b, origin, spacing, shape, support)
    check_pair_resolution(a, b, np.diff(difference.indptr) == 0)
    return QuadraticConstraints(difference, weight, targets)


def consensus_constraints(points, segments, length_weights, origin, spacing, shape, weight=1.0, support=None):
    return QuadraticConstraints(
        sample_matrix(points, origin, spacing, shape, support),
        declared_float64(length_weights, "length_weights") * declared_float64(weight, "weight"),
        groups=segments,
    )


def combine_constraints(terms):
    terms = [c for c in terms if c is not None]
    if not terms:
        return None
    groups = []
    offset = 0
    for c in terms:
        g = c.groups.copy()
        g[g >= 0] += offset
        offset += len(c.group_sum)
        groups.append(g)
    return QuadraticConstraints(
        vstack([c.matrix for c in terms]),
        np.concatenate([c.weights for c in terms]),
        np.concatenate([c.targets for c in terms]),
        np.concatenate(groups),
    )


class _RelationObjective:
    """Check the profiled nonlinear gradient on the original grid and hard anchors."""

    def __init__(self, target, weights, spacing, constraints, separation, robust_delta, kwargs):
        from field_solver import _array, _field_error_factor, _FieldOperator, _scalar

        self.device = kwargs.get("device", "cpu")
        self.constraints = constraints
        self.separation = separation
        self.atol = kwargs.get("field_atol")
        self.scale = None

        def declared(value, name):
            if self.atol is None:
                return value
            from field_accuracy import declared_float64

            return declared_float64(value, name)

        def tensor(value, name, **options):
            return _array(declared(value, name), name, self.device, dtype=torch.float64, **options)

        self.delta = None if robust_delta is None else float(declared(robust_delta, "robust_delta"))

        weight = tensor(weights, "weights")
        self.nodal_weights = weight
        self.target = tensor(target, "target")
        self.spacing = declared(spacing, "spacing")
        pairs = kwargs.get("pairs")
        if pairs is not None:
            pairs = torch.as_tensor(pairs, dtype=torch.long, device=self.device)
        self.operator = _FieldOperator(weight, pairs, float(declared(kwargs.get("lam", 3.0), "lam")))
        reference = kwargs.get("reference")
        self.ref = None if reference is None else tensor(reference, "reference")
        self.rw = tensor(kwargs.get("reference_weight", 0.0), "reference_weight")
        fixed = kwargs.get("fixed")
        self.baseline = torch.zeros_like(weight)
        self.mask = torch.zeros_like(weight, dtype=torch.bool)
        if fixed is not None:
            hard_values = tensor(fixed, "fixed", shape=weight.shape, allow_nan=True)
            self.mask = torch.isfinite(hard_values)
            self.baseline[self.mask] = hard_values[self.mask]
        if not self.mask.any() and not (self.rw > 0).any():
            if not any(c is not None and c.anchors_constant for c in (constraints, separation)):
                self.mask.view(-1)[0] = True  # The complete objective is translation invariant.
        self.fixed_mask = self.mask.cpu().numpy()
        self.fixed_values = self.baseline.cpu().numpy()[self.fixed_mask]
        self.factor = None
        if self.atol is not None:
            self.atol = _scalar(declared(self.atol, "field_atol"), "field_atol", positive=True)
            count = int((~self.mask).sum())
            minimum = min((float(w.min()) for _, _, w in self.operator.edges if w.numel()), default=1.0)
            if minimum <= 0:
                raise ValueError("field_atol requires a positive grid edge weight")
            if self.mask.any() or (self.rw > 0).any():
                self.factor = _field_error_factor(
                    weight.shape,
                    count,
                    minimum,
                    has_fixed=bool(self.mask.any()),
                    max_reference=float(self.rw.max()),
                    min_reference=float(self.rw.min()),
                )
            elif constraints is not None and robust_delta is None and constraints.anchors_constant:
                path = sum(n - 1 for n in weight.shape) / minimum
                self.factor = constraints.constant_anchor_resistance(path) * np.sqrt(count)
            else:
                raise ValueError(
                    "field_atol requires a quadratic anchor or a translation-invariant numerical gauge; "
                    "absolute Huber or hinge rows alone give no uniform field-error bound"
                )
            self.factor = outward_field_factor(self.factor)
            if not np.isfinite(self.factor):
                raise ValueError("field_atol path bound exceeds the floating-point range")

    def feasible(self, field):
        # The physical residual uses the declared boundary. Strict acceptance
        # also requires exact feasibility of the returned field itself.
        actual = field[self.fixed_mask].astype(np.float64)
        error = float(np.max(abs(actual - self.fixed_values), initial=0))
        if not error:
            return field, error
        projected = field.astype(np.float64, copy=True)
        projected[self.fixed_mask] = self.fixed_values
        return projected, error

    def _norm(self, field, robust_score=None):
        from field_solver import _flux_residual_norm

        normal = np.zeros(field.size, np.float64)
        if self.constraints is not None:
            rows = self.constraints
            if robust_score is not None:
                score = robust_score
            elif self.delta is None:
                score = rows.weights * rows.residual(field)
            else:
                deviation = rows._huber_deviations(field, self.delta)
                score = rows.weights * np.clip(deviation, -self.delta, self.delta)
            normal -= rows.matrix.T @ score
        if self.separation is not None:
            rows = self.separation
            score = rows.weights * np.minimum(rows.matrix @ field.ravel() - rows.targets, 0.0)
            normal -= rows.matrix.T @ score
        x = torch.as_tensor(field, dtype=torch.float64, device=self.device)
        constraint_residual = torch.as_tensor(normal, device=self.device)
        return _flux_residual_norm(
            self.operator,
            self.target,
            self.spacing,
            x,
            self.mask,
            reference=self.ref,
            reference_weight=self.rw,
            constraint_residual=constraint_residual,
        )

    def norm_upper(self, field, centers):
        """Roundoff enclosure of the true profiled score, including location uncertainty."""
        from field_accuracy import _point, _row_residual, _scale, _sparse_interval, _sub, flux_norm_bounds

        try:
            with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
                extra = _point(np.zeros(field.size))
                if self.constraints is not None:
                    rows = self.constraints
                    if self.delta is None:
                        extra = _row_residual(rows, field)
                    else:
                        d = _sub(_sparse_interval(rows.matrix, _point(field.ravel())), _point(rows.targets))
                        use = (rows.groups >= 0) & (rows.weights > 0)
                        group = rows.groups[use]
                        d[0][use], d[1][use] = _sub((d[0][use], d[1][use]), _point(centers[group]))
                        clipped = tuple(np.clip(endpoint, -self.delta, self.delta) for endpoint in d)
                        score = _scale(clipped, rows.weights)
                        if use.any():
                            # Moving a trial center to a real Huber center moves
                            # every score in the same direction. Their changes in
                            # absolute value sum to the trial score's imbalance.
                            balance = _sparse_interval(rows.members, clipped)
                            movement = np.minimum(balance[0][group], 0), np.maximum(balance[1][group], 0)
                            score[0][use], score[1][use] = _sub((score[0][use], score[1][use]), movement)
                        extra = _sub(extra, _sparse_interval(rows.matrix.T, score))
                if self.separation is not None:
                    rows = self.separation
                    d = _sub(_sparse_interval(rows.matrix, _point(field.ravel())), _point(rows.targets))
                    hinge = _scale(tuple(np.minimum(endpoint, 0) for endpoint in d), rows.weights)
                    extra = _sub(extra, _sparse_interval(rows.matrix.T, hinge))
                _, upper = flux_norm_bounds(
                    self.operator,
                    self.target,
                    self.spacing,
                    field,
                    self.mask,
                    reference=self.ref,
                    reference_weight=self.rw,
                    nodal_weights=self.nodal_weights,
                    added_interval=tuple(endpoint.reshape(field.shape) for endpoint in extra),
                )
                return upper
        except ArithmeticError:
            return np.inf

    def measure(self, field, robust_score):
        norm = self._norm(field, robust_score)
        if self.scale is None:
            self.scale = self._norm(self.baseline.cpu().numpy()) or 1.0
        if not np.isfinite(norm) or not np.isfinite(self.scale):
            return None, None, None
        return norm, self.scale, norm / self.scale


def solve_with_relations(
    target,
    weights,
    spacing=(1, 1, 1),
    constraints=None,
    separation=None,
    robust_delta=None,
    outer_iterations=20,
    **kwargs,
):
    """Minimize the weighted Huber and squared lower-bound hinge objective.

    The final free gradient uses the Huber locations and active hinges at the
    returned free coordinates. Its relative norm uses the same objective at
    prescribed anchors and zero free values (absolute norm for zero reference).
    An optional field_atol encloses the full nonlinear gradient and requires a uniform
    quadratic anchor (hard data, reference, fixed quadratic constraints or a
    genuine translation gauge). Frozen IRLS curvature alone gives no such bound.
    """
    from field_solver import solve_field

    if type(outer_iterations) is not int or outer_iterations < 1:
        raise ValueError("invalid outer iterations")
    if separation is not None and (separation.groups >= 0).any():
        raise ValueError("separation cannot have consensus groups")
    dtype = kwargs.get("dtype", "float32")
    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")
    if kwargs.get("return_tensor", False):
        raise ValueError("solve_with_relations requires NumPy results")
    nonlinear = (constraints is not None and robust_delta is not None) or separation is not None
    objective = (
        _RelationObjective(target, weights, spacing, constraints, separation, robust_delta, kwargs)
        if nonlinear
        else None
    )
    if objective is not None:
        robust_delta = objective.delta
    initial = kwargs.pop("initial", None)
    field = np.zeros(weights.shape, dtype) if initial is None else np.asarray(initial, dtype)

    def active_rows(x):
        if separation is None:
            return None
        return np.asarray(separation.matrix @ x.ravel()).ravel() < separation.targets

    def frozen(rows, active):
        if active is None:
            return rows
        hinge = QuadraticConstraints(separation.matrix, separation.weights * active, separation.targets)
        return combine_constraints([rows, hinge])

    current = constraints
    factors = np.ones(0 if constraints is None else len(constraints.weights))
    active = active_rows(field)
    history = []
    stable = False
    stationary_norm, stationary_scale, stationary_residual = None, None, None
    field_bound = None
    boundary_error = 0.0
    inner_options = dict(kwargs)
    if nonlinear:
        # The field budget checks the physical objective, not an intermediate
        # quadratic. The residual tolerance of inner solves is tightened below.
        inner_options.pop("field_atol", None)
    upper_norm = None
    for iteration in range(outer_iterations):
        field, info = solve_field(
            target, weights, spacing, constraints=frozen(current, active), initial=field, **inner_options
        )
        evaluated, boundary_error = objective.feasible(field) if objective is not None else (field, 0.0)
        next_active = active_rows(evaluated)
        change = 0.0
        robust_score = None
        centers = None
        if robust_delta is not None and constraints is not None:
            current, updated, robust_score, centers = constraints._robust_state(evaluated, robust_delta)
            change = float(np.max(abs(updated - factors), initial=0))
            factors = updated
        same_active = np.array_equal(active, next_active)
        active = next_active
        if not nonlinear:
            stationary_residual = info["relative_residual"]
            stationary_norm = info.get("residual_norm")
            stationary_scale = info.get("residual_scale")
            stable = info["converged"]
        elif change <= 1e-3 or not same_active or iteration + 1 == outer_iterations or not info["converged"]:
            # The factors come from the profiled Huber centers at this field. A
            # stable active set or tiny weight change alone does not certify its score.
            stationary_norm, stationary_scale, stationary_residual = objective.measure(evaluated, robust_score)
            stable = bool(
                info["converged"]
                and stationary_residual is not None
                and stationary_residual <= kwargs.get("rtol", 1e-5)
            )
            if objective.atol is not None:
                upper_norm = objective.norm_upper(evaluated, centers)
                field_bound = None
                if boundary_error == 0 and np.isfinite(upper_norm):
                    estimate = field_error_upper(objective.factor, upper_norm)
                    if np.isfinite(estimate):
                        field_bound = estimate
                stable = stable and field_bound is not None and field_bound <= objective.atol
            if not stable and stationary_scale is not None and info["converged"]:
                # The frozen quadratic's RHS can have different units of scale
                # from the fixed nonlinear reference. Ask its PCG for enough accuracy.
                desired = kwargs.get("rtol", 1e-5) * stationary_scale
                if objective.atol is not None and objective.factor > 0:
                    desired = min(desired, objective.atol / objective.factor)
                inner_options["rtol"] = max(
                    np.finfo(float).tiny, min(inner_options.get("rtol", 1e-5), 0.5 * desired / info["residual_scale"])
                )
        else:
            stationary_norm, stationary_scale, stationary_residual, field_bound = None, None, None, None
        history.append(
            dict(
                iteration=iteration + 1,
                weight_change=change,
                active_separation=int(active.sum()) if active is not None else 0,
                stationary_relative_residual=stationary_residual,
            )
        )
        if (
            stable
            or not info["converged"]
            or (objective is not None and objective.atol is not None and boundary_error > 0)
        ):
            break

    reason = info["reason"]
    if info["converged"] and not stable:
        reason = "outer_iteration_limit"
        if (
            objective is not None
            and objective.atol is not None
            and stationary_residual is not None
            and stationary_residual <= kwargs.get("rtol", 1e-5)
        ):
            reason = "field_accuracy"
    if objective is not None and objective.atol is not None and boundary_error > 0:
        reason, stable, field_bound = "anchor_precision", False, None
    info = dict(
        info,
        converged=bool(stable),
        reason=reason,
        inner_converged=info["converged"],
        inner_reason=info["reason"],
        inner_relative_residual=info["relative_residual"],
        inner_residual_norm=info.get("residual_norm"),
        inner_residual_scale=info.get("residual_scale"),
        residual_scale=stationary_scale,
        residual_norm=stationary_norm,
        relative_residual=stationary_residual,
        outer_converged=bool(stable),
        outer_history=history,
        separation_violations=int(active.sum()) if active is not None else 0,
        robust_factors=factors.tolist(),
        limitation="Soft order penalties and numerical convergence do not certify physical identity.",
    )
    if objective is not None:
        info["convergence_criterion"] = "nonlinear_relative_residual"
    if objective is not None and objective.atol is not None:
        info.update(
            field_atol=objective.atol,
            field_residual_norm=stationary_norm,
            field_error_bound=field_bound,
            field_residual_upper=upper_norm if upper_norm is not None and np.isfinite(upper_norm) else None,
            field_anchor_error=boundary_error,
            max_anchor_error=boundary_error,
            convergence_criterion="nonlinear_residual_and_field_error_bound",
        )
    return field, info
