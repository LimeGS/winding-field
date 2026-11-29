"""Bounded static physical restrictions; current exterior values are never cached."""

import hashlib
import math
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Sequence
from functools import cached_property
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import coo_matrix, csr_matrix

from field_accuracy import declared_float64
from field_constraints import (
    QuadraticConstraints,
    _coalesce_slots,
    _constant_gauge,
    _require_gradual_underflow,
    checked_integers,
)
from field_store import BlockStore
from physical_grid import check_pair_resolution, constraint_stencils


def _real(value: ArrayLike) -> NDArray[np.float64]:
    if np.iscomplexobj(value):
        raise ValueError("real stencil coefficients required")
    result = declared_float64(value, "stencil coefficients")
    if not np.isfinite(result).all():
        raise ValueError("finite stencil coefficients required")
    return result


def _owned(array: NDArray[Any]) -> NDArray[Any]:
    # An immutable bytes owner breaks writable aliases as well as setting flags.
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _plan_store(read_nodes):
    if getattr(read_nodes, "__func__", None) is BlockStore.nodes:
        return read_nodes.__self__
    # A solver reader can opt in to read_nodes(flat, plan=...) while applying its own field values.
    return getattr(read_nodes, "_plan_store", None)


class _Template:
    def __init__(
        self, matrix, weights, targets, groups, outside_nodes, outside_coeff, outside_slots, width, source_rows
    ):
        self.columns, inverse = np.unique(matrix.indices, return_inverse=True)
        compact = csr_matrix((matrix.data, inverse, matrix.indptr), shape=(matrix.shape[0], len(self.columns)))
        self.compact = QuadraticConstraints(compact, weights, targets, groups)
        c = self.compact
        self.matrix = csr_matrix((c.matrix.data, self.columns[c.matrix.indices], c.matrix.indptr), shape=matrix.shape)
        self.nodes, self.coeff, self.slots, self.width = outside_nodes, outside_coeff, outside_slots, width
        self.source_rows = source_rows
        self.live = None
        self.gather_plan = None
        arrays = (
            self.columns,
            source_rows,
            outside_nodes,
            outside_coeff,
            outside_slots,
            c.targets,
            self.matrix.data,
            self.matrix.indices,
            self.matrix.indptr,
            *c._structural_arrays(),
        )
        self.nbytes = 4096
        for array in arrays:
            array.setflags(write=False)
            while isinstance(array.base, np.ndarray):
                array = array.base
            self.nbytes += array.nbytes  # Conservatively charge shared backing buffers twice.

    def exterior(self):
        """Return (local row, global flat node, coefficient) of every term outside the crop."""
        return self.slots // self.width, self.nodes, self.coeff

    def restrict(self, read_nodes):
        terms = np.zeros((self.matrix.shape[0], self.width), np.float64)
        if self.nodes.size:
            plan = self.gather_plan
            store = _plan_store(read_nodes)
            if plan is not None and store is not None and (store.shape, store.chunk) == (plan.shape, plan.chunk):
                if getattr(read_nodes, "__func__", None) is BlockStore.nodes:
                    values = store.read_nodes_plan(plan)
                else:
                    values = read_nodes(self.nodes, plan=plan)
            else:
                values = read_nodes(self.nodes)
            values = _real(values)
            if values.shape != self.nodes.shape:
                raise ValueError("exterior node reader returned a different shape")
            terms.ravel()[self.slots] = values * self.coeff
        targets = self.compact.targets - terms.sum(1)
        live = None if self.live is None else self.live()
        result = (self.compact if live is None else live).with_targets(targets)
        if live is None:
            result.matrix = self.matrix
            result.diagonal = np.zeros(self.matrix.shape[1], np.float64)
            result.diagonal[self.columns] = self.compact.diagonal
            result.diagonal.setflags(write=False)
        result._source_rows = self.source_rows
        self.live = weakref.ref(result)
        return result


class StencilConstraints:
    """Immutable fixed-width rows with a single-caller byte-bounded template cache.

    Nodes are flat global ZYX indices. Coefficients retain their original slot
    order in the archive (8 for samples, 16 for pairs). Repeated nodes share
    one exactly representable coefficient during evaluation. Nonnegative group labels eliminate one
    mean per group; -1 means a plain row. Caller weights already include any
    length/trace normalization. Supply complete groups, including exterior rows.

    Cache bytes include retained backing buffers and 4096 bytes/entry, never a
    strongly retained dense tile diagonal. Input snapshots, returned constraints
    and build/RHS temporaries are additional memory. No full-grid array is built.
    Construct a new object when geometry, rows, weights or support changes.

    ``template_cache_policy='stable'`` admits first-fit without eviction; the
    default ``'lru'`` evicts least-recently-used entries. ``spatial_index_bytes``
    independently bounds static original-slot postings (zero disables them).
    Index admission is conservative: construction workspace must fit too;
    insufficient budgets use the original scan. Neither option changes identity.
    """

    def __init__(
        self,
        nodes: ArrayLike,
        coefficients: ArrayLike,
        shape_zyx: Sequence[int],
        *,
        weights: ArrayLike = 1.0,
        targets: ArrayLike = 0.0,
        groups: ArrayLike | None = None,
        cache_bytes: int = 0,
        spatial_index_bytes: int = 0,
        template_cache_policy: str = "lru",
    ):
        _require_gradual_underflow()
        shape = checked_integers(shape_zyx)
        if shape.shape != (3,) or (shape < 1).any() or math.prod(map(int, shape)) > np.iinfo(np.intp).max:
            raise ValueError("invalid stencil grid")
        nodes, coefficients = checked_integers(nodes), _real(coefficients)
        if (
            nodes.ndim != 2
            or nodes.shape[1] == 0
            or coefficients.shape != nodes.shape
            or (nodes < 0).any()
            or (nodes >= math.prod(map(int, shape))).any()
        ):
            raise ValueError("invalid stencil node inventory")
        n = len(nodes)
        original_coefficients = coefficients
        coefficients = coefficients.copy()
        for start in range(0, n, 8192):
            batch = coefficients[start : start + 8192]
            row, slot = np.nonzero(batch)
            batch[row, slot] = _coalesce_slots(row, nodes[start + row, slot], batch[row, slot])
        weights = np.broadcast_to(_real(weights), (n,))
        targets = np.broadcast_to(_real(targets), (n,))
        groups = np.full(n, -1, np.int64) if groups is None else checked_integers(groups)
        if groups.shape != (n,) or (groups < -1).any() or (weights < 0).any():
            raise ValueError("invalid stencil weights/groups")
        if type(cache_bytes) is not int or cache_bytes < 0:
            raise ValueError("nonnegative integer cache budget required")
        if type(spatial_index_bytes) is not int or spatial_index_bytes < 0:
            raise ValueError("nonnegative integer spatial index budget required")
        if template_cache_policy not in ("lru", "stable"):
            raise ValueError("template_cache_policy must be 'lru' or 'stable'")
        self.shape = tuple(map(int, shape))
        self._nodes, self._coeff, self._weights, self._targets, self._groups = map(
            _owned, (nodes, coefficients, weights, targets, groups)
        )
        identity = hashlib.sha256()
        self._original_coeff = self._coeff
        if not np.array_equal(coefficients, original_coefficients):
            self._original_coeff = _owned(original_coefficients)
            identity.update(b"exact-repeated-node-reduction-v1")
        for array in (shape, self._nodes, self._original_coeff, self._weights, self._targets, self._groups):
            identity.update(np.asarray(array.shape, np.int64).tobytes())
            identity.update(array.tobytes())
        self.digest = identity.hexdigest()
        self.max_cache_bytes = cache_bytes
        self.template_cache_policy = template_cache_policy
        self.spatial_index_nbytes = 0
        self._postings = None
        # Bound construction scratch before allocating any slot-sized index arrays.
        if spatial_index_bytes >= 4096 + self._nodes.size * 64:
            slots = np.flatnonzero(self._original_coeff)
            values = self._nodes.ravel()[slots]
            order = np.argsort(values, kind="stable")
            self._postings = (_owned(values[order]), _owned(slots[order] // self._nodes.shape[1]))
            self.spatial_index_nbytes = 4096 + sum(a.nbytes for a in self._postings)
        self.stats = dict(bytes=0, hits=0, misses=0, evictions=0)
        # Guards the template cache only; templates are built outside it, so several threads
        # can build templates of different boxes at once.
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[tuple[int, ...], tuple[int, ...]], tuple[_Template | None, int]] = (
            OrderedDict()
        )

    def constant_gauge(self, precision):
        """Check the original rows in bounded batches, including shared-node coalescing."""

        def batches():
            n = len(self._weights)
            for start in range(0, n, 8192):
                end = min(start + 8192, n)
                # Repeated nodes were folded at ingestion. A constant field
                # has the same value at every remaining slot, regardless of node ID.
                yield start, csr_matrix(self._coeff[start:end])

        groups = self._groups.copy()
        use = groups >= 0
        unique, groups[use] = np.unique(groups[use], return_inverse=True)
        return _constant_gauge(batches, self._weights, groups, len(unique), precision)

    @cached_property
    def anchors_constant(self) -> bool:
        """Whether the unrestricted rows resolve a uniform offset in binary64."""
        return self.constant_gauge(np.float64)

    def _coupled_batches(self, visits, chunk):
        """Colours where an active independent row or consensus group touches two owned cores.

        Work in bounded row slices. Only groups spanning slices need retained
        state; a repeated or cancelling coefficient can conservatively serialize
        a batch but cannot hide a coupling.
        """
        coupled = set()
        first_group_core = {}
        for start in range(0, len(self._weights), 8192):
            end = min(start + 8192, len(self._weights))
            rows, cols = np.nonzero((self._coeff[start:end] != 0) & (self._weights[start:end, None] > 0))
            if not rows.size:
                continue
            rows += start
            coords = tuple(a // chunk for a in np.unravel_index(self._nodes[rows, cols], self.shape))
            cores = np.ravel_multi_index(coords, visits.shape)
            batch = visits[coords]
            group = self._groups[rows]
            factor = np.where(group < 0, -rows - 1, group)
            order = np.lexsort((cores, batch, factor))
            factor, batch, cores = factor[order], batch[order], cores[order]
            first = np.r_[0, 1 + np.flatnonzero((factor[1:] != factor[:-1]) | (batch[1:] != batch[:-1]))]
            last = np.r_[first[1:] - 1, len(order) - 1]
            coupled.update(batch[first[cores[first] != cores[last]]].tolist())
            for i in first[factor[first] >= 0]:
                key = (int(factor[i]), int(batch[i]))
                if key[1] not in coupled and first_group_core.setdefault(key, cores[i]) != cores[i]:
                    coupled.add(key[1])
        coupled.discard(-1)
        return coupled

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        del state["_lock"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def save(self, path: str | Path) -> None:
        """Write immutable row snapshots to a new NPZ at exactly ``path``.

        Existing files/directories/symlinks are never overwritten. On failure,
        remove only this call's newly created partial archive and re-raise.
        The parent directory must already exist; no template cache is saved.
        """
        path = Path(path)
        stream = path.open("xb")
        try:
            with stream:
                np.savez_compressed(
                    stream,
                    nodes=self._nodes,
                    coefficients=self._original_coeff,
                    shape_zyx=np.array(self.shape, np.int64),
                    weights=self._weights,
                    targets=self._targets,
                    groups=self._groups,
                )
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    @classmethod
    def load(
        cls,
        path: str | Path | BinaryIO,
        *,
        cache_bytes: int = 0,
        spatial_index_bytes: int = 0,
        template_cache_policy: str = "lru",
    ) -> "StencilConstraints":
        """Load exactly the six numeric NPZ row members, without pickle.

        Arrays are validated/snapshotted by the constructor. All rows, including
        complete exterior groups, remain resident; ``cache_bytes`` bounds only
        subsequently built restriction templates and does not affect identity.
        An already-open binary stream can bind verification and loading to one file.
        """
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("expected a stencil NPZ archive")
        with archive:
            keys = {"nodes", "coefficients", "shape_zyx", "weights", "targets", "groups"}
            if len(archive.files) != len(keys) or set(archive.files) != keys:
                raise ValueError("stencil NPZ must contain exactly the six row members")
            arrays = {key: archive[key] for key in keys}
            if any(array.dtype.kind not in "iuf" for array in arrays.values()):
                raise ValueError("stencil NPZ members must have real numeric dtypes")
            return cls(
                arrays["nodes"],
                arrays["coefficients"],
                arrays["shape_zyx"].tolist(),
                weights=arrays["weights"],
                targets=arrays["targets"],
                groups=arrays["groups"],
                cache_bytes=cache_bytes,
                spatial_index_bytes=spatial_index_bytes,
                template_cache_policy=template_cache_policy,
            )

    @classmethod
    def pairs(
        cls,
        a_xyz: ArrayLike,
        b_xyz: ArrayLike,
        origin_xyz: ArrayLike,
        spacing_xyz: ArrayLike,
        shape_zyx: Sequence[int],
        *,
        weight: ArrayLike = 1.0,
        targets: ArrayLike = 0.0,
        cache_bytes: int = 0,
        spatial_index_bytes: int = 0,
        template_cache_policy: str = "lru",
    ) -> "StencilConstraints":
        if np.asarray(a_xyz).shape != np.asarray(b_xyz).shape:
            raise ValueError("pair endpoints differ")
        a, wa, va = constraint_stencils(a_xyz, origin_xyz, spacing_xyz, shape_zyx)
        b, wb, vb = constraint_stencils(b_xyz, origin_xyz, spacing_xyz, shape_zyx)
        if not (va.all() and vb.all()):
            raise ValueError("pair outside physical grid support")
        result = cls(
            np.concatenate([a, b], axis=1),
            np.concatenate([wa, -wb], axis=1),
            shape_zyx,
            weights=weight,
            targets=targets,
            cache_bytes=cache_bytes,
            spatial_index_bytes=spatial_index_bytes,
            template_cache_policy=template_cache_policy,
        )
        check_pair_resolution(a_xyz, b_xyz, ~(result._coeff != 0).any(axis=1))
        return result

    @classmethod
    def consensus(
        cls,
        points_xyz: ArrayLike,
        groups: ArrayLike,
        length_weights: ArrayLike,
        origin_xyz: ArrayLike,
        spacing_xyz: ArrayLike,
        shape_zyx: Sequence[int],
        *,
        weight: ArrayLike = 1.0,
        cache_bytes: int = 0,
        spatial_index_bytes: int = 0,
        template_cache_policy: str = "lru",
    ) -> "StencilConstraints":
        nodes, coefficients, valid = constraint_stencils(points_xyz, origin_xyz, spacing_xyz, shape_zyx)
        if not valid.all():
            raise ValueError("sample outside physical grid support")
        return cls(
            nodes,
            coefficients,
            shape_zyx,
            weights=_real(length_weights) * _real(weight),
            groups=groups,
            cache_bytes=cache_bytes,
            spatial_index_bytes=spatial_index_bytes,
            template_cache_policy=template_cache_policy,
        )

    def _build(self, lo, hi):
        if self._postings is None:
            candidates = None
            candidate_nodes, candidate_coeff = self._nodes, self._original_coeff
        else:
            values, postings = self._postings
            # One sorted run of flat indices per (z, y) line of the box: the rows that can
            # touch it, at a cost that does not grow with the rows elsewhere in the grid.
            z, y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij")
            line = (z.ravel() * self.shape[1] + y.ravel()) * self.shape[2]
            a = np.searchsorted(values, line + lo[2], side="left")
            b = np.searchsorted(values, line + hi[2], side="left")
            counts = b - a
            starts = np.repeat(a - np.cumsum(counts) + counts, counts)
            candidates = np.unique(postings[starts + np.arange(int(counts.sum()))])
            candidate_nodes, candidate_coeff = self._nodes[candidates], self._original_coeff[candidates]
        coords = np.array(np.unravel_index(candidate_nodes.ravel(), self.shape)).T.reshape(*candidate_nodes.shape, 3)
        inside = ((coords >= lo) & (coords < hi)).all(-1) & (candidate_coeff != 0)
        touched = inside.any(1)
        if not touched.any():
            return None
        groups = self._groups
        touched_rows = np.flatnonzero(touched) if candidates is None else candidates[touched]
        selected_groups = groups[touched_rows]
        selected_groups = selected_groups[selected_groups >= 0]
        if candidates is None:
            rows = np.flatnonzero(touched | ((groups >= 0) & np.isin(groups, selected_groups)))
            inside, coords = inside[rows], coords[rows]
        else:
            rows = touched_rows
            if selected_groups.size:
                rows = np.union1d(rows, np.flatnonzero((groups >= 0) & np.isin(groups, selected_groups)))
            coords = np.array(np.unravel_index(self._nodes[rows].ravel(), self.shape)).T.reshape(
                len(rows), self._nodes.shape[1], 3
            )
            inside = ((coords >= lo) & (coords < hi)).all(-1) & (self._coeff[rows] != 0)
        coefficients, nodes = self._coeff[rows], self._nodes[rows]
        row_ids = np.broadcast_to(np.arange(len(rows))[:, None], inside.shape)
        columns = np.ravel_multi_index((coords[inside] - lo).T, hi - lo)
        matrix = coo_matrix(
            (coefficients[inside], (row_ids[inside], columns)), shape=(len(rows), math.prod(map(int, hi - lo)))
        ).tocsr()
        matrix.eliminate_zeros()
        outside = ~inside & (coefficients != 0)
        return _Template(
            matrix,
            self._weights[rows],
            self._targets[rows],
            groups[rows],
            nodes[outside],
            coefficients[outside],
            np.flatnonzero(outside),
            self._nodes.shape[1],
            rows,
        )

    def restrict(
        self, lo: Sequence[int], hi: Sequence[int], read_nodes: Callable[[NDArray[np.int64]], ArrayLike]
    ) -> QuadraticConstraints | None:
        template = self.prepare(lo, hi, read_nodes=read_nodes)
        return None if template is None else template.restrict(read_nodes)

    def prepare(
        self,
        lo: Sequence[int],
        hi: Sequence[int],
        *,
        read_nodes: Callable[[NDArray[np.int64]], ArrayLike] | None = None,
    ) -> _Template | None:
        """Return static restriction geometry with nbytes and restrict(read_nodes).

        External providers may retain this object under their own byte budget.
        It owns its static arrays; every restrict call reads current exterior values.
        An optional BlockStore reader prepares a byte-accounted location-only gather plan.
        """
        low, high = checked_integers(lo), checked_integers(hi)
        if (
            low.shape != (3,)
            or high.shape != (3,)
            or (low < 0).any()
            or (high > self.shape).any()
            or (high <= low).any()
        ):
            raise ValueError("restriction bounds outside grid")
        key = (tuple(map(int, low)), tuple(map(int, high)))
        with self._lock:
            if key in self._entries:
                self.stats["hits"] += 1
                template, _ = self._entries[key]
                self._entries.move_to_end(key)
                return template
            self.stats["misses"] += 1
        template = self._build(low, high)
        store = _plan_store(read_nodes)
        if template is not None and template.nodes.size and store is not None:
            template.gather_plan = store.prepare_nodes(template.nodes)
            template.nbytes += template.gather_plan.nbytes
        with self._lock:
            if key in self._entries:  # Another thread built the same box meanwhile.
                return self._entries[key][0]
            size = 4096 if template is None else template.nbytes
            if size <= self.max_cache_bytes and (
                self.template_cache_policy == "lru" or self.stats["bytes"] + size <= self.max_cache_bytes
            ):
                while self.stats["bytes"] + size > self.max_cache_bytes:
                    _, (_, retired) = self._entries.popitem(last=False)
                    self.stats["bytes"] -= retired
                    self.stats["evictions"] += 1
                self._entries[key] = template, size
                self.stats["bytes"] += size
        return template
