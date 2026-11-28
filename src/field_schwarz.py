"""Two-level overlapping Schwarz with a flexible-CG outer iteration for ``solve_field``.

The global problem is the one :func:`field_solver.solve_field` solves (gradient edges, discrete
pairs, exact fixed nodes, zero gauge at node 0 without anchors). It is split into owned cores of
``chunk`` nodes per axis, each solved on a crop widened by ``halo`` with its internal faces held
at the current field, exactly like :func:`block_solver.solve_blocks`. One preconditioner
application is a coarse correction followed by one 8-colour sweep of those local solves; the
outer flexible CG (Polak-Ribiere beta, six global vectors) accelerates the sweeps.

Pairs whose second endpoint lies outside a crop enter the local solve as the exact nodal
penalty ``lam * (phi[p] - field[q])**2`` through ``solve_field``'s reference term, so every
local solve is the exact Dirichlet restriction of the global operator.

This module keeps all global vectors in memory, which suits up to a few hundred million nodes.
The out-of-core form is :func:`block_solver.solve_blocks` with ``coarse_factor``.
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from numpy.typing import ArrayLike, NDArray

from field_accuracy import declared_float64, field_error_upper, outward_field_factor
from field_amg import assemble_free_operator
from field_constraints import QuadraticConstraints
from field_solver import (
    PreparedField,
    _array,
    _field_error_factor,
    _FieldOperator,
    _flux_residual_norm,
    _norm,
    _scalar,
    solve_field,
)

__all__ = ["solve_schwarz", "trilinear_prolongation"]


def _prolongation_1d(n: int, factor: int) -> sp.csr_matrix:
    """Linear interpolation from every ``factor``-th node (and the last) onto ``n`` nodes."""
    coarse = np.unique(np.append(np.arange(0, n, factor), n - 1))
    i = np.arange(n)
    k = np.clip(np.searchsorted(coarse, i, side="right") - 1, 0, max(len(coarse) - 2, 0))
    if len(coarse) == 1:
        return sp.csr_matrix(np.ones((n, 1)))
    a, c = coarse[k], coarse[k + 1]
    t = (i - a) / (c - a)
    rows = np.concatenate([i, i])
    cols = np.concatenate([k, k + 1])
    vals = np.concatenate([1 - t, t])
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, len(coarse)))


def trilinear_prolongation(shape: tuple[int, int, int], factor: int) -> sp.csr_matrix:
    """Return the ZYX C-order trilinear prolongation from a ``factor``-coarsened grid."""
    pz, py, px = (_prolongation_1d(int(n), int(factor)) for n in shape)
    return sp.kron(pz, sp.kron(py, px), format="csr")


def _scipy(a: torch.Tensor) -> sp.csr_matrix:
    a = a.to_sparse_csr().cpu()
    return sp.csr_matrix(
        (a.values().double().numpy(), a.col_indices().numpy(), a.crow_indices().numpy()), shape=tuple(a.shape)
    )


class _Coarse:
    """Galerkin coarse space ``P^T A P`` on free nodes, solved directly or by AMG-PCG.

    ``kind='trilinear'`` interpolates from every ``factor``-th node. ``kind='aggregation'``
    composes smoothed-aggregation prolongators (as in :mod:`field_amg`) until the space has
    about ``n / factor**3`` columns; it follows strong pair couplings that a geometric
    space cannot represent.
    """

    def __init__(
        self, matrix: sp.csr_matrix, shape, mask: NDArray[np.bool_], factor: int, direct_limit: int, kind: str
    ):
        if kind == "trilinear":
            p = trilinear_prolongation(shape, factor)
            p = sp.diags((~mask.ravel()).astype(np.float64)) @ p
            p = p.tocsc()
            keep = np.flatnonzero(np.diff(p.indptr))
            self.p = p[:, keep].tocsr()
            coarse = (self.p.T @ matrix @ self.p).tocsr()
        elif kind == "aggregation":
            from field_amg import _torch_hierarchy

            target = max(1, matrix.shape[0] // factor**3)
            levels, last, _ = _torch_hierarchy(matrix, "cpu", max_coarse=target, max_levels=32, dense=False)
            p = sp.identity(matrix.shape[0], format="csr")
            for _, prolong in levels:
                p = (p @ _scipy(prolong)).tocsr()
            p = sp.diags((~mask.ravel()).astype(np.float64)) @ p
            self.p = p.tocsr()
            coarse = _scipy(last) if levels else matrix
        else:
            raise ValueError("coarse kind must be trilinear or aggregation")
        self.pt = self.p.T.tocsr()
        coarse = 0.5 * (coarse + coarse.T)
        self.size = coarse.shape[0]
        self.nnz = int(coarse.nnz)
        if self.size <= direct_limit:
            self._solve: Callable[[np.ndarray], np.ndarray] = spla.factorized(coarse.tocsc())
            self.method = "direct"
        else:
            from field_amg import AMGPreconditioner

            amg = AMGPreconditioner(coarse, (self.size,), torch.zeros(self.size, dtype=torch.bool))
            self.method = "amg-pcg"

            def solve(rhs: np.ndarray) -> np.ndarray:
                def apply(v):
                    return amg.apply(torch.as_tensor(v)).numpy()

                op = spla.LinearOperator(coarse.shape, matvec=apply, dtype=np.float64)
                out, _ = spla.cg(coarse, rhs, M=op, rtol=1e-8, maxiter=500)
                return out

            self._solve = solve

    def correct(self, residual: np.ndarray) -> np.ndarray:
        return self.p @ self._solve(self.pt @ residual)


def _tiles(shape, chunk: int):
    grid = [math.ceil(n / chunk) for n in shape]
    for key in itertools.product(*(range(n) for n in grid)):
        low = np.array(key) * chunk
        yield key, low, np.minimum(low + chunk, shape)


def _dot_parts(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """A signed dot as mantissa/exponent, including products outside binary64 range."""
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        direct = float(a @ b)
    if math.isfinite(direct) and abs(direct) >= np.finfo(float).tiny:
        return math.frexp(direct)
    ex = math.frexp(float(np.abs(a).max()))[1]
    ey = math.frexp(float(np.abs(b).max()))[1]
    scaled = float(np.ldexp(a, -ex) @ np.ldexp(b, -ey))
    value, power = math.frexp(scaled)
    return value, power + ex + ey


def _dot_ratio(a: tuple[float, int], b: tuple[float, int]) -> float:
    with np.errstate(over="ignore", under="ignore"):
        return float(np.ldexp(a[0] / b[0], a[1] - b[1]))


def solve_schwarz(
    target_xyz: ArrayLike,
    weights: ArrayLike,
    spacing_xyz: ArrayLike = (1, 1, 1),
    pairs: ArrayLike | None = None,
    lam: float = 3.0,
    fixed: ArrayLike | None = None,
    *,
    chunk: int,
    halo: int,
    coarse_factor: int | None = 8,
    coarse_kind: Literal["trilinear", "aggregation"] = "trilinear",
    rtol: float = 1e-6,
    maxiter: int = 50,
    field_atol: float | None = None,
    local_rtol: float | None = None,
    local_maxiter: int = 4000,
    local_preconditioner: Literal["jacobi", "amg"] = "amg",
    device: str = "cpu",
    initial: ArrayLike | None = None,
    direct_coarse_limit: int = 200_000,
    restricted: bool = False,
    reuse_local: bool = True,
    callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Solve the ``solve_field`` system by two-level Schwarz-preconditioned flexible CG.

    Arguments mirror :func:`field_solver.solve_field` (float64 only; no continuous constraint
    rows or reference penalty yet). ``chunk`` is the owned core per axis and ``halo`` the crop
    overlap on each side; ``coarse_factor=None`` disables the coarse level (one-level Schwarz).
    ``rtol`` bounds the free-node residual relative to the reduced right-hand side; local
    solves default to ``rtol / 100``. With zero reduced RHS the residual uses an absolute threshold.
    Optional ``field_atol`` also requires the conservative grid-path bound on maximum field error.
    Its declared inputs must be representable in float64. Each outer iteration costs one sweep of local solves
    and one global operator application. Returns the field and a JSON-compatible receipt;
    ``converged`` is False when ``maxiter`` outer iterations do not reach ``rtol``.

    ``reuse_local`` (default) keeps one :class:`field_solver.PreparedField` per tile, so each
    tile's operator and AMG hierarchy are built once; retained memory grows with the tile
    count. ``restricted=True`` writes only owned cores (RAS) instead of whole crops.
    """
    started = time.perf_counter()
    if type(chunk) is not int or chunk < 1 or type(halo) is not int or halo < 0:
        raise ValueError("chunk must be a positive integer and halo a nonnegative integer")
    if coarse_factor is not None and (type(coarse_factor) is not int or coarse_factor < 2):
        raise ValueError("coarse_factor must be an integer of at least 2 or None")
    if type(maxiter) is not int or maxiter < 0:
        raise ValueError("maxiter must be a nonnegative integer")
    if coarse_kind not in ("trilinear", "aggregation"):
        raise ValueError("coarse kind must be trilinear or aggregation")
    if local_preconditioner not in ("jacobi", "amg"):
        raise ValueError("local_preconditioner must be jacobi or amg")
    if (
        type(local_maxiter) is not int
        or local_maxiter < 0
        or type(direct_coarse_limit) is not int
        or direct_coarse_limit < 0
    ):
        raise ValueError("local_maxiter and direct_coarse_limit must be nonnegative integers")
    if type(restricted) is not bool or type(reuse_local) is not bool:
        raise ValueError("restricted and reuse_local must be boolean")
    if callback is not None and not callable(callback):
        raise ValueError("callback must be callable")
    torch.empty(0, dtype=torch.float64, device=device)
    rtol = _scalar(rtol, "rtol", positive=True)
    local_rtol = _scalar(
        max(rtol / 100, math.ulp(0.0)) if local_rtol is None else local_rtol, "local_rtol", positive=True
    )
    if field_atol is not None:
        field_atol = _scalar(declared_float64(field_atol, "field_atol"), "field_atol", positive=True)
        target_xyz = declared_float64(target_xyz, "target_xyz")
        weights = declared_float64(weights, "weights")
        spacing_xyz = declared_float64(spacing_xyz, "spacing_xyz")
        lam = float(declared_float64(lam, "lam"))
        if fixed is not None:
            fixed = declared_float64(fixed, "fixed")
    lam = _scalar(lam, "lam")
    target = _array(target_xyz, "target_xyz", "cpu", dtype=torch.float64).numpy()
    if target.ndim != 4 or target.shape[-1] != 3 or min(target.shape[:3]) < 1:
        raise ValueError("target_xyz must have nonempty shape (Z, Y, X, 3)")
    shape = target.shape[:3]
    weight = _array(weights, "weights", "cpu", shape, dtype=torch.float64).numpy()
    if (weight <= 0).any():
        raise ValueError("weights must be strictly positive")
    if halo == 0 and any(n > chunk for n in shape):
        raise ValueError("a positive halo is required between multiple owned cores")
    spacing = _array(spacing_xyz, "spacing_xyz", "cpu", (3,), dtype=torch.float64).numpy()
    if (spacing <= 0).any():
        raise ValueError("spacing_xyz must be strictly positive")
    n = weight.size
    if isinstance(pairs, torch.Tensor):
        pairs = pairs.detach().cpu().numpy()
    raw_pairs = np.empty((0, 2), np.int64) if pairs is None else np.asarray(pairs)
    if raw_pairs.shape in ((0,), (0, 2)):
        raw_pairs = np.empty((0, 2), np.int64)
    if raw_pairs.ndim != 2 or raw_pairs.shape[1] != 2 or raw_pairs.dtype.kind not in "iu":
        raise ValueError("pairs must be an integer (M, 2) array")
    if ((raw_pairs < 0) | (raw_pairs >= n)).any():
        raise ValueError("pair indices are outside the flat ZYX field")
    pair_array = raw_pairs[raw_pairs[:, 0] != raw_pairs[:, 1]].astype(np.int64, copy=False)
    if not lam:
        pair_array = pair_array[:0]
    # Uniform changes of energy units leave both the solution and relative residual unchanged.
    # Keep ordinary inputs untouched and avoid demoting a weak coefficient into subnormals.
    lam = lam if len(pair_array) else 0.0
    exponent = math.frexp(max(float(weight.max()), lam))[1] - 1
    smallest = min(float(weight.min()), lam) if lam else float(weight.min())
    if abs(exponent) < 330 or (exponent > 0 and math.frexp(smallest)[1] - exponent < -1021):
        exponent = 0
    if exponent:
        weight = np.ldexp(weight, -exponent)
        lam = math.ldexp(lam, -exponent)

    fixed_values = np.zeros(shape)
    mask = np.zeros(shape, dtype=bool)
    if fixed is not None:
        declared = _array(fixed, "fixed", "cpu", shape, allow_nan=True, dtype=torch.float64).numpy()
        mask = np.isfinite(declared)
        fixed_values[mask] = declared[mask]
    x = (
        np.zeros(n)
        if initial is None
        else _array(initial, "initial", "cpu", shape, dtype=torch.float64).numpy().flatten()
    )
    gauge: dict[str, Any] = dict(kind="fixed", count=int(mask.sum()))
    if not mask.any():
        mask.flat[0] = True  # The global zero gauge stays fixed in every local solve.
        gauge = dict(kind="zero", flat_index=0, value=0.0)

    # Global free-node operator and reduced right-hand side, as solve_field assembles them.
    w_t = torch.as_tensor(weight)
    pairs_t = torch.as_tensor(pair_array) if len(pair_array) else None
    operator = _FieldOperator(w_t, pairs_t, float(lam))
    mask_t = torch.as_tensor(mask)
    target_t = torch.as_tensor(target)
    b_t = operator.rhs(target_t, spacing.tolist())
    b_t -= operator.matvec(torch.as_tensor(fixed_values))
    b_t[mask_t] = 0
    b = b_t.numpy().ravel()

    def matvec(v: np.ndarray) -> np.ndarray:
        out = operator.matvec(torch.as_tensor(v.reshape(shape))).numpy().ravel()
        out[mask.ravel()] = 0
        return out

    if not np.isfinite(operator.diagonal.numpy()).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite global operator or reduced right-hand side")
    rhs_norm = _norm(b_t)
    if not math.isfinite(rhs_norm):
        raise ValueError("reduced right-hand side norm is outside float64 range")
    x[mask.ravel()] = 0
    r = b - matvec(x)
    free_count = n - int(mask.sum())
    factor = None
    if field_atol is not None:
        minimum = min((float(w.min()) for _, _, w in operator.edges if w.numel()), default=float(weight.min()))
        if minimum <= 0 and free_count:
            raise ValueError("positive grid edge not representable for field_atol")
        # The exact arithmetic mean of two positive nodal weights is at least their minimum.
        factor = outward_field_factor(_field_error_factor(shape, free_count, float(weight.min()), has_fixed=True))
        if factor and rhs_norm:
            local_rtol = min(local_rtol, max(field_atol / factor / rhs_norm / 100, math.ulp(0.0)))

    def measure(residual):
        norm = _norm(torch.from_numpy(residual))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            physical_norm = float(np.ldexp(norm, exponent))
        relative = norm / rhs_norm if rhs_norm else physical_norm
        bound = None if factor is None else (0.0 if norm == 0 else norm * factor)
        accepted = relative <= rtol and (field_atol is None or bound <= field_atol)
        return relative, physical_norm, bound, accepted

    relative, physical_norm, bound, accepted = measure(r)
    need_work = not accepted and maxiter > 0
    setup_started = time.perf_counter()
    coarse = None
    if coarse_factor is not None and need_work:
        matrix = assemble_free_operator(weight, mask, pairs=pair_array if len(pair_array) else None, lam=float(lam))
        coarse = _Coarse(matrix, shape, mask, coarse_factor, direct_coarse_limit, coarse_kind)
        del matrix
    coarse_seconds = time.perf_counter() - setup_started

    tiles = list(_tiles(shape, chunk)) if need_work else []
    shape_a = np.array(shape)
    flat_index = np.arange(n).reshape(shape) if need_work and len(pair_array) else None
    stats = dict(local_solves=0, local_iterations=0, local_seconds=0.0, nonconverged=0)
    workspaces: dict[tuple[int, ...], PreparedField] = {}
    endpoints = [np.stack(np.unravel_index(pair_array[:, j], shape), axis=1) for j in (0, 1)] if need_work else []
    position = np.empty(n if need_work and len(pair_array) else 0, np.int64)

    def sweep(field: np.ndarray) -> np.ndarray:
        """One 8-colour sweep of exact-Dirichlet local solves, in place on the full field."""
        for colour in range(8):
            for key, low, high in tiles:
                if (key[0] % 2) * 4 + (key[1] % 2) * 2 + key[2] % 2 != colour:
                    continue
                lo, hi = np.maximum(low - halo, 0), np.minimum(high + halo, shape_a)
                crop = tuple(slice(int(a), int(c)) for a, c in zip(lo, hi))
                crop_shape = tuple(int(c - a) for a, c in zip(lo, hi))
                current = field[crop]
                local_fixed = np.where(mask[crop], fixed_values[crop], np.nan)
                for axis in range(3):
                    for side, internal in ((0, lo[axis] > 0), (-1, hi[axis] < shape[axis])):
                        if internal:
                            plane: list[slice | int] = [slice(None)] * 3
                            plane[axis] = side
                            local_fixed[tuple(plane)] = current[tuple(plane)]
                local_pairs = None
                reference = None
                reference_weight: Any = 0.0
                rows: QuadraticConstraints | None = None
                if len(pair_array):
                    assert flat_index is not None
                    inside = [np.all((c >= lo) & (c < hi), axis=1) for c in endpoints]
                    local_index = flat_index[crop].ravel()
                    position[local_index] = np.arange(local_index.size)
                    both = inside[0] & inside[1]
                    local_pairs = position[pair_array[both]]
                    # A pair leaving the crop is the exact nodal penalty lam*(phi[p]-field[q])**2.
                    flat_field = field.ravel()
                    cut_at, cut_value = [], []
                    for here, there in ((0, 1), (1, 0)):
                        cut = inside[here] & ~inside[there]
                        cut_at.append(position[pair_array[cut, here]])
                        cut_value.append(flat_field[pair_array[cut, there]])
                    at, value = np.concatenate(cut_at), np.concatenate(cut_value)
                    if reuse_local:
                        # The same penalties as continuous rows, whose structure is static per tile,
                        # so the tile's operator and AMG hierarchy are reused across visits.
                        m = len(local_pairs)
                        size = int(np.prod(crop_shape))
                        matrix = sp.csr_matrix(
                            (
                                np.concatenate([np.ones(m), -np.ones(m), np.ones(len(at))]),
                                (
                                    np.concatenate([np.arange(m), np.arange(m), m + np.arange(len(at))]),
                                    np.concatenate([local_pairs[:, 0], local_pairs[:, 1], at]),
                                ),
                            ),
                            shape=(m + len(at), size),
                        )
                        rows = QuadraticConstraints(
                            matrix, weights=float(lam), targets=np.concatenate([np.zeros(m), value])
                        )
                        local_pairs = None
                    elif len(at):
                        rw = np.zeros(crop_shape)
                        numerator = np.zeros(crop_shape)
                        np.add.at(rw.reshape(-1), at, lam)
                        np.add.at(numerator.reshape(-1), at, lam * value)
                        reference = np.divide(numerator, rw, out=np.zeros(crop_shape), where=rw > 0)
                        reference_weight = rw
                prepared = None
                if reuse_local:
                    prepared = workspaces.setdefault(key, PreparedField())
                tic = time.perf_counter()
                result, info = solve_field(
                    target[crop],
                    weight[crop],
                    spacing,
                    pairs=local_pairs,
                    lam=lam,
                    fixed=local_fixed,
                    reference=reference,
                    reference_weight=reference_weight,
                    initial=current,
                    device=device,
                    dtype="float64",
                    rtol=local_rtol,
                    maxiter=local_maxiter,
                    preconditioner=local_preconditioner,
                    constraints=rows,
                    prepared=prepared,
                )
                stats["local_seconds"] += time.perf_counter() - tic
                stats["local_solves"] += 1
                stats["local_iterations"] += int(info["iterations"])
                if not info["converged"]:
                    stats["nonconverged"] += 1
                if restricted:
                    owned = tuple(slice(int(a - c), int(d - c)) for a, d, c in zip(low, high, lo))
                    field[tuple(slice(int(a), int(d)) for a, d in zip(low, high))] = np.asarray(result)[owned]
                else:
                    # Same-colour crops are disjoint, so the whole crop minimiser is kept: every
                    # local solve then lowers the global energy, which RAS does not guarantee.
                    field[crop] = np.asarray(result)
        return field

    def precondition(x: np.ndarray, r: np.ndarray) -> np.ndarray:
        """z = S(x) - x, with S = coarse correction of r followed by one sweep."""
        trial = x + (coarse.correct(r) if coarse is not None else 0.0)
        trial[mask.ravel()] = 0
        field = (trial.reshape(shape) + fixed_values).copy()
        field = sweep(field)
        z = field.ravel() - fixed_values.ravel() - x
        z[mask.ravel()] = 0
        return z

    history = [relative]
    reason = "maxiter"
    iterations = sweeps = 0
    p = None
    previous_r = r
    previous_rz = (0.0, 0)
    while not accepted and iterations < maxiter:
        z = precondition(x, r)
        sweeps += 1
        rz = _dot_parts(r, z)
        if rz[0] <= 0 or not math.isfinite(rz[0]):
            reason = "breakdown"
            break
        if p is None:
            p = z.copy()
        else:
            beta = _dot_ratio(_dot_parts(z, r - previous_r), previous_rz)
            if not math.isfinite(beta):
                reason = "breakdown"
                break
            p = z + beta * p
        q = matvec(p)
        curvature = _dot_parts(p, q)
        if curvature[0] <= 0 or not math.isfinite(curvature[0]):
            reason = "breakdown"
            break
        alpha = _dot_ratio(rz, curvature)
        if not math.isfinite(alpha):
            reason = "breakdown"
            break
        x += alpha * p
        previous_r, previous_rz = r, rz
        r = r - alpha * q
        iterations += 1
        relative, physical_norm, bound, accepted = measure(r)
        if accepted or iterations == maxiter:
            # A recurrence may drift. Reconsider the assembled field and restart the direction
            # if more work is required, retaining the caller's original sweep budget.
            r = b - matvec(x)
            relative, physical_norm, bound, accepted = measure(r)
            p = None
        history.append(relative)
        if callback is not None:
            callback(dict(iteration=iterations, relative_residual=relative))
    relative, physical_norm, bound, converged = measure(b - matvec(x))
    history[-1] = relative
    field = (x.reshape(shape) + fixed_values).copy()
    field[mask] = fixed_values[mask]
    field_residual_norm = field_residual_upper = None
    max_anchor_error = None
    if field_atol is not None:
        max_anchor_error = float(np.max(np.abs(field[mask] - fixed_values[mask]), initial=0.0))
        checked, upper = _flux_residual_norm(
            operator, target_t, spacing, torch.from_numpy(field), mask_t, roundoff=True, nodal_weights=w_t
        )
        bound = field_error_upper(factor, upper)
        with np.errstate(over="ignore", under="ignore"):
            field_residual_norm = float(np.ldexp(checked, exponent))
            field_residual_upper = float(np.ldexp(upper, exponent))
        converged = relative <= rtol and max_anchor_error == 0 and math.isfinite(bound) and bound <= field_atol
        if relative <= rtol and not converged:
            reason = "field_accuracy"
    with np.errstate(over="ignore", under="ignore"):
        physical_scale = float(np.ldexp(rhs_norm, exponent)) if rhs_norm else 1.0
    receipt = dict(
        converged=converged,
        reason="converged" if converged else reason,
        convergence_criterion="residual" if field_atol is None else "residual_and_field_error_bound",
        iterations=iterations,
        sweeps=sweeps,
        relative_residual=relative if math.isfinite(relative) else None,
        residual_norm=physical_norm if math.isfinite(physical_norm) else None,
        residual_scale=physical_scale if math.isfinite(physical_scale) else None,
        field_residual_norm=field_residual_norm
        if field_residual_norm is not None and math.isfinite(field_residual_norm)
        else None,
        field_residual_upper=field_residual_upper
        if field_residual_upper is not None and math.isfinite(field_residual_upper)
        else None,
        field_atol=field_atol,
        field_error_bound=bound if max_anchor_error == 0 and bound is not None and math.isfinite(bound) else None,
        max_anchor_error=max_anchor_error,
        residual_history=[v if math.isfinite(v) else None for v in history],
        gauge=gauge,
        tiles=len(tiles) if need_work else math.prod(math.ceil(size / chunk) for size in shape),
        chunk=chunk,
        halo=halo,
        coarse=None
        if coarse is None
        else dict(
            kind=coarse_kind,
            factor=coarse_factor,
            size=coarse.size,
            nnz=coarse.nnz,
            method=coarse.method,
            setup_s=coarse_seconds,
        ),
        local=dict(stats, preconditioner=local_preconditioner, rtol=local_rtol),
        elapsed_s=time.perf_counter() - started,
    )
    return field, receipt
