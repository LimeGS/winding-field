"""Matrix-free weighted gradient/fibre least squares on a nonperiodic ZYX grid."""

import math
import sys
import time
from functools import partial
from typing import Any, Literal, overload

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from scipy.fft import dctn, dstn, idctn, idstn

import field_kernels
from field_accuracy import declared_float64, field_error_upper, outward_field_factor


class _SpectralPreconditioner:
    """Inverse constant-weight index-space Laplacian on supported free nodes."""

    def __init__(self, weights: torch.Tensor, mask: torch.Tensor) -> None:
        if weights.device.type != "cpu" or weights.dtype != torch.float64:
            raise ValueError("spectral preconditioning requires CPU float64")
        self.mask = mask.numpy().copy()
        self.shape = tuple(weights.shape)
        self.anchor = 0
        faces = np.ones(self.shape, dtype=bool)
        faces[1:-1, 1:-1, 1:-1] = False
        if self.mask.all():
            self.kind = "all_fixed"
        elif self.mask.sum() == 1:
            self.kind = "point"
            self.anchor = int(np.flatnonzero(self.mask)[0])
        elif np.array_equal(self.mask, faces):
            self.kind = "faces"
        else:
            raise ValueError("spectral preconditioning requires one fixed node, exactly six full faces, or all fixed")
        with np.errstate(over="ignore", invalid="ignore"):
            self.alpha = float(np.mean(weights.numpy(), dtype=np.float64))
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("spectral mean weight must be positive and finite")
        shape = self.shape if self.kind == "point" else tuple(max(0, n - 2) for n in self.shape)
        self.inverse: NDArray[np.float64]
        if self.kind == "all_fixed":
            self.inverse = np.empty(0, dtype=np.float64)
            return
        eigenvalues = np.zeros(shape, dtype=np.float64)
        for axis, n in enumerate(shape):
            k = np.arange(n) if self.kind == "point" else np.arange(1, n + 1)
            length = n if self.kind == "point" else n + 1
            view = [1, 1, 1]
            view[axis] = n
            eigenvalues += (4 * np.sin(np.pi * k / (2 * length)) ** 2).reshape(view)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            denominator = self.alpha * eigenvalues
            nonzero = np.ones(shape, dtype=bool)
            if self.kind == "point":
                nonzero[0, 0, 0] = False
            self.inverse = np.zeros(shape, dtype=np.float64)
            np.divide(1, denominator, out=self.inverse, where=nonzero)
        if (
            not np.isfinite(denominator).all()
            or (denominator[nonzero] <= 0).any()
            or not np.isfinite(self.inverse).all()
            or (self.inverse[nonzero] <= 0).any()
        ):
            raise ValueError("spectral denominator and inverse must be positive and finite")

    def apply(self, residual: torch.Tensor) -> torch.Tensor:
        r = residual.numpy()
        if self.kind == "point":
            q = r.copy()
            q[self.mask] = 0
            q.flat[self.anchor] = -np.sum(q, dtype=np.float64)
            y = idctn(dctn(q, type=2, norm="ortho", workers=1) * self.inverse, type=2, norm="ortho", workers=1)
            out = y - y.flat[self.anchor]
            out[self.mask] = 0
        else:
            out = np.zeros(self.shape, dtype=np.float64)
            if self.kind == "faces":
                interior = (slice(1, -1),) * 3
                out[interior] = idstn(
                    dstn(r[interior], type=1, norm="ortho", workers=1) * self.inverse,
                    type=1,
                    norm="ortho",
                    workers=1,
                )
        return torch.from_numpy(out)


class _FieldOperator:
    """Unanchored graph Laplacian on validated tensors; shared by solve and tests."""

    def __init__(self, weights, pairs, lam):
        self.edges = []
        self.diagonal = torch.zeros_like(weights)
        for axis in range(3):
            lo, hi = [slice(None)] * 3, [slice(None)] * 3
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            lo, hi = tuple(lo), tuple(hi)
            w = 0.5 * weights[lo] + 0.5 * weights[hi]
            self.edges.append((lo, hi, w))
            self.diagonal[lo] += w
            self.diagonal[hi] += w
        self.pairs = None
        self.lam = lam
        if pairs is not None and pairs.numel() and lam:
            # Self-pairs contribute zero to both the operator and its diagonal.
            pairs = pairs[pairs[:, 0] != pairs[:, 1]]
            self.pairs = pairs[:, 0], pairs[:, 1]
            counts = torch.full((len(pairs),), lam, dtype=weights.dtype, device=weights.device)
            for endpoint in self.pairs:
                self.diagonal.view(-1).index_add_(0, endpoint, counts)

    def matvec(self, field, *, out=None, scratch=None):
        # Optional buffers belong to this single solve, never to its input/output.
        out = torch.zeros_like(field) if out is None else out.zero_()
        for lo, hi, weight in self.edges:
            if scratch is None:
                flux = (field[hi] - field[lo]) * weight
            else:
                flux = scratch[lo]
                torch.sub(field[hi], field[lo], out=flux)
                flux.mul_(weight)
            out[lo] -= flux
            out[hi] += flux
        if self.pairs is not None:
            p, q = self.pairs
            delta = self.lam * (field.view(-1)[p] - field.view(-1)[q])
            out.view(-1).index_add_(0, p, delta)
            out.view(-1).index_add_(0, q, -delta)
        return out

    def rhs(self, target_xyz, spacing_xyz):
        out = torch.zeros_like(self.diagonal)
        for axis, (lo, hi, weight) in enumerate(self.edges):
            g = target_xyz[..., 2 - axis]
            flux = weight * ((0.5 * g[lo] + 0.5 * g[hi]) * spacing_xyz[2 - axis])
            out[lo] -= flux
            out[hi] += flux
        return out


def _scalar(value, name, positive=False):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite scalar") from exc
    if not math.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return value


def _array(value, name, device, shape=None, allow_nan=False, *, dtype=torch.float32):
    is_complex = value.is_complex() if isinstance(value, torch.Tensor) else np.iscomplexobj(value)
    if is_complex:
        raise ValueError(f"{name} must be real")
    if isinstance(value, np.ndarray) and not value.flags.writeable:
        value = value.copy()
    try:
        result = torch.as_tensor(value, dtype=dtype, device=device).detach()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a real array") from exc
    if shape is not None and tuple(result.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    invalid = torch.isinf(result) if allow_nan else ~torch.isfinite(result)
    if invalid.any():
        raise ValueError(f"{name} contains nonfinite values (or exceeds {dtype} range)")
    return result.contiguous()


def _norm(value):
    # Float32 squares fit in float64. For extreme float64 data even that reduction
    # can under/overflow, so rescale before squaring (LAPACK's xLASSQ principle).
    norm = float(torch.linalg.vector_norm(value, dtype=torch.float64))
    if value.dtype != torch.float64 or 1e-145 < norm < math.inf:
        return norm
    peak = float(value.abs().amax())
    if peak == 0 or not math.isfinite(peak):
        return peak
    return peak * float(torch.linalg.vector_norm(value / peak))


def _pcg_dot(left, right):
    """Return mantissa/exponent when an FP64 dot would overflow or underflow."""
    left, right = left.reshape(-1), right.reshape(-1)
    value = float(torch.dot(left, right))
    if left.dtype != torch.float64 or 1e-290 <= abs(value) < math.inf:
        return value, 0
    a, b = float(left.abs().amax()), float(right.abs().amax())
    if a == 0 or b == 0 or not math.isfinite(a) or not math.isfinite(b):
        return value, 0
    ma, ea = math.frexp(a)
    mb, eb = math.frexp(b)
    return float(torch.dot(left / a, right / b)) * ma * mb, ea + eb


def _pcg_ratio(a, exp_a, b, exp_b):
    if exp_a == exp_b:
        return a / b
    ma, ea = math.frexp(a)
    mb, eb = math.frexp(b)
    try:
        return math.ldexp(ma / mb, ea + exp_a - eb - exp_b)
    except OverflowError:
        return math.inf


def _flux_residual_norm(
    operator,
    target,
    spacing,
    field,
    mask,
    *,
    reference=None,
    reference_weight=0.0,
    constraints=None,
    extra=None,
    constraint_residual=None,
    roundoff=False,
    nodal_weights=None,
):
    """Free residual of the returned field, summing FP64 edge misfits before divergence.

    Unlike subtracting a large fixed-column contribution from the RHS, an exact
    small edge increment remains observable even next to a large constant offset.
    """
    x = field.to(torch.float64)
    residual = torch.zeros_like(x)
    for axis, (lo, hi, w) in enumerate(operator.edges):
        g = target[..., 2 - axis]
        step = (0.5 * g[lo].double() + 0.5 * g[hi].double()) * spacing[2 - axis]
        flux = (step - (x[hi] - x[lo])) * w
        residual[lo] -= flux
        residual[hi] += flux
    if operator.pairs is not None:
        p, q = operator.pairs
        delta = operator.lam * (x.view(-1)[p] - x.view(-1)[q])
        residual.view(-1).index_add_(0, p, -delta)
        residual.view(-1).index_add_(0, q, delta)
    if reference is not None:
        residual += (reference.double() - x) * reference_weight
    if constraint_residual is not None:
        residual += constraint_residual.reshape_as(x)
    elif constraints is not None:
        from field_constraints import _QuadraticOperator

        if type(extra) is _QuadraticOperator:
            # A legacy device-only provider can still use our standard operator.
            # Reuse a prepared float64 matrix, even on the optional accuracy path.
            if extra.a.dtype != torch.float64 or extra.a.device != x.device:
                extra = _QuadraticOperator(constraints, x.device, np.float64, layout="csr")
        else:
            try:
                extra = _constraint_operator(constraints, x.device, torch.float64)
            except TypeError as exc:
                raise ValueError("a custom constraint must provide a float64 operator for the accuracy check") from exc
        if hasattr(extra, "center_weight"):
            misfit = extra.target - torch.sparse.mm(extra.a, x.reshape(-1, 1)).reshape(-1)
            residual += torch.sparse.mm(extra.at, extra.center_weight(misfit).reshape(-1, 1)).reshape_as(x)
        else:
            residual += extra.rhs().reshape_as(x) - extra.matvec(x)
    residual[mask] = 0
    measured = _norm(residual)
    if not roundoff:
        return measured
    if constraint_residual is not None:
        return measured, math.inf
    from field_accuracy import flux_norm_bounds

    _, upper = flux_norm_bounds(
        operator,
        target,
        spacing,
        field,
        mask,
        reference=reference,
        reference_weight=reference_weight,
        constraints=constraints,
        nodal_weights=nodal_weights,
    )
    return measured, upper


def _field_error_factor(shape, free_count, min_weight, *, has_fixed, max_reference=0.0, min_reference=0.0):
    """Bound ||e||∞ / ||r||₂ for a positive-edge grid with hard or soft pinning."""
    if not free_count:
        return 0.0
    diameter = sum(n - 1 for n in shape)
    # A path from any node to an anchor costs at most D / min_weight in resistance.
    # With a soft anchor include its edge to ground in that same path.
    resistance = diameter / min_weight
    if not has_fixed:
        if max_reference <= 0:
            raise ValueError("a fixed node or reference penalty is required for the grid path bound")
        resistance += 1.0 / max_reference
    factor = resistance * math.sqrt(free_count)
    # A uniform positive floor also gives lambda_min(A_FF) >= min_reference.
    return min(factor, 1.0 / min_reference) if min_reference > 0 else factor


def _representable_scalar(value, name, dtype):
    """Narrow an enabled coefficient once; reject loss of the term or overflow."""
    with np.errstate(under="ignore", over="ignore"):
        cast = float(np.float32(value)) if dtype == torch.float32 else value
    if not math.isfinite(cast) or (value > 0 and cast == 0):
        raise ValueError(f"{name} is not representable in {dtype}")
    return cast


def _check_reference_cast(source, result):
    """A positive nodal reference cannot disappear and silently change the gauge."""
    if result.dtype != torch.float32:
        return
    if isinstance(source, torch.Tensor):
        if source.dtype != torch.float64:
            return
        vanished = ((source != 0) & (result.to(source.device) == 0)).any()
    else:
        original = np.asarray(source)
        if original.dtype.kind != "f" or original.dtype.itemsize <= 4:
            return
        vanished = np.any((original != 0) & (original.astype(np.float32) == 0))
    if vanished:
        raise ValueError("reference_weight contains a nonzero value not representable in torch.float32")


def _anchors_constant(constraints, extra, weight):
    # QuadraticConstraints knows the row sums before forming normal equations.
    # Existing operator-only providers can establish the same condition via A·1.
    if hasattr(constraints, "constant_gauge"):
        precision = np.float32 if weight.dtype == torch.float32 else np.float64
        declaration = constraints.constant_gauge(precision)
    else:
        declaration = getattr(constraints, "anchors_constant", None)
    if declaration is not None and not declaration:
        return bool(declaration)
    # A narrowing cast can erase the signed row sum even if every individual
    # nonzero coefficient survived (e.g. 1 and -1 + 1e-8 in float32).
    response = extra.matvec(torch.ones_like(weight))
    if not torch.isfinite(response).all():
        raise ValueError("constraint response to a constant is nonfinite")
    survives = bool(response.any())
    if declaration and not survives:
        raise ValueError("the absolute constraint gauge is not representable in the selected dtype")
    return survives


def _constraint_operator(constraints, device, dtype):
    if constraints is None:
        return None
    if dtype == torch.float32:
        return constraints.operator(device)  # Preserve the existing device-only protocol.
    return constraints.operator(device, np.float64, layout="csr")


def _amg_preconditioner(weight, mask, pairs, lam, constraints, reference_weight):
    from field_amg import AMGPreconditioner, assemble_free_operator

    rw = reference_weight.detach().cpu().numpy() if isinstance(reference_weight, torch.Tensor) else reference_weight
    matrix = assemble_free_operator(
        weight.detach().cpu().numpy(),
        mask.detach().cpu().numpy(),
        pairs=None if pairs is None else pairs.detach().cpu().numpy(),
        lam=lam,
        constraints=constraints,
        reference_weight=rw,
    )
    # The hierarchy is stored and applied in float32 for every solve precision: CG keeps its
    # float64 iterates, and the float32 V-cycle needs the same iterations at half the memory.
    return AMGPreconditioner(matrix, tuple(weight.shape), mask.clone(), device=weight.device, dtype=torch.float32)


class PreparedField:
    """Own static operators for one block; anchors and constraint targets stay live.

    Retains one target/weight snapshot and static constraint arrays. Reuse compares
    values as well as geometry/dtype/device, including mutations through NumPy
    aliases that bypass Torch version counters. Retention is not a peak-RAM bound.
    """

    def __init__(self) -> None:
        self.signature: tuple[Any, ...] | None = None
        self.preconditioner_policy: str | None = None
        self.spectral: _SpectralPreconditioner | None = None
        self.amg: Any = None

    @property
    def retained_bytes(self) -> int:
        """Conservative CPU + device storage, including full backing allocations.

        Shared buffers may be counted twice. This bounds retained workspace data,
        not allocator reservation or transient solve/assembly memory.
        """

        def size(value):
            overhead = sys.getsizeof(value)
            if isinstance(value, torch.Tensor):
                if value.layout == torch.sparse_coo:
                    return overhead + size(value._indices()) + size(value._values())
                if value.layout == torch.sparse_csr:
                    return overhead + size(value.crow_indices()) + size(value.col_indices()) + size(value.values())
                return overhead + value.untyped_storage().nbytes()
            if isinstance(value, np.ndarray):
                return overhead + (size(value.base) if value.base is not None else value.nbytes)
            if isinstance(value, dict):
                return overhead + sum(size(k) + size(v) for k, v in value.items())
            if isinstance(value, (tuple, list)):
                return overhead + sum(map(size, value))
            if hasattr(value, "__dict__"):
                return overhead + size(vars(value))
            return overhead

        return int(size(self))

    def bind(self, target, weights, spacing, constraints):
        arrays = () if constraints is None else constraints._structural_arrays()
        rows = None if constraints is None else constraints.matrix.shape
        signature = (tuple(target.shape), target.dtype, target.device, tuple(spacing), rows)
        if self.signature is None:
            self.target, self.weights = target.clone(), weights.clone()
            self.structure = tuple(a.copy() for a in arrays)
            self.operator = _FieldOperator(self.weights, None, 0)
            self.extra = _constraint_operator(constraints, weights.device, weights.dtype)
            self.gradient_rhs = self.operator.rhs(self.target, spacing)
            self.work = tuple(torch.empty_like(weights) for _ in range(5))
            self.signature = signature
        elif (
            self.signature != signature
            or not torch.equal(target, self.target)
            or not torch.equal(weights, self.weights)
            or len(arrays) != len(self.structure)
            or any(not np.array_equal(a, b) for a, b in zip(arrays, self.structure))
        ):
            raise ValueError("prepared field inputs changed; create a new workspace")
        if self.extra is not None:
            self.extra.target = _array(
                constraints.targets, "targets", weights.device, (constraints.matrix.shape[0],), dtype=weights.dtype
            ).clone()
        return self.operator, self.extra, self.gradient_rhs.clone()

    def bind_preconditioner(
        self, policy: str, weights: torch.Tensor, mask: torch.Tensor, constraints: Any = None
    ) -> Any:
        if self.preconditioner_policy is not None and self.preconditioner_policy != policy:
            raise ValueError("prepared preconditioner policy changed; create a new workspace")
        if policy == "amg":
            # The hierarchy depends on weights, constraint rows and the fixed mask; bind()
            # already pins the first two, so only a changed mask needs a new hierarchy.
            if self.amg is None or not torch.equal(self.amg.mask, mask):
                self.amg = _amg_preconditioner(weights, mask, None, 0.0, constraints, 0.0)
            self.preconditioner_policy = policy
            return self.amg
        if policy == "spectral":
            if self.spectral is None:
                self.spectral = _SpectralPreconditioner(weights, mask)
            elif not np.array_equal(self.spectral.mask, mask.numpy()):
                raise ValueError("prepared spectral fixed mask changed; create a new workspace")
        self.preconditioner_policy = policy
        return self.spectral


@overload
def solve_field(
    target_xyz: ArrayLike | torch.Tensor,
    weights: ArrayLike | torch.Tensor,
    spacing_xyz: ArrayLike | torch.Tensor = (1, 1, 1),
    pairs: ArrayLike | torch.Tensor | None = None,
    lam: float = 3.0,
    fixed: ArrayLike | torch.Tensor | None = None,
    reference: ArrayLike | torch.Tensor | None = None,
    reference_weight: ArrayLike | torch.Tensor = 0.0,
    initial: ArrayLike | torch.Tensor | None = None,
    device: str | torch.device = "cpu",
    rtol: float = 1e-5,
    maxiter: int | np.integer[Any] = 4000,
    constraints: Any = None,
    *,
    dtype: Literal["float32"] = "float32",
    prepared: PreparedField | None = None,
    return_tensor: Literal[False] = False,
    preconditioner: Literal["jacobi", "spectral", "amg"] = "jacobi",
    kernel: Literal["eager", "fused"] = "eager",
    field_atol: float | None = None,
) -> tuple[NDArray[np.float32], dict[str, Any]]: ...


@overload
def solve_field(
    target_xyz: ArrayLike | torch.Tensor,
    weights: ArrayLike | torch.Tensor,
    spacing_xyz: ArrayLike | torch.Tensor = (1, 1, 1),
    pairs: ArrayLike | torch.Tensor | None = None,
    lam: float = 3.0,
    fixed: ArrayLike | torch.Tensor | None = None,
    reference: ArrayLike | torch.Tensor | None = None,
    reference_weight: ArrayLike | torch.Tensor = 0.0,
    initial: ArrayLike | torch.Tensor | None = None,
    device: str | torch.device = "cpu",
    rtol: float = 1e-5,
    maxiter: int | np.integer[Any] = 4000,
    constraints: Any = None,
    *,
    dtype: Literal["float64"],
    prepared: PreparedField | None = None,
    return_tensor: Literal[False] = False,
    preconditioner: Literal["jacobi", "spectral", "amg"] = "jacobi",
    kernel: Literal["eager", "fused"] = "eager",
    field_atol: float | None = None,
) -> tuple[NDArray[np.float64], dict[str, Any]]: ...


@overload
def solve_field(
    target_xyz: ArrayLike | torch.Tensor,
    weights: ArrayLike | torch.Tensor,
    spacing_xyz: ArrayLike | torch.Tensor = (1, 1, 1),
    pairs: ArrayLike | torch.Tensor | None = None,
    lam: float = 3.0,
    fixed: ArrayLike | torch.Tensor | None = None,
    reference: ArrayLike | torch.Tensor | None = None,
    reference_weight: ArrayLike | torch.Tensor = 0.0,
    initial: ArrayLike | torch.Tensor | None = None,
    device: str | torch.device = "cpu",
    rtol: float = 1e-5,
    maxiter: int | np.integer[Any] = 4000,
    constraints: Any = None,
    *,
    dtype: Literal["float32", "float64"] = "float32",
    prepared: PreparedField | None = None,
    return_tensor: Literal[True],
    preconditioner: Literal["jacobi", "spectral", "amg"] = "jacobi",
    kernel: Literal["eager", "fused"] = "eager",
    field_atol: float | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]: ...


@overload
def solve_field(
    target_xyz: ArrayLike | torch.Tensor,
    weights: ArrayLike | torch.Tensor,
    spacing_xyz: ArrayLike | torch.Tensor = (1, 1, 1),
    pairs: ArrayLike | torch.Tensor | None = None,
    lam: float = 3.0,
    fixed: ArrayLike | torch.Tensor | None = None,
    reference: ArrayLike | torch.Tensor | None = None,
    reference_weight: ArrayLike | torch.Tensor = 0.0,
    initial: ArrayLike | torch.Tensor | None = None,
    device: str | torch.device = "cpu",
    rtol: float = 1e-5,
    maxiter: int | np.integer[Any] = 4000,
    constraints: Any = None,
    *,
    dtype: Literal["float32", "float64"] = "float32",
    prepared: PreparedField | None = None,
    return_tensor: bool = False,
    preconditioner: Literal["jacobi", "spectral", "amg"] = "jacobi",
    kernel: Literal["eager", "fused"] = "eager",
    field_atol: float | None = None,
) -> tuple[NDArray[np.float32] | NDArray[np.float64] | torch.Tensor, dict[str, Any]]: ...


@torch.no_grad()
def solve_field(
    target_xyz: ArrayLike | torch.Tensor,
    weights: ArrayLike | torch.Tensor,
    spacing_xyz: ArrayLike | torch.Tensor = (1, 1, 1),
    pairs: ArrayLike | torch.Tensor | None = None,
    lam: float = 3.0,
    fixed: ArrayLike | torch.Tensor | None = None,
    reference: ArrayLike | torch.Tensor | None = None,
    reference_weight: ArrayLike | torch.Tensor = 0.0,
    initial: ArrayLike | torch.Tensor | None = None,
    device: str | torch.device = "cpu",
    rtol: float = 1e-5,
    maxiter: int | np.integer[Any] = 4000,
    constraints: Any = None,
    *,
    dtype: Literal["float32", "float64"] = "float32",
    prepared: PreparedField | None = None,
    return_tensor: bool = False,
    preconditioner: Literal["jacobi", "spectral", "amg"] = "jacobi",
    kernel: Literal["eager", "fused"] = "eager",
    field_atol: float | None = None,
) -> tuple[NDArray[np.float32] | NDArray[np.float64] | torch.Tensor, dict[str, Any]]:
    """Return a ZYX field and a JSON-compatible solver receipt (float32 by default).

    Minimize sum_edges w_e*(phi[v]-phi[u]-h_e*mean(g_e))**2 +
    lam*sum_pairs (phi[p]-phi[q])**2 + sum(reference_weight*(phi-reference)**2).
    Edge weights are arithmetic means of strictly positive nodal weights.
    Gradients have XYZ components in field units per physical coordinate unit;
    spacing_xyz contains physical distances between grid samples. Pairs are an
    integer (M, 2) array of flat ZYX indices; duplicates retain their multiplicity.

    fixed is ZYX, NaN at free nodes, finite at exact constraints (represented in
    the selected dtype). reference, when supplied, is finite everywhere; reference_weight
    is a finite nonnegative scalar or a ZYX array of nodal weights (zero disables
    a node's penalty). Positive absolute constraint rows can also fix the constant
    mode. Without effective anchors, node zero is pinned to zero.
    No recentering is applied. Inputs are not mutated; tensors need no gradients.
    Array inputs accept NumPy arrays, nested sequences or PyTorch tensors;
    shapes, real values and finite ranges are validated at runtime.

    PCG uses exact fixed-node elimination and, by default, a cached Jacobi diagonal. Residuals
    are measured on free equations against the reduced RHS (absolute residual
    if that RHS is zero), and recomputed before reporting convergence. Numerical
    breakdown or exhaustion returns converged=False with a reason; callers MUST
    gate publication on converged. Invalid inputs/overflow during assembly raise
    ValueError. An unrepresentable residual is reported as None, never JSON NaN.
    field_atol optionally requires a bound on maximum algebraic error in field units,
    using the final free residual and grid path resistance (see docs/METHOD.md).
    Its independent CPU check uses the caller's original operands before iteration
    dtype conversion. Exact hard-anchor agreement is separately required.
    elapsed_s includes transfers and setup; no files are written.

    Explicit dtype='float64' preserves float64 inputs/output and fixed values.
    return_tensor=True avoids the final device-to-host copy. A PreparedField
    reuses one block's static gradient and continuous-row operators; discrete
    pairs and reference penalties are unsupported in that optional path. Current
    fixed values and constraint targets are assembled anew on every call.

    preconditioner='spectral' explicitly selects a CPU float64 constant-weight
    index-space Laplacian inverse: DCT-II for one effective fixed node (including
    the automatic zero gauge), DST-I for exactly the six full boundary faces,
    or a zero correction for all-fixed grids. Other masks are rejected. Its
    weight is the float64 nodal mean; it changes neither the system nor spacing.
    Prepared reuse requires the same policy and full effective spectral mask.

    kernel='fused' runs the PCG iterations with the Triton kernels of field_kernels
    (CUDA; Jacobi or AMG; no discrete pairs) and records kernel='fused-v1' in the receipt.
    It solves the same system with the same stopping rules; iterates differ from eager at
    round-off level. Unsupported solves fall back to eager and record kernel='eager' with
    kernel_fallback. The final residual is always measured with the eager operator.
    """
    start = time.perf_counter()
    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")
    if preconditioner not in ("jacobi", "spectral", "amg"):
        raise ValueError("preconditioner must be jacobi, spectral or amg")
    if preconditioner == "spectral" and (dtype != "float64" or torch.device(device).type != "cpu"):
        raise ValueError("spectral preconditioning requires CPU float64")
    if type(return_tensor) is not bool:
        raise ValueError("return_tensor must be boolean")
    if kernel not in field_kernels.KERNELS:
        raise ValueError("kernel must be eager or fused")
    scalar = torch.float64 if dtype == "float64" else torch.float32
    array = partial(_array, dtype=scalar)
    original_lam = lam
    if field_atol is not None:
        # Preserve the caller's operands before choosing the iteration dtype.
        target_xyz = declared_float64(target_xyz, "target_xyz")
        weights = declared_float64(weights, "weights")
        spacing_xyz = declared_float64(spacing_xyz, "spacing_xyz")
        reference_weight = declared_float64(reference_weight, "reference_weight")
        if reference is not None:
            reference = declared_float64(reference, "reference")
        if fixed is not None:
            fixed = declared_float64(fixed, "fixed")
        original_lam = _scalar(declared_float64(lam, "lam"), "lam")
        field_atol = _scalar(declared_float64(field_atol, "field_atol"), "field_atol", positive=True)
    lam = _scalar(original_lam, "lam")
    rtol = _scalar(rtol, "rtol", positive=True)
    if field_atol is not None:
        field_atol = _scalar(field_atol, "field_atol", positive=True)
    if isinstance(maxiter, (bool, np.bool_)) or not isinstance(maxiter, (int, np.integer)) or maxiter < 0:
        raise ValueError("maxiter must be a nonnegative integer")
    target = array(target_xyz, "target_xyz", device)
    if target.ndim != 4 or target.shape[-1] != 3 or min(target.shape[:3]) < 1:
        raise ValueError("target_xyz must have nonempty shape (Z, Y, X, 3)")
    shape = tuple(target.shape[:3])
    nodal = (reference_weight.ndim if isinstance(reference_weight, torch.Tensor) else np.ndim(reference_weight)) != 0
    rw = (
        array(reference_weight, "reference_weight", device, shape)
        if nodal
        else _representable_scalar(_scalar(reference_weight, "reference_weight"), "reference_weight", scalar)
    )
    if nodal:
        _check_reference_cast(reference_weight, rw)
    if nodal and (rw < 0).any():
        raise ValueError("reference_weight must be nonnegative")
    has_reference = bool((rw > 0).any()) if nodal else rw > 0
    weight = array(weights, "weights", device, shape)
    if (weight <= 0).any():
        raise ValueError("weights must be strictly positive")
    spacing = array(spacing_xyz, "spacing_xyz", "cpu", (3,))
    if (spacing <= 0).any():
        raise ValueError("spacing_xyz must be strictly positive")
    pairs_t: torch.Tensor | None = None
    if pairs is not None:
        try:
            pairs_t = torch.as_tensor(pairs, device=device)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("pairs must be an integer (M, 2) array") from exc
        if pairs_t.numel() == 0 and pairs_t.ndim == 1:
            pairs_t = pairs_t.reshape(0, 2).long()
        elif pairs_t.shape == (0, 2):
            pairs_t = pairs_t.long()
        if (
            pairs_t.ndim != 2
            or pairs_t.shape[1] != 2
            or pairs_t.is_floating_point()
            or pairs_t.is_complex()
            or pairs_t.dtype == torch.bool
        ):
            raise ValueError("pairs must be an integer (M, 2) array")
        pairs_t = pairs_t.long()
        if pairs_t.numel():
            lam = _representable_scalar(lam, "lam", scalar)
        if ((pairs_t < 0) | (pairs_t >= weight.numel())).any():
            raise ValueError("pair indices are outside the flat ZYX field")
    if has_reference and reference is None:
        raise ValueError("positive reference_weight requires reference")
    ref = None if reference is None else array(reference, "reference", device, shape)
    fixed_values = torch.zeros_like(weight)
    mask = torch.zeros(shape, dtype=torch.bool, device=device)
    if fixed is not None:
        f = array(fixed, "fixed", device, shape, allow_nan=True)
        mask = torch.isfinite(f)
        fixed_values[mask] = f[mask]
    if prepared is None:
        operator = _FieldOperator(weight, pairs_t, lam)
        extra = _constraint_operator(constraints, device, scalar)
        b = operator.rhs(target, spacing.tolist())
    else:
        if not isinstance(prepared, PreparedField) or pairs is not None or has_reference:
            raise ValueError("prepared blocks require continuous rows and no reference penalty")
        operator, extra, b = prepared.bind(target, weight, spacing.tolist(), constraints)
    if extra is not None and len(extra.diagonal) != weight.numel():
        raise ValueError("continuous constraints do not match grid")
    if mask.any():
        gauge = dict(kind="fixed", count=int(mask.sum()))
    elif has_reference:
        gauge = (
            dict(kind="reference", weighting="nodal", count=int((rw > 0).sum()))
            if nodal
            else dict(kind="reference", weight=rw)
        )
    elif extra is not None and _anchors_constant(constraints, extra, weight):
        gauge = dict(kind="constraints")
    else:
        mask.view(-1)[0] = True
        gauge = dict(kind="zero", flat_index=0, value=0.0)
    x = torch.zeros_like(weight) if initial is None else array(initial, "initial", device, shape).clone()
    x[mask] = 0
    if extra is not None:
        b += extra.rhs().reshape(shape)
    if has_reference:
        if nodal:
            b.addcmul_(ref, rw)
        else:
            b.add_(ref, alpha=rw)
    # Eliminate fixed columns; fixed rows are omitted, not softly penalized.
    b -= operator.matvec(fixed_values)
    if extra is not None:
        b -= extra.matvec(fixed_values)
    b[mask] = 0
    diagonal = operator.diagonal + rw
    if extra is not None:
        diagonal += extra.diagonal.reshape(shape)
    diagonal[mask] = 1
    if not torch.isfinite(b).all() or not torch.isfinite(diagonal).all() or (diagonal <= 0).any():
        raise ValueError("assembled system is not finite with a positive free diagonal")
    inverse = diagonal.reciprocal()
    if preconditioner == "jacobi" and not torch.isfinite(inverse).all():
        raise ValueError("Jacobi inverse diagonal is not representable; rescale the objective or use higher precision")
    field_factor = None
    if field_atol is not None:
        # Take actual edge minima, including rounding in the arithmetic average.
        min_edge = min((float(w.min()) for _, _, w in operator.edges if w.numel()), default=1.0)
        if min_edge <= 0:
            raise ValueError("field_atol requires positive representable grid edge weights")
        # The exact arithmetic mean of the represented nodal weights is at
        # least their minimum, including on grids whose stored edges rounded up.
        min_edge = min(min_edge, float(np.min(np.asarray(weights))))
        free_count = weight.numel() - int(mask.sum())
        if gauge["kind"] == "constraints":
            resistance = sum(n - 1 for n in shape) / min_edge
            witness = getattr(constraints, "constant_anchor_resistance", None)
            if witness is None:
                raise ValueError("field_atol with a constraint-only gauge needs a constant_anchor_resistance witness")
            field_factor = witness(resistance) * math.sqrt(free_count)
        else:
            field_factor = _field_error_factor(
                shape,
                free_count,
                min_edge,
                has_fixed=gauge["kind"] != "reference",
                max_reference=float(np.max(np.asarray(reference_weight))),
                min_reference=float(np.min(np.asarray(reference_weight))),
            )
        field_factor = outward_field_factor(field_factor)
        if not math.isfinite(field_factor):
            raise ValueError("field_atol path bound exceeds the floating-point range; rescale the objective")
    spectral = None
    if prepared is not None:
        spectral = prepared.bind_preconditioner(preconditioner, weight, mask, constraints)
    elif preconditioner == "amg":
        spectral = _amg_preconditioner(weight, mask, pairs_t, lam, constraints, rw)
    elif preconditioner == "spectral":
        spectral = _SpectralPreconditioner(weight, mask)
    fused_fallback = None
    if kernel == "fused":
        fused_fallback = field_kernels.unavailable_reason(
            torch.device(device), preconditioner, operator.pairs is not None
        )
    fused = kernel == "fused" and fused_fallback is None
    # K1 reads nodal weights; reuse the prepared snapshot instead of keeping another copy.
    fused_weight = (weight if prepared is None else prepared.weights) if fused else None
    del target, weight, ref, diagonal

    if prepared is not None:
        ap, scratch, r, z, p = prepared.work
    elif fused:
        # The fused loop needs no flux scratch; the eager residuals allocate theirs transiently.
        ap, r, z, p = tuple(torch.empty_like(x) for _ in range(4))
        scratch = None
    else:
        ap, scratch, r, z, p = tuple(torch.empty_like(x) for _ in range(5))

    def matvec(value):
        out = operator.matvec(value, out=ap, scratch=scratch)
        if extra is not None:
            out += extra.matvec(value)
        if has_reference:
            if nodal:
                out.addcmul_(value, rw)
            else:
                out.add_(value, alpha=rw)
        out[mask] = 0
        return out

    scale = _norm(b)
    if not math.isfinite(scale):
        raise ValueError("assembled RHS norm is not finite")
    scale = scale or 1.0
    tolerance = rtol * scale
    if field_factor and field_atol is not None:
        tolerance = min(tolerance, field_atol / field_factor)
    torch.sub(b, matvec(x), out=r)
    if spectral is None:
        torch.mul(r, inverse, out=z)
    else:
        z.copy_(spectral.apply(r))
    p.copy_(z)
    rz, rz_exp = _pcg_dot(r, z)
    if fused and rz_exp:
        fused_fallback = "FP64 scalar products require exponent scaling"
        fused = False
    if fused:
        assert fused_weight is not None
        iterations, reason = field_kernels.pcg(
            x=x,
            b=b,
            r=r,
            z=z,
            p=p,
            ap=ap,
            rz=rz,
            inverse=inverse,
            weights=fused_weight,
            mask=mask,
            rw=rw if has_reference else 0.0,
            extra=None if extra is None else extra.matvec,
            preconditioner=spectral,
            eager_matvec=matvec,
            norm=_norm,
            scale=1.0,
            rtol=tolerance,
            maxiter=int(maxiter),
        )
    else:
        iterations = 0
        reason = "maxiter"
        norm = None
        for _ in range(maxiter):
            if norm is None:
                norm = _norm(r)
            if not math.isfinite(norm):
                reason = "nonfinite_residual"
                break
            if norm <= tolerance:
                break
            matvec(p)
            curvature, curvature_exp = _pcg_dot(p, ap)
            if not math.isfinite(curvature) or not math.isfinite(rz):
                reason = "nonfinite_curvature"
                break
            if curvature <= 0 or rz <= 0:
                reason = "nonpositive_curvature"
                break
            alpha = _pcg_ratio(rz, rz_exp, curvature, curvature_exp)
            if not math.isfinite(alpha):
                reason = "nonfinite_curvature"
                break
            x.add_(p, alpha=alpha)
            r.add_(ap, alpha=-alpha)
            iterations += 1
            # Recurrence residuals drift in float32: verify, and restart if needed.
            norm = _norm(r)
            restart = norm <= tolerance
            if restart:
                torch.sub(b, matvec(x), out=r)
                norm = None
            if spectral is None:
                torch.mul(r, inverse, out=z)
            else:
                z.copy_(spectral.apply(r))
            next_rz, next_exp = _pcg_dot(r, z)
            if restart:
                p.copy_(z)
            else:
                beta = _pcg_ratio(next_rz, next_exp, rz, rz_exp)
                if not math.isfinite(beta):
                    reason = "nonfinite_curvature"
                    break
                p.mul_(beta).add_(z)
            rz, rz_exp = next_rz, next_exp
    torch.sub(b, matvec(x), out=r)
    residual_norm = _norm(r)
    residual = residual_norm / scale
    converged = math.isfinite(residual) and residual_norm <= tolerance
    if not math.isfinite(residual):
        residual, reason = None, "nonfinite_residual"
    x[mask] = fixed_values[mask]
    field = x if return_tensor else x.cpu().numpy()
    info = dict(
        converged=converged,
        convergence_criterion="residual" if field_atol is None else "residual_and_field_error_bound",
        iterations=iterations,
        relative_residual=residual,
        residual_norm=residual_norm if math.isfinite(residual_norm) else None,
        residual_scale=scale,
        gauge=gauge,
        reason="converged" if converged else reason,
        dtype=dtype,
        preconditioner=preconditioner,
        preconditioner_metadata=(
            dict(kind="jacobi")
            if spectral is None
            else spectral.metadata()
            if preconditioner == "amg"
            else dict(kind=spectral.kind, alpha=spectral.alpha)
        ),
    )
    if field_atol is not None and field_factor is not None:
        delivered = x.detach().to(device="cpu", dtype=torch.float64)
        exact_mask = mask.cpu()
        max_anchor_error = 0.0
        if fixed is not None and gauge["kind"] == "fixed":
            anchors = torch.as_tensor(np.asarray(fixed))[exact_mask]
            max_anchor_error = float((delivered[exact_mask] - anchors).abs().max())
        exact_weights = torch.as_tensor(np.asarray(weights))
        if scalar == torch.float64 and x.device.type == "cpu":
            exact_operator = operator
        else:
            exact_operator = _FieldOperator(exact_weights, None if pairs_t is None else pairs_t.cpu(), original_lam)
        flux_norm, upper = _flux_residual_norm(
            exact_operator,
            torch.as_tensor(np.asarray(target_xyz)),
            np.asarray(spacing_xyz).tolist(),
            delivered,
            exact_mask,
            reference=torch.as_tensor(np.asarray(reference)) if has_reference else None,
            reference_weight=torch.as_tensor(np.asarray(reference_weight)),
            constraints=constraints,
            extra=extra,
            nodal_weights=exact_weights,
            roundoff=True,
        )
        bound = field_error_upper(field_factor, upper)
        info["field_atol"] = field_atol
        info["max_anchor_error"] = max_anchor_error
        # The homogeneous error estimate assumes the exact Dirichlet values.
        # A mismatched anchor can also change free-node errors.
        info["field_error_bound"] = bound if max_anchor_error == 0 and math.isfinite(bound) else None
        info["field_residual_upper"] = upper if math.isfinite(upper) else None
        info["field_residual_norm"] = flux_norm if math.isfinite(flux_norm) else None
        if max_anchor_error != 0:
            info.update(converged=False, reason="anchor_precision")
        elif converged and (not math.isfinite(bound) or bound > field_atol):
            info.update(converged=False, reason="field_accuracy")
    if kernel != "eager":
        info["kernel"] = field_kernels.KERNEL_VERSION if fused else "eager"
        if fused_fallback is not None:
            info["kernel_fallback"] = fused_fallback
    info["elapsed_s"] = time.perf_counter() - start
    return field, info
