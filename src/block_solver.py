"""Opt-in, single-writer block solves with durable progress and immutable prefetch."""

import contextlib
import hashlib
import itertools
import json
import math
import os
import re
import threading
import time
import uuid
import warnings
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import torch
from numpy.typing import ArrayLike

from constraint_templates import StencilConstraints
from field_accuracy import declared_float64, decoded_energy_change_upper, flux_norm_bounds
from field_block_coarse import (
    CoarseSpace,
    _current_residual,
    _exact_residual_squared,
    _interval_box,
    _sqrt_fraction,
    _stencil_flux_intervals,
    local_stencil_energy_rows,
)
from field_block_coarse import block_residual as block_residual
from field_constraints import QuadraticConstraints
from field_prefetch import ObservationPrefetch
from field_runtime import ResourceUnavailable, check_resources
from field_solver import PreparedField, _FieldOperator, solve_field
from field_store import BlockStore, _sync_directory, atomic_json

_EXACT_VERIFY_NODES = 4096
_EXACT_VERIFY_SLOTS = 8192


class AdvisoryIntegrityError(RuntimeError):
    """An observer's verified scientific reader found real corruption."""


def _new_advice(sweep, block, scientific_sha):
    return dict(
        schema="field-observer-v1",
        scientific_sha256=scientific_sha,
        measurement_scope="pre_encoding_owned_observed",
        sweep=sweep,
        next_block=block,
        observed_max_update=None,
        observed_sum_sq=0.0,
        observed_count=0,
        complete=block == 0,
        candidates=[],
        work_s=0.0,
        control_s=0.0,
        timing_complete=block == 0,
    )


def _restore_advice(saved, sweep, block, scientific_sha):
    if saved is None:
        return _new_advice(sweep, block, scientific_sha)
    saved = deepcopy(saved)
    if (
        saved.get("schema") != "field-observer-v1"
        or saved.get("scientific_sha256") != scientific_sha
        or saved.get("sweep") != sweep
        or saved.get("next_block") != block
        or type(saved.get("observed_count")) is not int
        or saved["observed_count"] < 0
        or type(saved.get("complete")) is not bool
        or not isinstance(saved.get("candidates"), list)
        or len(saved["candidates"]) > 32
    ):
        raise ValueError("incompatible advisory accumulator")
    for key in ("observed_sum_sq", "work_s", "control_s"):
        if type(saved.get(key)) not in (int, float) or not math.isfinite(saved[key]) or saved[key] < 0:
            raise ValueError("invalid advisory accumulator")
    maximum = saved.get("observed_max_update")
    if maximum is not None and (type(maximum) not in (int, float) or not math.isfinite(maximum) or maximum < 0):
        raise ValueError("invalid advisory maximum")
    saved["timing_complete"] = False  # The unrecorded last-commit tail cannot be invented after a restart.
    return saved


def default_coarse_workers() -> int:
    """Threads for the coarse residual pass: three quarters of the CPUs, at most 8.

    A worker holds one block's crop arrays; past a few the calling thread's in-order reads
    and constraint rows set the pace.
    """
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, min(8, math.ceil(count * 0.75)))


def _integer(value, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError("integer run setting outside bounds")
    return int(value)


def _vector(value, name, positive=False):
    if np.iscomplexobj(value):
        raise ValueError(name + " must be real XYZ")
    result = declared_float64(value, name)
    if result.shape != (3,) or not np.isfinite(result).all() or (positive and (result <= 0).any()):
        raise ValueError("invalid " + name)
    return result


def _numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def _file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save_coarse_generation(root, correction):
    """Publish a complete, durable NPY before any checkpoint can reference it."""
    temporary = root / f".coarse-correction.{uuid.uuid4().hex}.pending"
    try:
        with temporary.open("xb") as stream:
            np.save(stream, correction, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        digest = _file_sha(temporary)
        path = root / f"COARSE_CORRECTION.{digest}.npy"
        if path.exists():
            if path.is_symlink() or _file_sha(path) != digest:
                raise ValueError("coarse correction generation differs from its hash")
        else:
            os.link(temporary, path)
        _sync_directory(root)
        return path
    finally:
        temporary.unlink(missing_ok=True)


def _prune_coarse_generations(root, state):
    """Called with the writer lease, after all previous manifest flushes are durable."""
    retained = (state or {}).get("correction_file") if isinstance(state, dict) else None
    for path in root.glob("COARSE_CORRECTION.*.npy"):
        if path.name != retained and re.fullmatch(r"COARSE_CORRECTION\.[0-9a-f]{64}\.npy", path.name):
            path.unlink()
    for path in root.glob(".coarse-correction.*.pending"):
        if re.fullmatch(r"\.coarse-correction\.[0-9a-f]{32}\.pending", path.name):
            path.unlink()
    if retained:
        (root / "COARSE_CORRECTION.npy").unlink(missing_ok=True)


def _observations(value, shape):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("observation loader must return target, weights, observed, receipts")
    for array, expected, scalar in zip(value[:3], ((*shape, 3), shape, shape), ("float32", "float32", "bool")):
        if isinstance(array, torch.Tensor):
            valid = tuple(array.shape) == tuple(expected) and array.dtype == getattr(torch, scalar)
            finite = bool(torch.isfinite(array).all())
        elif isinstance(array, np.ndarray):
            valid = array.shape == tuple(expected) and array.dtype == np.dtype(scalar)
            finite = bool(np.isfinite(array).all())
        else:
            valid = finite = False
        if not valid or not finite:
            raise ValueError("observation shape/dtype/finite values differ")
    if not bool((value[1] > 0).all()):
        raise ValueError("observation weights must be strictly positive")
    receipts = value[3]
    if not isinstance(receipts, dict) or any(
        not isinstance(k, str) or not k or not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v)
        for k, v in receipts.items()
    ):
        raise ValueError("observation receipts must contain named SHA256 digests")
    return value


def _record_sources(seen, receipts):
    for name, digest in receipts.items():
        if name in seen and seen[name] != digest:
            raise ValueError("observation source changed: " + name)
        seen[name] = digest


def _block_order(order, shape, chunk, partial=False):
    raw = np.asarray(order, dtype=object)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError("order must be Nx3 integer chunk keys")
    try:
        ordered = np.array([_integer(n) for n in raw.flat], np.int64).reshape(raw.shape)
    except OverflowError as error:
        raise ValueError("order keys exceed integer indexing capacity") from error
    grid_shape = (np.asarray(shape) + chunk - 1) // chunk
    if (
        (len(ordered) != math.prod(map(int, grid_shape)) if not partial else not len(ordered))
        or (ordered >= grid_shape).any()
        or len(np.unique(ordered, axis=0)) != len(ordered)
    ):
        raise ValueError(
            "partial order must list distinct in-grid chunks"
            if partial
            else "order must contain each owned chunk exactly once"
        )
    return ordered


# Local solves stop at ``rtol``, so the relative residual of a sweep levels off a few times above
# it (6-9x on the test problems) and wobbles there by roundoff. Rises at or below this multiple
# of ``rtol`` are that floor, not divergence.
_DIVERGENCE_RTOL_FACTOR = 100.0


def solve_blocks(
    root: str | Path,
    shape: Sequence[int],
    chunk: int,
    identity: dict[str, Any],
    load_observations: Callable[..., Any],
    *,
    origin_xyz: ArrayLike,
    spacing_xyz: ArrayLike,
    order: Sequence[Sequence[int]],
    partial_order: bool = False,
    constraints: StencilConstraints | Callable[..., QuadraticConstraints | None] | None = None,
    fixed: Callable[..., ArrayLike] | None = None,
    halo: int = 1,
    sweeps: int = 1,
    rtol: float = 1e-5,
    maxiter: int = 4000,
    dtype: Literal["float32", "float64"] = "float64",
    preconditioner: Literal["jacobi", "amg"] = "jacobi",
    nonconvergence_policy: Literal["fail", "continue"] = "fail",
    device: str = "cpu",
    kernel: Literal["eager", "fused"] = "eager",
    cache_bytes: int = 0,
    prepared_cache_bytes: int = 0,
    status_policy: Literal["all", "checkpoints"] = "all",
    read_workers: int = 1,
    max_bytes: int | None = None,
    reserve_bytes: int = 0,
    resume: bool = False,
    stop: Callable[[], bool] | None = None,
    admit: Callable[[], Any] | None = None,
    prefetch: ObservationPrefetch | None = None,
    observer: Any = None,
    coarse_factor: int | None = None,
    coarse_direct_limit: int = 20_000,
    coarse_workers: int | None = None,
    coarse_floor: float = 1e-3,
    coarse_step: bool = True,
    coarse_divergence_sweeps: int = 2,
    local_step: bool | Literal["auto"] = "auto",
    checkpoint: Literal["block", "sweep"] = "block",
    memory_report: dict[str, Any] | None = None,
    colours: int = 0,
    local_workers: int = 1,
    local_devices: Sequence[str] | None = None,
    verify_final_residual: bool = False,
) -> dict[str, Any]:
    """Solve each explicit owned core, persisting its exact next-block cursor.

    The caller's nonempty JSON identity must pin source/provider/code identity,
    coordinate frame, calibration and boundary policy. Geometry, traversal,
    stencil digest and numerical settings are additionally bound automatically.
    Readers are immutable; constraint targets/fixed/exterior values are never prefetched.
    Only immutable gradient observations may be prepared on a secondary device.

    Internal solve faces read the current shared field; global faces are natural
    except caller-supplied exact fixed values. The first node is pinned to zero
    only when neither prescribed values nor the original weighted rows fix the
    offset. An all-NaN provider supplies no pins. A constraint callback can
    declare its boolean ``anchors_constant`` for the original problem. Without
    a declaration, or to check a positive declaration in float32, a whole-domain
    geometry query determines the gauge if there are no prescribed pins. ``order`` lists every chunk once;
    with ``partial_order`` it lists only the owned chunks, the others are never
    solved or stored, and the required ``fixed`` provider must supply the values
    their nodes take inside an owned block's halo (unset nodes there read as 0).
    Stop/admission are checked at block boundaries and immediately before solve
    and commit. A long solver call is not a hard real-time interruption point.

    Local convergence applies before core quantization, not to the decoded core
    or assembled field. Budget exhaustion is explicitly not global convergence.
    New chunks preserve prescribed binary64 anchor values exactly. When centered
    float32 deltas lose an anchor, the codec changes offset or stores unshifted float64.
    For arbitrary dense anchors, budget these chunks with ``plan_memory(wide_anchor_chunks=None)``.
    Set ``verify_final_residual=True`` for a separate read-only pass at budget
    exhaustion over a full domain with built-in constraints or no constraint rows. It reads the decoded field, including exterior
    pair endpoints, and measures the free-node residual and maximum anchor error.
    The full-domain relative tolerance is ``rtol``; for a zero reference norm the
    residual must be zero. Small problems use exact binary-input arithmetic. Larger
    runs enclose the rounding error for grid and original stencil rows, retaining
    O(original stencil slots) geometry and flux arrays in addition to one crop.
    A precision-limited result keeps global convergence unconfirmed. This numerical
    check does not establish physical accuracy.
    Cache/workers/storage budgets may change on resume; the numerical problem may
    not. The caller budgets observations, solver workspace and optional prefetch
    in ``admit``. This function closes a supplied prefetch client on exit.
    Large fibre archives can supply ``constraints(lo, hi, read_nodes)`` selecting
    complete groups per block. Pin that provider/geometry in ``identity``; it must
    return local QuadraticConstraints and read current exterior values each time.

    Optional prepared_cache_bytes bounds retained CPU/device workspaces, not peak
    memory or allocator reservation. Stable first-fit admission avoids thrashing.
    Callables opt in with prepared_key(lo, hi) returning an immutable string token
    for the static observations/row structure; return None to bypass. Change the
    token when those inputs change. A retained token still checks structural and
    observation equality; targets and fixed values are refreshed every visit.
    Cache state is released on exit, never checkpointed, and may change on resume.
    Nonadmission decisions cost 4096 bytes each from the same budget when room
    remains. Remembered keys solve cold without new snapshots; forgetting a
    decision affects performance only, since no numerical operator is retained.
    ``status_policy='checkpoints'`` publishes the first RUNNING, every committed
    checkpoint and every terminal status, suppressing later observation/solve
    notices. This advisory policy may change on resume. Jacobi (default) and the
    algebraic multigrid ``'amg'`` support the partial fixed-face
    masks used by block solves. Jacobi is an implicit invariant of the v1 run identity;
    ``'amg'`` is recorded in the identity, so a run cannot switch policy on resume.
    The AMG hierarchy is built per block and retained with the prepared workspace.
    Spectral preconditioning is rejected before opening the store.

    ``coarse_factor`` (an integer >= 2) turns the sweeps into two-level multiplicative Schwarz:
    each sweep starts with a pass that gathers the global residual, restricts it with the
    trilinear prolongation from every ``coarse_factor``-th node, solves the Galerkin coarse
    system in memory and adds the prolonged correction to every owned core (see
    :mod:`field_block_coarse`). The coarse operator is assembled once, during the first pass,
    and saved next to the checkpoint. The factor is part of the run identity; a stop inside the
    coarse phase resumes there. Not available with ``partial_order``. Up to
    ``coarse_direct_limit`` unknowns the coarse system is factorized (a sparse LU, paid by every
    process and growing steeply with the size); above it, it is solved by AMG-preconditioned CG
    to 1e-8, whose iterations and convergence each sweep records. The residual pass reads
    observations, fixed values and constraint rows in block order on the calling thread and
    computes each block's residual and restriction on ``coarse_workers`` threads (default
    three quarters of the CPUs, at most 8); parts are added in block order, so the coarse
    right-hand side has the same bytes for any worker count. An execution choice, not part of
    the identity. The relative residual uses the fine-grid residual norm at zero free values
    and exact prescribed values as its fixed denominator. The first residual pass computes
    this norm on owned nodes and saves it for later sweeps and resumes.

    Three safeguards keep the coarse correction from feeding a divergence (PHerc0175A, 34.56 um,
    November 2026: the relative residual fell to 6.8 by sweep 5, then rose 1.35x and 1.49x per
    sweep while the correction grew at unsupported nodes on the ROI edge). ``coarse_floor``
    leaves coarse nodes whose diagonal is below that fraction of the median out of the coarse
    system (see :meth:`field_block_coarse.CoarseSpace.solver`). ``coarse_step`` scales the
    correction by the energy-optimal step ``alpha = (P^T r)^T e / e^T M e`` clipped to [0, 1]
    with the assembled operator ``M``; with an exact Galerkin operator and solve it is 1, so it
    only acts when the coarse system is inconsistent with the block solves. Both are part of
    the identity. ``coarse_divergence_sweeps`` (an execution choice; 0 disables it) stops with an
    error when the relative residual has risen that many sweeps in a row to above 100 x ``rtol``;
    rises closer to ``rtol`` are the roundoff floor of the local solves. Exterior constraint
    terms of fixed nodes leave the coarse operator, so it is the Galerkin product of the free
    problem with a ``fixed`` provider too.

    For ``halo > 1``, ``local_step`` scales each proposed core
    update that would raise the energy by its energy-optimal length (updates that lower it are
    committed whole). A crop is solved with its halo free but
    only its core is committed, and that truncated update is not an energy step: with stiff pairs
    across the core face it can raise the energy, which near-free unsupported regions amplify
    sweep after sweep. Two crop residuals per block give the length; a halo of 1 skips it. The
    shortening also slows sweeps that converge without it, so the
    default ``"auto"`` (two-level runs only; off without ``coarse_factor``) turns it on from the
    first sweep whose coarse relative residual exceeds the previous sweep's and keeps it on;
    ``True`` checks storage rounding from the first sweep at every halo width. At halo 0
    or 1 it skips the preliminary line search. Each guarded sweep records ``local_step_active``,
    ``min_local_step`` and ``damped_local_steps``.

    ``nonconvergence_policy='fail'`` (default) stops at the first local solve that
    does not reach ``rtol``. ``'continue'`` commits a local solve that only exhausted
    ``maxiter`` and keeps the sweep budget; numerical breakdowns always fail. The
    cumulative ``nonconverged_solves`` count is checkpointed with progress and every
    status reports it with ``local_solves_converged``. The policy is an execution
    choice, not part of the checkpoint identity, and may change on resume.

    ``checkpoint='sweep'`` keeps committed cores in memory and publishes them once per
    sweep, in the background while the next sweep runs, and before every
    ``CHECKPOINTED_STOP`` or ``SWEEP_BUDGET_REACHED`` status. A crash then resumes from the
    last published sweep instead of the last block. Memory must hold the whole field
    (see :mod:`field_memory`); ``cache_bytes`` should cover it too, or published chunks
    are read back from disk. Not available with an observer. ``memory_report`` is shown
    verbatim as ``STATUS.json["memory"]``. Neither is part of the run identity.

    ``colours=8`` (opt-in; 0 keeps the caller's sequential order) solves the blocks in eight
    colour batches by the parity of their chunk key along each axis (2 x 2 x 2), keeping the
    caller's order inside a batch. Blocks of one colour never read each other's cores through a
    crop (``halo`` must not exceed ``chunk``), so every block of a batch reads the field as it
    was before the batch, pairs and coarse correction included, and the batch commits in block
    order afterwards. When the committed-core energy guard is active, a colour whose
    cores share a fibre row or consensus group instead solves sequentially against each
    committed core. An opaque constraint provider is conservatively treated as coupled.
    The active local guard previews the saved core including storage quantization. A
    binary64 outward-rounded bound on the change in the unhalved quadratic must
    be nonpositive. If necessary it tries the lossless proposal, then retains the
    feasible starting values exactly. Each local commit records the decision and
    its bound. Original stencil slots and complete groups are checked for built-in
    stencils. A callback supplies the conditional rows checked on its crop. The
    baseline enforces prescribed anchors and includes the pending coarse correction:
    acceptance of the global coarse step is separate, and its partial on-disk
    materialization need not be monotone between checkpoints.
    Between colours the sweep stays multiplicative. The colouring changes the
    iteration and is part of the run identity; it may need more sweeps than the sequential
    order. It requires ``checkpoint='sweep'`` (a crash resumes from the last published sweep,
    a stop takes effect between batches) and holds one owned core per block of the open batch.
    ``local_workers`` runs that many local solves of a batch at once on threads, each with its
    own CUDA stream, while the main thread prepares the next blocks; ``local_devices`` (for
    example ``["cuda:0", "cuda:1"]``) assigns workers to devices round robin. Neither is part
    of the run identity: the field does not depend on them beyond the device's own rounding.
    Under the energy guard a colour whose cores can share a constraint row is solved in block
    order, every block reading the commits of the ones before it. Blocks that read nothing
    from the cores still being solved run on the workers at once; the field is unchanged.
    """
    if observer is not None and not all(
        callable(getattr(observer, name, None)) for name in ("restore", "prepare", "complete")
    ):
        raise ValueError("observer requires restore/prepare/complete")
    observer_requested = observer is not None
    observer_errors: list[str] = []
    advice_state = None
    prepared_cache: dict[tuple, PreparedField] = {}
    denied_keys: set[tuple] = set()
    prepared = None
    kernel_counts: dict[str, int] = {}  # Solves per kernel actually used (counted this process).
    prepared_stats = dict(
        budget=0,
        retained_bytes=0,
        entries=0,
        peak_bytes=0,
        peak_entries=0,
        hits=0,
        builds=0,
        skipped_snapshots=0,
        denied_entries=0,
        denied_bytes=0,
        peak_denied_entries=0,
        peak_denied_bytes=0,
    )

    def release_prepared():
        nonlocal prepared
        prepared_cache.clear()
        denied_keys.clear()
        prepared = None
        prepared_stats.update(retained_bytes=0, entries=0, denied_entries=0, denied_bytes=0)

    try:
        if preconditioner not in ("jacobi", "amg"):
            raise ValueError(
                "block solves require preconditioner='jacobi' or 'amg'; spectral partial block masks are unsupported"
            )
        if nonconvergence_policy not in ("fail", "continue"):
            raise ValueError("nonconvergence_policy must be fail or continue")
        if kernel not in ("eager", "fused"):
            raise ValueError("kernel must be eager or fused")
        if status_policy not in ("all", "checkpoints"):
            raise ValueError("status_policy must be all or checkpoints")
        prepared_cache_bytes = _integer(prepared_cache_bytes)
        prepared_stats["budget"] = prepared_cache_bytes
        shape = tuple(_integer(n, 1) for n in shape)
        if len(shape) != 3 or math.prod(shape) > np.iinfo(np.intp).max:
            raise ValueError("invalid ZYX run shape")
        chunk, halo, sweeps, maxiter = _integer(chunk, 1), _integer(halo), _integer(sweeps, 1), _integer(maxiter)
        origin, spacing = _vector(origin_xyz, "origin"), _vector(spacing_xyz, "spacing", True)
        if (
            dtype not in ("float32", "float64")
            or not isinstance(rtol, (int, float))
            or not math.isfinite(rtol)
            or rtol <= 0
        ):
            raise ValueError("invalid dtype or positive solver tolerance")
        if not isinstance(identity, dict) or not identity or not callable(load_observations):
            raise ValueError("nonempty source identity and observation loader required")
        if type(verify_final_residual) is not bool:
            raise ValueError("verify_final_residual must be boolean")
        if fixed is not None and not callable(fixed):
            raise ValueError("fixed must be a bounds callable")
        for callback in (stop, admit):
            if callback is not None and not callable(callback):
                raise ValueError("stop/admit must be callable")
        ordered = _block_order(order, shape, chunk, partial_order)
        if coarse_factor is not None:
            coarse_factor = _integer(coarse_factor, 2)
            coarse_direct_limit = _integer(coarse_direct_limit)
            if coarse_workers is None:
                coarse_workers = default_coarse_workers()
            coarse_workers = _integer(coarse_workers, 1)
            coarse_divergence_sweeps = _integer(coarse_divergence_sweeps)
            if type(coarse_floor) not in (int, float) or not 0 <= coarse_floor < 1:
                raise ValueError("coarse_floor must be a number in [0, 1)")
            coarse_floor = float(coarse_floor)
            if type(coarse_step) is not bool:
                raise ValueError("coarse_step must be a bool")
            if partial_order:
                raise ValueError("coarse correction needs the full block order")
        if type(local_step) is not bool and local_step != "auto":
            raise ValueError("local_step must be a bool or 'auto'")
        if local_step == "auto" and coarse_factor is None:
            local_step = False  # "auto" watches the coarse residual, which needs a coarse level.
        guard_requested = local_step is True or bool(local_step and halo > 1)
        if checkpoint not in ("block", "sweep"):
            raise ValueError("checkpoint must be block or sweep")
        if type(colours) is not int or colours not in (0, 8):
            raise ValueError("colours must be 0 (sequential order) or 8")
        local_workers = _integer(local_workers, 1)
        if local_devices is not None:
            local_devices = [str(torch.device(d)) for d in local_devices]
            if not local_devices:
                raise ValueError("local_devices must name at least one device")
        if colours and checkpoint != "sweep":
            raise ValueError("colour batches require checkpoint='sweep'")
        if colours and halo > chunk:
            raise ValueError("colour batches require halo <= chunk")
        if not colours and (local_workers > 1 or local_devices):
            raise ValueError("parallel local solves require colour batches (colours=8)")
        if checkpoint == "sweep" and observer_requested:
            raise ValueError("sweep checkpoints do not support a field observer")
        if memory_report is not None:
            memory_report = json.loads(json.dumps(memory_report, allow_nan=False))
        if partial_order and fixed is None:
            raise ValueError("partial_order requires a fixed provider for unowned halo nodes")
        if halo == 0 and len(ordered) > 1:
            raise ValueError("a positive halo is required between multiple owned cores")
        constraint_identity = None
        if isinstance(constraints, StencilConstraints):
            if constraints.shape != shape:
                raise ValueError("constraint/grid identity differs")
            constraint_identity = constraints.digest
        elif constraints is not None:
            if not callable(constraints):
                raise ValueError("constraints must be static stencils or a block provider")
            constraint_identity = "caller-bound-provider"
        if prefetch is not None and tuple(prefetch.shape) != shape:
            raise ValueError("prefetch/grid identity differs")

        def bounds(key):
            low = key * chunk
            high = np.minimum(low + chunk, shape)
            return low, high, np.maximum(low - halo, 0), np.minimum(high + halo, shape)

        def read_fixed(lo, hi):
            declared = declared_float64(fixed(lo, hi), "fixed")
            if declared.shape != tuple(hi - lo) or declared.dtype.kind not in "iuf" or np.isinf(declared).any():
                raise ValueError("invalid fixed-value observation")
            return np.array(declared, dtype=np.float64, order="C", copy=True)

        # A proper subdomain has Dirichlet data in its unowned halo. For a
        # whole domain, the presence of any prescribed value fixes its offset.
        missing_cores = len(ordered) < math.prod((n + chunk - 1) // chunk for n in shape)
        anchor_sources = {}
        physical_pin = missing_cores
        if fixed is not None and not physical_pin:
            for key in ordered:
                low, high, lo, hi = bounds(key)
                declared = read_fixed(lo, hi)
                anchor_sources["fixed:" + ",".join(map(str, (*lo, *hi)))] = hashlib.sha256(declared).hexdigest()
                owned = tuple(slice(a - o, b - o) for a, b, o in zip(low, high, lo))
                if np.isfinite(declared[owned]).any():
                    physical_pin = True
                    break
        row_anchor = False
        if not physical_pin and constraints is not None:
            if isinstance(constraints, StencilConstraints):
                row_anchor = constraints.constant_gauge(np.dtype(dtype))
            else:
                declaration = getattr(constraints, "anchors_constant", None)
                if declaration is not None and not isinstance(declaration, (bool, np.bool_)):
                    raise ValueError("constraint provider anchors_constant must be boolean")
                if declaration is None or (declaration and dtype == "float32"):
                    # A positive declaration for the original problem cannot show
                    # that the offset survives narrowing into the local solve.
                    lo = np.zeros(3, np.int64)
                    rows = constraints(lo, np.asarray(shape), lambda nodes: np.zeros(np.shape(nodes), np.float64))
                    if rows is not None and (
                        not isinstance(rows, QuadraticConstraints) or rows.matrix.shape[1] != math.prod(shape)
                    ):
                        raise ValueError("constraint provider must return global QuadraticConstraints for full bounds")
                    row_anchor = rows is not None and rows.constant_gauge(np.dtype(dtype))
                    if declaration and not row_anchor:
                        raise ValueError(
                            "constraint provider declared an absolute gauge without a representable witness"
                        )
                else:
                    row_anchor = bool(declaration)
        zero_gauge = not (physical_pin or row_anchor)
        if fixed is None:
            boundary = "natural-zero-gauge" if zero_gauge else "natural-constraint-offset"
        else:
            boundary = "caller-fixed-auto-zero-gauge" if zero_gauge else "caller-fixed"
        problem = dict(
            schema="winding-block-solve-v1",
            source_identity=deepcopy(identity),
            shape=list(shape),
            chunk=chunk,
            origin_xyz=origin.tolist(),
            spacing_xyz=spacing.tolist(),
            order_sha256=hashlib.sha256(ordered.astype("<i8").tobytes()).hexdigest(),
            **({"order_scope": "partial"} if partial_order else {}),
            constraints=constraint_identity,
            boundary=boundary,
            halo=halo,
            sweeps=sweeps,
            rtol=float(rtol),
            maxiter=maxiter,
            dtype=dtype,
            device=str(device),
            # Jacobi stays implicit so v1 identities (and their checkpoints) are unchanged.
            **({} if preconditioner == "jacobi" else {"preconditioner": preconditioner}),
            # Fused kernels round differently, so a run never resumes across kernels.
            **({} if kernel == "eager" else {"kernel": kernel}),
            **(
                {}
                if coarse_factor is None
                else {
                    "coarse": dict(
                        kind="trilinear",
                        factor=coarse_factor,
                        # Revision 2: fixed exterior nodes leave the operator, support floor, step.
                        revision=2,
                        floor=coarse_floor,
                        step="energy" if coarse_step else "unit",
                    )
                }
            ),
            **({"colours": colours} if colours else {}),
            # A crop solved with a halo but committed on its core alone is not an energy step.
            **({"local_step": "energy" if local_step is True else "auto"} if guard_requested else {}),
        )
        if guard_requested:
            problem["decoded_local_energy_revision"] = 1
        # Revision 2: a chunk holding an exact anchor stores its float32 deltas about the anchor
        # moved toward the chunk mean, not about the anchor itself. Older checkpoints would mix
        # both encodings on resume, so they start over.
        problem["checkpoint_codec_revision"] = 2
        # Old checkpoints can contain local updates and coarse corrections made with
        # stored values at exterior anchors, or residual ratios with moving denominators.
        if constraints is not None and (
            np.any(ordered.max(axis=0) * chunk > halo) or np.any((ordered.min(axis=0) + 1) * chunk + halo < shape)
        ):
            problem["exterior_constraints_revision"] = 2
        json.dumps(problem, allow_nan=False)
        if colours:
            colour = (ordered[:, 0] % 2) * 4 + (ordered[:, 1] % 2) * 2 + ordered[:, 2] % 2
            ordered = ordered[np.argsort(colour, kind="stable")]
            batch = np.unique(np.sort(colour), return_inverse=True)[1].astype(np.int64)
            batch_starts = [*np.flatnonzero(np.diff(batch, prepend=-1)).tolist(), len(ordered)]
        else:
            batch = np.arange(len(ordered), dtype=np.int64)
            batch_starts = list(range(len(ordered) + 1))
        grid_shape = tuple(int(n) for n in (np.asarray(shape) + chunk - 1) // chunk)
        visit = np.full(grid_shape, -1, np.int64)
        visit[tuple(ordered.T)] = batch
        coupled_batches = set()
        if colours and guard_requested and constraints is not None:
            if type(constraints) is StencilConstraints:
                coupled_batches = constraints._coupled_batches(visit, chunk)
            else:
                coupled_batches = {i for i, (a, b) in enumerate(zip(batch_starts, batch_starts[1:])) if b - a > 1}
            if coupled_batches:
                problem["coupled_colour_guard_revision"] = 1
        # Each frozen batch shares its first block's coarse-correction timestamp.
        # Guarded serial batches below assign individual timestamps instead.
        frozen_stamps = np.asarray(batch_starts[:-1], dtype=np.int64)[batch]
        visit[tuple(ordered.T)] = frozen_stamps
        root, started = Path(root), time.perf_counter()
        prefetched, parity = 0, False
        with BlockStore(
            root,
            shape,
            chunk,
            problem,
            resume=resume,
            cache_bytes=cache_bytes,
            workers=read_workers,
            max_bytes=max_bytes,
            reserve_bytes=reserve_bytes,
            write_back=checkpoint == "sweep",
        ) as store:
            manifest = store.manifest
            progress = manifest["progress"]
            unavailable = None
            if partial_order:
                unavailable = "partial_domain"
            elif constraints is not None and type(constraints) is not StencilConstraints:
                unavailable = "custom_constraint_provider"
            residual_check = dict(
                requested=verify_final_residual,
                available=unavailable is None,
                status=unavailable or ("pending" if verify_final_residual else "not_requested"),
            )
            if not progress:
                progress = dict(sweep=1, next_block=0, sweep_max_update=0.0, completed_sweeps=[], source_receipts={})
                store.save_progress(progress)
            nonconverged = progress.get("nonconverged_solves", 0)
            if type(nonconverged) is not int or nonconverged < 0:
                raise ValueError("invalid persisted nonconverged solve count")
            first_sweep = _integer(progress.get("sweep"), 1)
            first_block = _integer(progress.get("next_block"))
            if first_sweep > sweeps or first_block > len(ordered):
                raise ValueError("checkpoint cursor exceeds run budget")
            if first_block not in batch_starts:
                raise ValueError("checkpoint cursor lies inside a colour batch")
            maximum = progress.get("sweep_max_update")
            completed, seen = progress.get("completed_sweeps"), progress.get("source_receipts")
            if (
                type(maximum) not in (int, float)
                or not math.isfinite(maximum)
                or maximum < 0
                or not isinstance(completed, list)
                or not isinstance(seen, dict)
                or len(completed) != first_sweep - int(first_block < len(ordered))
            ):
                raise ValueError("invalid persisted sweep statistics/source receipts")
            # Older checkpoints only measured their last chunk. A full rewrite or a
            # verification pass is required before claiming exactness for all stored chunks.
            anchors_checked = progress.get("exact_anchors_on_committed_chunks", not manifest["chunks"])
            first_exact_sweep = progress.get("first_exact_sweep", first_sweep + int(first_block > 0))
            for i, value in enumerate(completed, 1):
                if (
                    not isinstance(value, dict)
                    or value.get("sweep") != i
                    or value.get("cores") != len(ordered)
                    or type(value.get("max_core_update")) not in (int, float)
                    or not math.isfinite(value["max_core_update"])
                    or value["max_core_update"] < 0
                ):
                    raise ValueError("invalid completed sweep statistics")
            if any(
                not isinstance(k, str) or not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v)
                for k, v in seen.items()
            ):
                raise ValueError("invalid persisted source receipts")

            _record_sources(seen, anchor_sources)
            scientific_problem = {k: v for k, v in problem.items() if k != "sweeps"}
            scientific_sha = hashlib.sha256(
                json.dumps(scientific_problem, sort_keys=True, allow_nan=False).encode()
            ).hexdigest()

            def snapshot():
                path = root / "CHECKPOINT.json"
                try:
                    raw = path.read_bytes()
                except OSError as error:
                    raise AdvisoryIntegrityError("cannot read scientific checkpoint") from error
                return dict(
                    checkpoint_path=str(path.resolve()),
                    checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
                    scientific_sha256=scientific_sha,
                    manifest=store.manifest,
                )

            def observer_error(error):
                message = f"{type(error).__name__}: {error}"
                if len(observer_errors) < 16:
                    observer_errors.append(message)
                    warnings.warn("field advice unavailable: " + message, RuntimeWarning, stacklevel=2)

            running_published = False

            def emit(status, **extra):
                nonlocal running_published
                if (
                    status == "RUNNING"
                    and running_published
                    and status_policy == "checkpoints"
                    and extra.get("phase") in ("observations", "solving")
                ):
                    return None
                if status != "RUNNING":
                    release_prepared()
                    if checkpoint == "sweep" and status in ("CHECKPOINTED_STOP", "SWEEP_BUDGET_REACHED"):
                        store.flush(wait=True)  # The terminal status names a published checkpoint.
                report = dict(residual_check)
                if status != "RUNNING" and report["status"] == "pending":
                    report["status"] = "not_completed"
                result = dict(
                    status=status,
                    pid=os.getpid(),
                    updated_epoch=time.time(),
                    checkpoint=str(root / "CHECKPOINT.json"),
                    sweep=progress["sweep"],
                    next_block=progress["next_block"],
                    total_blocks=len(ordered),
                    completed_sweeps=completed,
                    global_converged=residual_check.get("converged", False),
                    physical_acceptance=False,
                    stored_local_residual=None,
                    final_residual=report,
                    decoded_fixed_value_error_max=residual_check.get(
                        "max_anchor_error", 0.0 if anchors_checked else None
                    ),
                    stored_bytes=store.stored_bytes,
                    cache_stats=dict(store.stats),
                    prepared_cache_stats=dict(prepared_stats),
                    **({} if kernel == "eager" else {"solver_kernels": dict(kernel_counts)}),
                    prefetched_blocks=prefetched,
                    prefetch_parity=parity,
                    nonconvergence_policy=nonconvergence_policy,
                    nonconverged_solves=nonconverged,
                    local_solves_converged=nonconverged == 0,
                    elapsed_s=time.perf_counter() - started,
                    **({"coarse": dict(coarse_status)} if coarse_factor is not None else {}),
                    checkpoint_policy=dict(policy=checkpoint, pending_chunks=store.pending_chunks, **store.flush_stats),
                    **({} if memory_report is None else {"memory": memory_report}),
                    **extra,
                )
                atomic_json(root / "STATUS.json", result)
                if observer_requested and status != "RUNNING":
                    result.update(advisory=advice_state, advisory_errors=observer_errors)
                if status == "RUNNING":
                    running_published = True
                return result

            boundary_s = 0.0

            def stopped():
                nonlocal boundary_s
                if not observer_requested:
                    return (root / "STOP").exists() or (stop is not None and bool(stop()))
                before_boundary = time.perf_counter()
                try:
                    return (root / "STOP").exists() or (stop is not None and bool(stop()))
                finally:
                    boundary_s += time.perf_counter() - before_boundary

            def admitted():
                check_resources(root, reserve_bytes=reserve_bytes)
                if admit is not None:
                    admit()

            def global_fixed(lo, hi, crop_shape):
                """Exact global fixed values of a crop (NaN where free), as the block solve uses them."""
                if fixed is None:
                    values = np.full(crop_shape, np.nan)
                    if zero_gauge and not lo.any():
                        values[0, 0, 0] = 0.0
                    return values
                declared = read_fixed(lo, hi)
                label = "fixed:" + ",".join(map(str, (*lo, *hi)))
                _record_sources(seen, {label: hashlib.sha256(declared).hexdigest()})
                if zero_gauge and not lo.any():
                    declared[0, 0, 0] = 0.0
                return declared

            if (
                resume
                and manifest["chunks"]
                and (first_block or completed)
                and "exact_anchors_on_committed_chunks" not in progress
            ):
                # A legacy quantized pin can already have affected a subsequent local
                # solve. Silently repairing it cannot reproduce the new trajectory.
                # Check durable chunks before publishing even a status or migrating coarse files.
                for label in manifest["chunks"]:
                    key = np.asarray(tuple(map(int, label.split("-"))))
                    if fixed is None and key.any():
                        continue
                    low, high, lo, hi = bounds(key)
                    owned = tuple(slice(int(a), int(b)) for a, b in zip(low - lo, high - lo))
                    prescribed = global_fixed(lo, hi, tuple(hi - lo))[owned]
                    anchor = np.isfinite(prescribed)
                    if anchor.any():
                        decoded = store.read(low, high)[anchor]
                        if not np.array_equal(decoded, prescribed[anchor]):
                            raise ValueError(
                                "legacy checkpoint contains rounded fixed values; finish with its original "
                                "version or start a new run to preserve exact anchors"
                            )

            if observer is not None:
                try:
                    initial_snapshot = snapshot()
                    advice_state = _restore_advice(
                        observer.restore(initial_snapshot), first_sweep, first_block, scientific_sha
                    )
                except AdvisoryIntegrityError:
                    raise
                except Exception as error:
                    observer_error(error)
                    observer = None

            def local_rows(lo, hi, reader=None):
                reader = physical_nodes if reader is None else reader
                if constraints is None:
                    rows = None
                elif isinstance(constraints, StencilConstraints):
                    rows = constraints.restrict(lo, hi, reader)
                else:
                    rows = constraints(lo, hi, reader)
                if rows is not None and not isinstance(rows, QuadraticConstraints):
                    raise ValueError("constraint provider must return local QuadraticConstraints")
                return rows

            def exterior_terms(lo, hi, rows):
                """Terms the constraint provider moved out of the crop, when it can name them."""
                if rows is None:
                    return None
                if isinstance(constraints, StencilConstraints):
                    template = constraints.prepare(lo, hi)
                    terms = None if template is None else template.exterior()
                elif callable(getattr(constraints, "exterior", None)):
                    terms = constraints.exterior(lo, hi)
                else:
                    return None
                if terms is None:
                    return None
                row, node, coeff = (np.asarray(a) for a in terms)
                return row, node, exterior_free(node), coeff

            fixed_chunks: dict[tuple[int, ...], tuple[np.ndarray | None, np.ndarray, int]] = {}
            fixed_chunk_bytes = 0
            fixed_chunk_budget = 64 << 20

            def fixed_chunk(key):
                """Retain immutable declarations only, densely or as sparse flat indices/values."""
                nonlocal fixed_chunk_bytes
                if key in fixed_chunks:
                    return fixed_chunks[key]
                lo = np.asarray(key) * chunk
                hi = np.minimum(lo + chunk, shape)
                declared = global_fixed(lo, hi, tuple(hi - lo)).ravel()
                finite = np.isfinite(declared)
                if 2 * np.count_nonzero(finite) < declared.size:
                    indices = np.flatnonzero(finite)
                    values = declared[indices]
                else:
                    indices, values = None, declared
                # Include container/array overhead, even for an all-free chunk.
                size = 512 + values.nbytes + (0 if indices is None else indices.nbytes)
                entry = indices, values, size
                if size <= fixed_chunk_budget:
                    while fixed_chunk_bytes + size > fixed_chunk_budget or len(fixed_chunks) >= 64:
                        fixed_chunk_bytes -= fixed_chunks.pop(next(iter(fixed_chunks)))[2]
                    fixed_chunks[key] = entry
                    fixed_chunk_bytes += size
                return entry

            def exterior_fixed(plan):
                """Gather prescribed values into request order, leaving NaNs for free nodes."""
                declared = np.full(plan.result_shape, np.nan)
                for key, a, b in zip(plan.keys, plan.starts[:-1], plan.starts[1:]):
                    indices, values, _ = fixed_chunk(key)
                    order, local = plan.order[a:b], plan.local[a:b]
                    if indices is None:
                        declared.flat[order] = values[local]
                    elif indices.size:
                        pos = np.minimum(np.searchsorted(indices, local), len(indices) - 1)
                        match = indices[pos] == local
                        declared.flat[order[match]] = values[pos[match]]
                return declared

            def exterior_free(node):
                if fixed is None:
                    return np.asarray(node) != 0 if zero_gauge else np.ones(np.shape(node), bool)
                return np.isnan(exterior_fixed(store.prepare_nodes(node)))

            def reference_nodes(flat, *, plan=None):
                """The reference field is prescribed at anchors and zero at free nodes."""
                if fixed is None:
                    if plan is None and type(constraints) is not StencilConstraints:
                        store.prepare_nodes(flat)  # Validate indices provided by an arbitrary callback.
                    return np.zeros(np.shape(flat), np.float64)
                if plan is None:
                    plan = store.prepare_nodes(flat)
                values = exterior_fixed(plan)
                values[np.isnan(values)] = 0.0
                return values

            if isinstance(constraints, StencilConstraints) and constraints.max_cache_bytes:
                setattr(reference_nodes, "_plan_store", store)

            space = None
            coarse_status: dict[str, Any] = {}
            operator_path = root / "COARSE_OPERATOR.npz"
            recover_coarse_files = resume

            correction = None

            def pending_correction(lo, hi, block, declared):
                """``P e`` on the crop nodes whose chunk this sweep has not committed yet (else 0).

                ``block`` is the visit index of the reading block: its position, or its colour batch.
                """
                out = np.zeros(tuple(map(int, hi - lo)))
                pending = False
                for key in itertools.product(*(range(a // chunk, (b - 1) // chunk + 1) for a, b in zip(lo, hi))):
                    if visit[key] < block:
                        continue
                    a = np.maximum(np.array(key) * chunk, lo)
                    b = np.minimum((np.array(key) + 1) * chunk, hi)
                    out[tuple(slice(int(x - o), int(y - o)) for x, y, o in zip(a, b, lo))] = 1.0
                    pending = True
                if pending:
                    if declared is not None:
                        out[np.isfinite(declared)] = 0.0
                    elif zero_gauge and not lo.any():
                        out[0, 0, 0] = 0.0
                    if local_steps["active"]:
                        # Use the exterior reader's very same sparse interpolation order.
                        # Dense tensor contractions can change a pending nodal value by an ulp.
                        slab = max(1, (1 << 16) // (out.shape[1] * out.shape[2]))
                        for z in range(0, out.shape[0], slab):
                            section = out[z : z + slab]
                            ids = np.nonzero(section)
                            if len(ids[0]):
                                zyx = np.column_stack(ids) + lo + [z, 0, 0]
                                section[ids] = space.rows(zyx) @ correction
                    else:
                        out *= space.prolong_box(lo, hi, correction)
                return out

            def exterior_reader(stamp=None, *, locked=False, reads=None):
                """Read the physical field, applying the pending correction only to free nodes.

                ``reads``, when given, collects the flat nodes of every call.
                """

                def read(flat, *, plan=None):
                    if reads is not None:
                        reads.append(np.asarray(flat, np.intp).ravel())
                    with store_lock if locked else contextlib.nullcontext():
                        if plan is None:
                            plan = store.prepare_nodes(flat)
                        values = store.read_nodes_plan(plan)
                    flat = np.asarray(flat, np.intp)
                    if fixed is None:
                        anchored = flat == 0 if zero_gauge else np.zeros(flat.shape, bool)
                        values[anchored] = 0.0
                    else:
                        declared = exterior_fixed(plan)
                        anchored = np.isfinite(declared)
                        np.copyto(values, declared, where=anchored)
                    if stamp is not None:
                        zyx = np.column_stack(np.unravel_index(flat.ravel(), shape))
                        late = (visit[tuple((zyx // chunk).T)] >= stamp) & ~anchored.ravel()
                        if late.any():
                            values.ravel()[late] += space.rows(zyx[late]) @ correction
                    return values

                read._plan_store = store
                return read

            physical_nodes = exterior_reader()

            def verify_checkpoint():
                """Measure the assembled free-node equation on the field actually persisted."""
                store.flush(wait=True)
                norm = reference_norm = anchor_error = 0.0
                anchors = 0
                exact = math.prod(shape) <= _EXACT_VERIFY_NODES and (
                    constraints is None or constraints._nodes.size <= _EXACT_VERIFY_SLOTS
                )
                if exact:
                    full_target, full_weights = np.empty((*shape, 3)), np.empty(shape)
                    full_values, full_fixed = np.empty(shape), np.empty(shape)
                norm_upper = ref_lower = 0.0
                ends = None
                if not exact and constraints is not None:
                    try:
                        ends = _stencil_flux_intervals(constraints, store.nodes, reference_nodes)
                    except ArithmeticError:
                        norm_upper = math.inf
                for block, key in enumerate(ordered):
                    if stopped():
                        residual_check.update(status="interrupted", checked_blocks=block)
                        return False
                    admitted()
                    emit("RUNNING", phase="verify-final-residual", active_block=block)
                    low, high, lo, hi = bounds(key)
                    crop_shape = tuple(hi - lo)
                    target, weights, _, receipts = _observations(load_observations(lo, hi), crop_shape)
                    _record_sources(seen, receipts)
                    declared = global_fixed(lo, hi, crop_shape)
                    mask = np.isfinite(declared)
                    owned = tuple(slice(int(a), int(b)) for a, b in zip(low - lo, high - lo))
                    values = store.read(lo, hi)
                    fixed_core = mask[owned]
                    if fixed_core.any():
                        anchors += int(fixed_core.sum())
                        anchor_error = max(
                            anchor_error, float(np.max(abs(values[owned][fixed_core] - declared[owned][fixed_core])))
                        )
                    # Raw exterior samples include any historical encoding loss. Reference
                    # samples instead use exact prescribed values and zero at every free node.
                    target, weights = _numpy(target), _numpy(weights)
                    if exact:
                        box = tuple(slice(a, b) for a, b in zip(low, high))
                        full_target[box], full_weights[box] = target[owned], weights[owned]
                        full_values[box], full_fixed[box] = values[owned], declared[owned]
                        continue
                    # Enclose errors before cancellation in the physical observations.
                    # A cutoff on a norm after the FP64 residual has rounded to zero is insufficient.
                    selected = np.ones(mask.shape, bool)
                    selected[owned] = mask[owned]
                    operator = _FieldOperator(torch.as_tensor(weights, dtype=torch.float64), None, 0.0)
                    current_rows = ref_rows = None
                    if ends is not None:
                        current_rows = _interval_box(ends[0], ends[1], lo, hi, shape)
                        ref_rows = _interval_box(ends[0], ends[2], lo, hi, shape)
                    _, upper = flux_norm_bounds(
                        operator, target, spacing, values, selected, nodal_weights=weights, added_interval=current_rows
                    )
                    lower, _ = flux_norm_bounds(
                        operator,
                        target,
                        spacing,
                        np.where(mask, declared, 0.0),
                        selected,
                        nodal_weights=weights,
                        added_interval=ref_rows,
                    )
                    if upper:
                        norm_upper = math.nextafter(math.hypot(norm_upper, upper), math.inf)
                    if lower:
                        ref_lower = max(0.0, math.nextafter(math.hypot(ref_lower, lower), -math.inf))
                    rows = local_rows(lo, hi, store.nodes)
                    r = _current_residual(target, weights, spacing, rows, values, mask, device)
                    norm = math.hypot(norm, la.norm(r[owned].ravel(), check_finite=False))
                    rows = local_rows(lo, hi, reference_nodes)
                    r0 = _current_residual(target, weights, spacing, rows, np.where(mask, declared, 0.0), mask, device)
                    reference_norm = math.hypot(reference_norm, la.norm(r0[owned].ravel(), check_finite=False))
                if exact:
                    squared = _exact_residual_squared(
                        full_target, full_weights, spacing, full_values, full_fixed, constraints
                    )
                    ref_squared = _exact_residual_squared(
                        full_target, full_weights, spacing, np.nan_to_num(full_fixed), full_fixed, constraints
                    )
                    norm, reference_norm = _sqrt_fraction(squared), _sqrt_fraction(ref_squared)
                    relative = _sqrt_fraction(squared / ref_squared) if ref_squared else None
                    converged = squared <= Fraction(float(rtol)) ** 2 * ref_squared
                    zero_reference = ref_squared == 0
                    status, arithmetic = "measured", "exact_binary_inputs"
                else:
                    relative = norm / reference_norm if reference_norm else None
                    # Round the gate downward, including at the subnormal boundary.
                    threshold = max(0.0, math.nextafter(rtol * ref_lower, -math.inf))
                    converged = math.isfinite(norm_upper) and norm_upper <= threshold
                    zero_reference = None
                    status = (
                        "precision_limited"
                        if not converged and (reference_norm == 0 or (relative is not None and relative <= rtol))
                        else "measured"
                    )
                    arithmetic = "outward_enclosure"
                    residual_check.update(
                        residual_norm_upper=norm_upper if math.isfinite(norm_upper) else None,
                        reference_norm_lower=ref_lower if math.isfinite(ref_lower) else None,
                    )
                residual_check.update(
                    status=status,
                    scope="saved_field_free_node_equations",
                    arithmetic=arithmetic,
                    residual_norm=norm if norm is not None and math.isfinite(norm) else None,
                    reference_norm=reference_norm
                    if reference_norm is not None and math.isfinite(reference_norm)
                    else None,
                    relative_residual=relative if relative is not None and math.isfinite(relative) else None,
                    zero_reference=zero_reference,
                    rtol=rtol,
                    checked_blocks=len(ordered),
                    anchors=anchors,
                    max_anchor_error=anchor_error if math.isfinite(anchor_error) else None,
                    converged=converged and anchor_error == 0.0,
                )
                return True

            def coarse_phase(sweep):
                """Prepare the coarse correction of ``sweep``; a returned status ends the run.

                The correction is not written in a separate pass: every block read of the sweep adds
                ``P e`` to the chunks the sweep has not committed yet, so the sweep's own commits
                apply it. A resume inside the sweep reloads the saved correction.
                """
                nonlocal space, progress, correction, recover_coarse_files
                state = progress.get("coarse")
                recorded = progress.get("coarse_operator")
                reference_norm = None
                if recorded is not None:
                    if not isinstance(recorded, dict):
                        raise ValueError("invalid persisted coarse operator")
                    if "reference_residual_norm" in recorded:
                        reference_norm = recorded["reference_residual_norm"]
                        if (
                            type(reference_norm) not in (int, float)
                            or not math.isfinite(reference_norm)
                            or reference_norm < 0
                        ):
                            raise ValueError("invalid persisted coarse reference residual norm")
                if space is None:
                    space = CoarseSpace(shape, coarse_factor)
                    if recorded is not None:
                        if not operator_path.is_file() or _file_sha(operator_path) != recorded.get("sha256"):
                            raise ValueError("coarse operator file differs from the checkpoint")
                        space.matrix = sp.load_npz(operator_path).tocsr()
                    space.assembled = recorded is not None
                if isinstance(state, dict) and state.get("sweep") == sweep:
                    digest = state.get("correction_sha256")
                    generation = state.get("correction_file")
                    if generation is not None and (
                        not isinstance(digest, str)
                        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                        or generation != f"COARSE_CORRECTION.{digest}.npy"
                    ):
                        raise ValueError("invalid coarse correction generation")
                    # A checkpoint from earlier releases names only the SHA of the fixed filename.
                    path = root / (generation or "COARSE_CORRECTION.npy")
                    if path.is_symlink() or not path.is_file() or _file_sha(path) != digest:
                        raise ValueError("coarse correction file differs from the checkpoint")
                    correction = np.load(path, allow_pickle=False)
                    if recover_coarse_files:
                        _prune_coarse_generations(root, state)
                        recover_coarse_files = False
                    coarse_status.update(state, factor=coarse_factor)
                    return None
                phase_started = time.perf_counter()
                assemble = not space.assembled
                need_reference = reference_norm is None
                # Before the first commit the free field is zero, so its residual already is the reference.
                cold_reference = need_reference and sweep == 1 and first_block == 0 and not manifest["chunks"]
                rhs = np.zeros(space.size)
                norm = norm0 = 0.0

                def coarse_rows(lo, hi, reader):
                    rows = local_rows(lo, hi, reader)
                    if rows is not None and type(constraints) is not StencilConstraints:
                        # A callable may reuse one target buffer on its next restriction or block.
                        rows = rows.with_targets(rows.targets)
                    return rows

                def residual_part(lo, hi, low, high, target, weights, declared, mask, rows, reference_rows):
                    """Owned-core residual norms and ``P^T r`` of one block; pure, thread-safe."""
                    values = np.where(mask, declared, 0.0 if cold_reference else store.read(lo, hi))
                    r = _current_residual(target, weights, spacing, rows, values, mask, device)
                    owned = tuple(slice(int(a), int(b)) for a, b in zip(low - lo, high - lo))
                    r_core = r[owned]
                    block_norm = float(la.norm(r_core.ravel(), check_finite=False))
                    block_reference = 0.0
                    if cold_reference:
                        block_reference = block_norm
                    elif need_reference:
                        # Upgrade an older checkpoint in the current pass, even if free nodes have changed.
                        anchored = np.where(mask, declared, 0.0)
                        r0 = _current_residual(target, weights, spacing, reference_rows, anchored, mask, device)
                        block_reference = float(la.norm(r0[owned].ravel(), check_finite=False))
                    window, part = space.restrict_box_part(low, high, r_core, ~mask[owned])
                    return block_norm, block_reference, window, part

                def reduce(item):
                    """Add one block's part in block order; assemble its operator rows if needed."""
                    nonlocal norm, norm0
                    lo, low, high, weights, mask, rows, exterior, job = item
                    block_norm, block_norm0, window, part = job.result() if workers else job
                    norm = math.hypot(norm, block_norm)
                    norm0 = math.hypot(norm0, block_norm0)
                    rhs.reshape(space.coarse_shape)[window] += part
                    if assemble:
                        space.add_block(lo, low, high, weights, ~mask, rows, exterior=exterior)

                # Providers (observations, fixed values, constraint rows) are called here, in block
                # order: they may cache per caller. Workers only compute on the arrays they get.
                workers = coarse_workers if coarse_workers > 1 and len(ordered) > 1 else 0
                pool = ThreadPoolExecutor(workers, thread_name_prefix="coarse-residual") if workers else None
                inflight: deque = deque()
                try:
                    for block, key in enumerate(ordered):
                        if stopped():
                            return emit("CHECKPOINTED_STOP")
                        admitted()
                        coarse_status.update(stage="residual", sweep=sweep, next_block=block)
                        emit("RUNNING", phase="coarse-residual", active_sweep=sweep, active_block=block)
                        low, high, lo, hi = bounds(key)
                        crop_shape = tuple(map(int, hi - lo))
                        target, weights, _, receipts = _observations(load_observations(lo, hi), crop_shape)
                        _record_sources(seen, receipts)
                        target, weights = _numpy(target), _numpy(weights)
                        declared = global_fixed(lo, hi, crop_shape)
                        mask = np.isfinite(declared)
                        rows = coarse_rows(lo, hi, reference_nodes if cold_reference else None)
                        reference_rows = None
                        if need_reference and not cold_reference:
                            reference_rows = coarse_rows(lo, hi, reference_nodes)
                        exterior = exterior_terms(lo, hi, rows) if assemble else None
                        arguments = (lo, hi, low, high, target, weights, declared, mask, rows, reference_rows)
                        job = pool.submit(residual_part, *arguments) if pool else residual_part(*arguments)
                        inflight.append((lo, low, high, weights, mask, rows, exterior, job))
                        del target, weights, declared, mask, rows, reference_rows, exterior, arguments, job
                        while inflight and (len(inflight) > 2 * workers or inflight[0][-1].done()):
                            reduce(inflight.popleft())
                    while inflight:
                        reduce(inflight.popleft())
                finally:
                    if pool is not None:
                        pool.shutdown(wait=True, cancel_futures=True)
                    inflight.clear()
                if assemble:
                    temporary = operator_path.with_suffix(".pending")
                    with temporary.open("wb") as stream:
                        sp.save_npz(stream, space.matrix, compressed=False)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, operator_path)
                    _sync_directory(root)
                    space.assembled = True
                    recorded = dict(sha256=_file_sha(operator_path))
                if need_reference:
                    reference_norm = norm0
                    progress = dict(progress, coarse_operator=dict(recorded, reference_residual_norm=reference_norm))
                    store.save_progress(progress)
                if space.solve is None:
                    coarse_status.update(stage="solve")
                    emit("RUNNING", phase="coarse-solve", active_sweep=sweep)
                    space.solve, space.info = space.solver(coarse_direct_limit, coarse_floor)
                if stopped():
                    return emit("CHECKPOINTED_STOP")
                relative = norm / reference_norm if reference_norm else None
                if coarse_divergence_sweeps and relative is not None:
                    history = [s.get("relative_residual") for s in progress.get("completed_sweeps") or []]
                    tail = history[-coarse_divergence_sweeps:] + [relative]
                    if (
                        len(tail) == coarse_divergence_sweeps + 1
                        and None not in tail
                        and all(b > a for a, b in zip(tail, tail[1:]))
                        and tail[-1] > _DIVERGENCE_RTOL_FACTOR * rtol
                    ):
                        raise RuntimeError(
                            f"coarse Schwarz diverging: relative residual rose {coarse_divergence_sweeps} sweeps "
                            f"in a row ({', '.join(f'{v:.4g}' for v in tail)}); the checkpoint keeps the last sweep"
                        )
                history = [s.get("relative_residual") for s in progress.get("completed_sweeps") or []]
                local_active = local_step is True or (
                    local_step == "auto"
                    and halo > 1
                    and (
                        any(s.get("local_step_active") for s in progress.get("completed_sweeps") or [])
                        or (
                            relative is not None
                            and bool(history)
                            and history[-1] is not None
                            and relative > history[-1]
                        )
                    )
                )
                solve_started = time.perf_counter()
                correction = space.solve(rhs)
                step = 1.0
                if coarse_step:
                    # Energy-optimal step along P e with the assembled operator; 1 for an exact solve.
                    curvature = float(correction @ (space.matrix @ correction))
                    slope = float(rhs @ correction)
                    step = min(max(slope / curvature, 0.0), 1.0) if curvature > 0 else 0.0
                    correction = correction * step
                solve_s = time.perf_counter() - solve_started
                generation = _save_coarse_generation(root, correction)
                previous = state
                state = dict(
                    sweep=sweep,
                    stage="apply",
                    correction_sha256=generation.name.split(".")[1],
                    correction_file=generation.name,
                    residual_norm=norm,
                    reference_residual_norm=reference_norm,
                    relative_residual=relative,
                    local_step_active=local_active,
                    step=step,
                    solve_s=solve_s,
                    seconds=time.perf_counter() - phase_started,
                    **(space.last or {}),
                )
                progress = dict(progress, coarse=state)
                store.save_progress(progress)
                # The preceding generation stays live until durable publication has
                # joined the older flush. A crashed process may also leave unreferenced
                # generations: scan for those once on resume, never once per sweep.
                if recover_coarse_files:
                    _prune_coarse_generations(root, state)
                    recover_coarse_files = False
                elif previous:
                    old = previous.get("correction_file") or "COARSE_CORRECTION.npy"
                    if old != generation.name:
                        if old != "COARSE_CORRECTION.npy" and not re.fullmatch(
                            r"COARSE_CORRECTION\.[0-9a-f]{64}\.npy", old
                        ):
                            raise ValueError("invalid previous coarse correction generation")
                        (root / old).unlink(missing_ok=True)
                coarse_status.update(state, **(space.info or {}), factor=coarse_factor, next_block=0)
                return None

            segment_started = time.perf_counter()
            segment_boundary_start = boundary_s
            segment_prefix = advice_state["work_s"] if advice_state is not None else 0.0

            def completed_advice():
                nonlocal observer, advice_state
                if observer is None or advice_state is None:
                    return
                started_observer = time.perf_counter()
                try:
                    event = snapshot()
                    metrics = deepcopy(advice_state)
                    count = metrics["observed_count"]
                    metrics["observed_rms_update"] = math.sqrt(metrics["observed_sum_sq"] / count) if count else None
                    metrics["active_wall_s"] = (
                        segment_prefix + time.perf_counter() - segment_started - (boundary_s - segment_boundary_start)
                    )
                    metrics["timing_scope"] = "active sweep including commits/observer; stop callbacks excluded"
                    event["metrics"] = metrics
                    observer.complete(event)  # Void: never a stop/sweep/publication decision.
                except AdvisoryIntegrityError:
                    raise
                except Exception as error:
                    observer_error(error)
                    observer = None
                    advice_state = None
                    return
                advice_state["control_s"] += time.perf_counter() - started_observer
                advice_state["active_wall_s"] = (
                    segment_prefix + time.perf_counter() - segment_started - (boundary_s - segment_boundary_start)
                )

            def local_device(slot):
                """The device of local solve worker ``slot`` (round robin over ``local_devices``)."""
                return device if not local_devices else local_devices[slot % len(local_devices)]

            def block_rows(lo, hi, reader):
                """The conditional rows of a crop and, for stencils under the guard, its energy rows."""
                rows = local_rows(lo, hi, reader)
                guard_rows = None
                if local_steps["active"] and rows is not None and type(constraints) is StencilConstraints:
                    guard_rows = local_stencil_energy_rows(constraints, rows._source_rows, lo, hi, reader)
                if pool is not None and rows is not None and type(constraints) is not StencilConstraints:
                    rows = rows.with_targets(rows.targets)  # A callback may reuse its targets on the next block.
                return rows, guard_rows

            def prepare_block(sweep, block, stamp, gate, reads=None):
                """Read everything one local solve needs (main thread); a returned str is a stop.

                ``stamp`` is the visit index the coarse correction compares against: the block itself,
                or its colour batch, whose blocks all read the field as it was before the batch.
                ``gate`` checks stop requests here; colour batches check them between batches only.
                ``reads`` collects the flat nodes the constraint rows read outside the crop.
                """
                nonlocal prefetched, parity, prepared
                if gate and stopped():
                    return "stop"
                admitted()
                key = ordered[block]
                low, high, lo, hi = bounds(key)
                crop_shape = tuple(map(int, hi - lo))
                emit("RUNNING", phase="observations", active_sweep=sweep, active_block=block)
                fetched = None
                if prefetch is not None and prefetch.available:
                    if prefetch.pending is None:
                        prefetch.submit(lo, hi)
                    fetched = prefetch.receive(lo, hi)
                if fetched is None:
                    values = _observations(load_observations(lo, hi), crop_shape)
                else:
                    values = _observations(fetched, crop_shape)
                    if not parity:
                        primary = _observations(load_observations(lo, hi), crop_shape)
                        if (
                            any(not np.array_equal(_numpy(a), _numpy(b)) for a, b in zip(values[:3], primary[:3]))
                            or values[3] != primary[3]
                        ):
                            raise ValueError("primary/secondary observation parity failed")
                        parity = True
                        del primary
                    prefetched += 1
                target, weights, observed, receipts = values
                _record_sources(seen, receipts)
                if prefetch is not None and prefetch.available and block + 1 < len(ordered):
                    _, _, next_lo, next_hi = bounds(ordered[block + 1])
                    prefetch.submit(next_lo, next_hi)
                # A custom fixed provider and its receipt/cache bookkeeping stay on the caller.
                guarded = local_steps["active"]
                deferred = (
                    pool is not None and fixed is None and type(constraints) is StencilConstraints and not guarded
                )
                with store_lock:
                    current = store.read(lo, hi)
                reader = exterior_reader(stamp if correction is not None else None, locked=deferred, reads=reads)
                declared = None if fixed is None else global_fixed(lo, hi, crop_shape)
                if correction is not None:
                    current += pending_correction(lo, hi, stamp, declared)
                    coarse_status.update(stage="apply", next_block=block)
                rows, guard_rows = (None, None) if deferred else block_rows(lo, hi, reader)
                fixed_values = np.full(crop_shape, np.nan)
                for axis in range(3):
                    for side, internal in ((0, lo[axis] > 0), (-1, hi[axis] < shape[axis])):
                        if internal:
                            plane: list[slice | int] = [slice(None)] * 3
                            plane[axis] = side
                            fixed_values[tuple(plane)] = current[tuple(plane)]
                if declared is None:
                    if zero_gauge and not lo.any():
                        fixed_values[0, 0, 0] = 0.0
                else:
                    np.copyto(fixed_values, declared, where=np.isfinite(declared))
                if gate and stopped():
                    return "stop"
                admitted()
                emit("RUNNING", phase="solving", active_sweep=sweep, active_block=block)
                token = "static" if constraints is None or isinstance(constraints, StencilConstraints) else None
                key_provider = getattr(constraints, "prepared_key", None)
                if prepared_cache_bytes and callable(key_provider):
                    token = key_provider(lo, hi)
                    if token is not None and (not isinstance(token, str) or len(token) > 256):
                        raise ValueError("prepared_key must return a string of at most 256 characters or None")
                prepared_key = (*map(int, (*lo, *hi)), token)
                prepared = prepared_cache.get(prepared_key)
                if prepared is not None:
                    prepared_stats["hits"] += 1
                else:
                    prepared_stats["builds"] += 1
                    if prepared_cache_bytes and token is not None:
                        if prepared_key in denied_keys:
                            prepared_stats["skipped_snapshots"] += 1
                        else:
                            prepared = PreparedField()
                job = dict(
                    block=block,
                    key=key,
                    low=low,
                    lo=lo,
                    hi=hi,
                    rows_reader=reader if deferred else None,
                    guard_rows=guard_rows,
                    owned=tuple(slice(int(a), int(b)) for a, b in zip(low - lo, high - lo)),
                    target=target,
                    weights=weights,
                    observed=observed,
                    current=current,
                    rows=rows,
                    fixed_values=fixed_values,
                    prepared=prepared,
                    prepared_key=prepared_key,
                )
                prepared = None
                return job

            local_steps = dict(minimum=1.0, damped=0, active=local_step is True)

            def energy_step(job, rows, delta, where):
                """The energy-optimal length, clipped to [0, 1], of the committed core update.

                The crop is solved with its halo free, but only the core is committed: the halo
                part of the minimiser is dropped. With stiff pair rows across the core face that
                truncated update can raise the energy (PHerc0175A, November 2026: the residual of
                a 34.56 um field rose from sweep 6 on). Along the committed direction ``d`` the
                energy changes by ``-a r.d + a^2/2 d.Ad``; ``a = r.d / d.Ad`` minimises it, and
                ``a <= 1`` keeps the step inside the solve. Two crop residuals give ``r`` and ``Ad``.
                A full step that lowers the energy (``a >= 1/2``) is kept as is: only blocks whose
                committed update would raise the energy are shortened.
                """
                owned, current = job["owned"], job["current"]
                mask = np.isfinite(job["fixed_values"])
                values = np.where(mask, job["fixed_values"], current)
                moved = values.copy()
                moved[owned] += delta
                r = _current_residual(job["target"], job["weights"], spacing, rows, values, mask, str(where))
                r_moved = _current_residual(job["target"], job["weights"], spacing, rows, moved, mask, str(where))
                d = delta.astype(np.float64)
                slope = float(np.sum(r[owned] * d))
                curvature = float(np.sum((r - r_moved)[owned] * d))

                if not (curvature > 0 and math.isfinite(slope)):
                    return 0.0
                if 2.0 * slope >= curvature:  # The full update lowers the energy: keep it.
                    return 1.0
                return max(slope / curvature, 0.0)

            def guard_decoded(job, rows, core, exact_mask):
                # The published core is substituted directly. Reconstructing it by adding
                # a rounded displacement could give different binary64 endpoint values.
                owned = job["owned"]
                fixed = job["fixed_values"]
                start = np.where(np.isfinite(fixed), fixed, job["current"])
                end = start.copy()
                original = job["guard_rows"]
                conditional = rows if original is None else None

                def upper(values):
                    end[owned] = values
                    return decoded_energy_change_upper(
                        job["target"], job["weights"], spacing, start, end, owned, conditional, original
                    )

                record = dict(
                    scope="declared_conditional_rows" if rows is not None and original is None else "original_rows",
                    baseline="feasible_field_with_pending_coarse" if correction is not None else "feasible_field",
                    normal_change_upper=None,
                    lossless_change_upper=None,
                )
                try:
                    decoded = BlockStore.preview_core(core, exact_mask)
                except ValueError:
                    decoded = None  # The ordinary codec cannot represent this candidate.
                if decoded is not None:
                    bound = upper(decoded)
                    record["normal_change_upper"] = bound if math.isfinite(bound) else None
                    if bound <= 0:
                        return core, exact_mask, decoded, dict(record, decision="ordinary_codec", change_upper=bound)

                # If rounding spoiled a descent direction, preserve the proposal itself
                # when it passes. A tie or an indefinite interval keeps the feasible baseline.
                exact_mask = np.ones(core.shape, bool)
                if np.isfinite(core).all() and (decoded is None or not np.array_equal(core, decoded)):
                    bound = upper(core)
                    record["lossless_change_upper"] = bound if math.isfinite(bound) else None
                    if bound <= 0:
                        return core, exact_mask, core, dict(record, decision="lossless_proposal", change_upper=bound)
                baseline = start[owned].copy()
                return baseline, exact_mask, baseline, dict(record, decision="retained_feasible_core", change_upper=0.0)

            def solve_block(job, slot=0):
                """The local solve of a prepared block; safe on a worker thread (own CUDA stream).

                Returns the owned core and everything the commit needs, so the crop arrays can go.
                """
                where = torch.device(local_device(slot))
                context = contextlib.ExitStack()
                if where.type == "cuda" and (local_workers > 1 or local_devices):
                    streams = getattr(worker_state, "streams", None)
                    if streams is None:
                        streams = worker_state.streams = {}
                    if where not in streams:
                        streams[where] = torch.cuda.Stream(where)
                    context.enter_context(torch.cuda.device(where))
                    context.enter_context(torch.cuda.stream(streams[where]))
                rows = job["rows"]
                if job["rows_reader"] is not None:
                    rows = constraints.restrict(job["lo"], job["hi"], job["rows_reader"])
                with context:
                    result, solver = solve_field(
                        job["target"],
                        job["weights"],
                        spacing,
                        constraints=rows,
                        fixed=job["fixed_values"],
                        initial=job["current"],
                        device=str(where) if local_devices else device,
                        dtype=dtype,
                        preconditioner=preconditioner,
                        kernel=kernel,
                        rtol=rtol,
                        maxiter=maxiter,
                        return_tensor=True,
                        prepared=job["prepared"],
                    )
                    owned = job["owned"]
                    core = _numpy(result[owned])
                del result
                delta = core - job["current"][owned]
                step = 1.0
                if local_steps["active"] and halo > 1 and delta.any():
                    # The step is measured from the start values with anchors applied, so an
                    # anchor's own jump to its fixed value is never scaled.
                    fixed_owned = job["fixed_values"][owned]
                    start = np.where(np.isfinite(fixed_owned), fixed_owned, job["current"][owned])
                    move = np.where(np.isfinite(fixed_owned), 0.0, core - start)
                    if move.any():
                        step = energy_step(job, rows, move, where if local_devices else device)
                    if step != 1.0:
                        core = (start + step * move).astype(core.dtype, copy=False)
                        delta = core - job["current"][owned]
                # The local dtype can itself round prescribed values. Restore the original
                # declarations before encoding, including for float32 solves.
                declared = job["fixed_values"][owned]
                anchor = np.isfinite(declared)
                if anchor.any():
                    core = np.array(core, dtype=np.float64, copy=True)
                    core[anchor] = declared[anchor]
                    delta = core - job["current"][owned]
                exact_mask = anchor if anchor.any() else None
                guard = None
                if local_steps["active"]:
                    core, exact_mask, decoded, guard = guard_decoded(job, rows, core, exact_mask)
                    if guard["decision"] == "retained_feasible_core":
                        step = 0.0
                    delta = decoded - job["current"][owned]
                return dict(
                    core=core,
                    guard=guard,
                    step=step,
                    delta=delta if observer is not None else None,
                    change=float(np.max(abs(delta))),
                    solver=solver,
                    owned_observed=_numpy(job["observed"][owned]),
                    exact_mask=exact_mask,
                )

            def commit_block(sweep, job, solved, block_started, block_boundary_start):
                """Account for and commit one solved block (main thread, in block order)."""
                nonlocal maximum, progress, completed, nonconverged, observer, advice_state, anchors_checked
                block, key, prepared_key = job["block"], job["key"], job["prepared_key"]
                prepared_job, solver = job["prepared"], solved["solver"]
                if prepared_job is not None and prepared_key not in prepared_cache:
                    retained = prepared_job.retained_bytes + 4096  # Bounds key and cache-container overhead.
                    if retained <= prepared_cache_bytes - prepared_stats["retained_bytes"]:
                        prepared_cache[prepared_key] = prepared_job
                        prepared_stats["retained_bytes"] += retained
                        prepared_stats["entries"] = len(prepared_cache)
                        prepared_stats["peak_bytes"] = prepared_stats["retained_bytes"]
                        prepared_stats["peak_entries"] = len(prepared_cache)
                    elif 4096 <= prepared_cache_bytes - prepared_stats["retained_bytes"]:
                        denied_keys.add(prepared_key)
                        prepared_stats["denied_entries"] = len(denied_keys)
                        prepared_stats["denied_bytes"] += 4096
                        prepared_stats["retained_bytes"] += 4096
                        prepared_stats["peak_denied_entries"] = len(denied_keys)
                        prepared_stats["peak_denied_bytes"] = prepared_stats["denied_bytes"]
                        prepared_stats["peak_bytes"] = prepared_stats["retained_bytes"]
                job["prepared"] = None
                if kernel != "eager":
                    used = solver.get("kernel", "eager")
                    kernel_counts[used] = kernel_counts.get(used, 0) + 1
                block_converged = bool(solver["converged"])
                if not block_converged and (nonconvergence_policy != "continue" or solver.get("reason") != "maxiter"):
                    raise RuntimeError("conditional block did not converge")
                core, change, owned_observed = solved["core"], solved["change"], solved["owned_observed"]
                maximum = max(maximum, change)
                if block == 0:
                    local_steps.update(minimum=1.0, damped=0)
                local_steps["minimum"] = min(local_steps["minimum"], solved["step"])
                local_steps["damped"] += solved["step"] < 1.0
                if observer is not None:
                    telemetry_started = time.perf_counter()
                    delta, selected = solved.pop("delta"), None
                    try:
                        assert advice_state is not None and block_started is not None
                        if solved["guard"] is not None:
                            advice_state["measurement_scope"] = "decoded_owned_observed"
                        selected = delta[owned_observed]
                        square_sum = float(np.sum(selected * selected, dtype=np.float64))
                        cumulative = advice_state["observed_sum_sq"] + square_sum
                        if not math.isfinite(cumulative):
                            raise ArithmeticError("nonfinite advisory sum of squares")
                        advice_state["observed_sum_sq"] = cumulative
                        advice_state["observed_count"] += int(selected.size)
                        if selected.size:
                            local_max = float(np.max(abs(selected)))
                            advice_state["observed_max_update"] = max(
                                advice_state["observed_max_update"] or 0.0, local_max
                            )
                            # One representative per block, bounded deterministic rank.
                            ij = np.asarray(np.unravel_index(int(owned_observed.argmax()), core.shape)) + job["low"]
                            rank = hashlib.sha256(key.astype("<i8").tobytes()).hexdigest()
                            candidate = dict(node=int(np.ravel_multi_index(tuple(ij), shape)), rank=rank)
                            advice_state["candidates"] = sorted(
                                advice_state["candidates"] + [candidate], key=lambda value: value["rank"]
                            )[:32]
                        advice_state["next_block"] = block + 1
                        advice_state["control_s"] += time.perf_counter() - telemetry_started
                        advice_state["work_s"] += (
                            time.perf_counter() - block_started - (boundary_s - block_boundary_start)
                        )
                    except Exception as error:
                        observer_error(error)
                        advice_state = None
                        observer = None
                    finally:
                        del selected, delta
                next_completed = list(completed)
                if block + 1 == len(ordered):
                    stats = dict(sweep=sweep, cores=len(ordered), max_core_update=maximum)
                    if guard_requested:  # Advisory: a resume inside the sweep restarts the count.
                        stats.update(
                            local_step_active=local_steps["active"],
                            min_local_step=local_steps["minimum"],
                            damped_local_steps=local_steps["damped"],
                        )
                    if coarse_factor is not None:
                        opened = progress.get("coarse") or {}
                        stats.update(relative_residual=opened.get("relative_residual"), coarse_s=opened.get("seconds"))
                    next_completed.append(stats)
                if block + 1 == len(ordered) and sweep >= first_exact_sweep:
                    anchors_checked = True
                # The store verifies exact anchor round trips before publishing this progress.
                pending = dict(
                    sweep=sweep,
                    next_block=block + 1,
                    sweep_max_update=maximum,
                    completed_sweeps=next_completed,
                    source_receipts=seen,
                    nonconverged_solves=nonconverged + (not block_converged),
                    solver=dict(solver, scope="pre_encoding_local_solve"),
                    core_max_update=change,
                    **({"local_energy_guard": solved["guard"]} if solved["guard"] is not None else {}),
                    decoded_fixed_value_error_max=0.0 if anchors_checked else None,
                    exact_anchors_on_committed_chunks=anchors_checked,
                    first_exact_sweep=first_exact_sweep,
                    global_converged=False,
                    physical_acceptance=False,
                    **{k: progress[k] for k in ("coarse", "coarse_operator") if k in progress},
                )
                admitted()
                if observer is None:
                    commit = store.commit(key, core, pending, owned_observed, exact_mask=solved["exact_mask"])
                else:

                    def prepare(event):
                        observed_at = time.perf_counter()
                        try:
                            observer.prepare(event, deepcopy(advice_state))
                        finally:
                            advice_state["control_s"] += time.perf_counter() - observed_at

                    commit = store.commit(
                        key, core, pending, owned_observed, prepare=prepare, exact_mask=solved["exact_mask"]
                    )
                    if commit["prepare_error"]:
                        observer_error(RuntimeError(commit["prepare_error"]))
                progress, completed = pending, next_completed
                nonconverged = pending["nonconverged_solves"]
                if block + 1 == len(ordered):
                    completed_advice()
                    if coarse_factor is not None:
                        coarse_status.update(stage="done", next_block=len(ordered))
                    # Publish the finished sweep while the next one starts from memory.
                    store.flush(wait=False)
                emit("RUNNING", phase="checkpointed")

            def colour_batch(sweep, start, end):
                """Solve blocks ``start:end`` (one colour) against the field as it was before them.

                Every read of the batch happens before its first commit, and commits follow block
                order, so the field does not depend on how many workers ran or in which order the
                solves finished. Up to ``2 * local_workers`` prepared blocks wait for a worker.
                """
                nonlocal warm
                solved: dict[int, dict[str, Any]] = {}
                jobs: dict[int, dict[str, Any]] = {}
                if local_workers == 1:
                    for block in range(start, end):
                        job = prepare_block(sweep, block, start, gate=False)
                        solved[block] = solve_block(job)
                        jobs[block] = dict(
                            job,
                            target=None,
                            weights=None,
                            observed=None,
                            current=None,
                            rows=None,
                            rows_reader=None,
                            guard_rows=None,
                            fixed_values=None,
                        )
                        del job
                else:
                    waiting: deque = deque()

                    def collect():
                        block, future = waiting.popleft()
                        solved[block] = future.result()
                        jobs[block].update(
                            target=None,
                            weights=None,
                            observed=None,
                            current=None,
                            rows=None,
                            rows_reader=None,
                            guard_rows=None,
                            fixed_values=None,
                        )

                    for block in range(start, end):
                        job = prepare_block(sweep, block, start, gate=False)
                        jobs[block] = job
                        waiting.append((block, pool.submit(worker, job)))
                        del job
                        # The first solve of a process runs alone: kernels and probes initialise once.
                        while waiting and (not warm or len(waiting) >= 2 * local_workers):
                            collect()
                            warm = True
                    while waiting:
                        collect()
                if stopped():
                    return "stop"
                for block in range(start, end):
                    commit_block(sweep, jobs.pop(block), solved.pop(block), None, boundary_s)
                return None

            def guarded_batch(sweep, start, end):
                """Solve the coupled colour ``start:end`` under the energy guard, one stamp per block.

                The field is the one obtained by solving and committing the blocks one after
                another. A block whose crop and exterior reads stay clear of the cores still
                being solved sees the same values either way, so its solve (iteration, energy
                step and decoded-energy bound) runs on a worker while the next blocks are
                prepared. A block that does read such a core waits for those commits and reads
                its rows again. Commits follow block order.
                """
                nonlocal warm
                visit[tuple(ordered[start:end].T)] = np.arange(start, end)
                if pool is None:
                    for block in range(start, end):
                        job = prepare_block(sweep, block, block, gate=False)
                        commit_block(sweep, job, solve_block(job), None, boundary_s)
                    return
                waiting: deque = deque()

                def collect():
                    _, job, future = waiting.popleft()
                    commit_block(sweep, job, future.result(), None, boundary_s)

                def unsettled(stamps, block):
                    """Whether any of these chunks is a core of this batch still being solved."""
                    return bool(waiting) and bool(((stamps >= waiting[0][0]) & (stamps < block)).any())

                for block in range(start, end):
                    _, _, lo, hi = bounds(ordered[block])
                    crop = tuple(slice(int(a), int(b) + 1) for a, b in zip(lo // chunk, (hi - 1) // chunk))
                    if unsettled(visit[crop], block):
                        while waiting:
                            collect()
                    reads: list[np.ndarray] = []
                    job = prepare_block(sweep, block, block, gate=False, reads=reads)
                    if waiting and reads:
                        zyx = np.column_stack(np.unravel_index(np.concatenate(reads), shape))
                        if unsettled(visit[tuple((zyx // chunk).T)], block):
                            while waiting:
                                collect()
                            reader = exterior_reader(block if correction is not None else None)
                            job["rows"], job["guard_rows"] = block_rows(job["lo"], job["hi"], reader)
                    waiting.append((block, job, pool.submit(worker, job)))
                    del job
                    # The first solve of a process runs alone: kernels and probes initialise once.
                    while waiting and (not warm or len(waiting) >= 2 * local_workers):
                        collect()
                        warm = True
                while waiting:
                    collect()

            store_lock = threading.Lock()

            worker_state = threading.local()
            worker_slots = itertools.count()
            warm = False
            pool = ThreadPoolExecutor(local_workers, thread_name_prefix="block-solve") if local_workers > 1 else None

            def worker(job):
                slot = getattr(worker_state, "slot", None)
                if slot is None:
                    slot = worker_state.slot = next(worker_slots)
                return solve_block(job, slot)

            try:
                if first_block == len(ordered):
                    completed_advice()
                if stopped():
                    return emit("CHECKPOINTED_STOP")
                if first_block == len(ordered):
                    first_sweep, first_block, maximum = first_sweep + 1, 0, 0.0
                for sweep in range(first_sweep, sweeps + 1):
                    if sweep != first_sweep:
                        maximum = 0.0
                    if observer is not None and (advice_state is None or advice_state["sweep"] != sweep):
                        advice_state = _new_advice(sweep, 0, scientific_sha)
                        segment_started, segment_prefix = time.perf_counter(), 0.0
                        segment_boundary_start = boundary_s
                    if coarse_factor is not None:
                        finished = coarse_phase(sweep)
                        if finished is not None:
                            return finished
                        if local_step == "auto":
                            local_steps["active"] = bool((progress.get("coarse") or {}).get("local_step_active"))
                    begin = first_block if sweep == first_sweep else 0
                    if colours:
                        for index, (start, end) in enumerate(zip(batch_starts[:-1], batch_starts[1:])):
                            if end <= begin:
                                continue
                            if stopped():
                                return emit("CHECKPOINTED_STOP")
                            if local_steps["active"] and index in coupled_batches:
                                # Different cores of the same colour can share a fibre row or
                                # eliminated group centre. Their individual step estimates at
                                # a frozen field omit the cross term. Each solve reads the
                                # commits of the blocks before it.
                                guarded_batch(sweep, start, end)
                                continue
                            if colour_batch(sweep, start, end) == "stop":
                                return emit("CHECKPOINTED_STOP")
                        continue
                    for block in range(begin, len(ordered)):
                        block_started = time.perf_counter() if observer is not None else None
                        block_boundary_start = boundary_s
                        job = prepare_block(sweep, block, block, gate=True)
                        if isinstance(job, str):
                            return emit("CHECKPOINTED_STOP")
                        solved = solve_block(job)
                        if stopped():
                            return emit("CHECKPOINTED_STOP")
                        commit_block(sweep, job, solved, block_started, block_boundary_start)
                        del job, solved
                if verify_final_residual and residual_check["available"] and not verify_checkpoint():
                    return emit("CHECKPOINTED_STOP")
                return emit("SWEEP_BUDGET_REACHED")
            except Exception as error:
                if pool is not None:
                    pool.shutdown(wait=True, cancel_futures=True)  # No solve outlives the failure.
                emit("RESOURCE_UNAVAILABLE" if isinstance(error, ResourceUnavailable) else "FAILED", error=str(error))
                raise
            finally:
                if pool is not None:
                    pool.shutdown(wait=True, cancel_futures=True)
    finally:
        release_prepared()
        if prefetch is not None:
            prefetch.close()
