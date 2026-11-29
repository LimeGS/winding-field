"""Compare two CLI field routes on frozen maps and traced fibres against a SciPy global solve.

Requires the winding-field CLI source on PYTHONPATH alongside this repository's src.
The input is a small ordinary prepared run with PREPARED.json, maps, FIBRES.json and
fibres/fibres.sqlite. Example for a 32-cubed ROI:

    python benchmarks/winding/compare_schwarz_tiles.py --prepared /path/to/run \
        --output /tmp/compare-output --schwarz-sweeps 1 4 8

The driver crops existing predictions (no repeated CT inference) and stages two tile
ROIs along X, which allows a split below the planner's 64-node core minimum. The
individual field solves, prior interpolation, overlap join and file codecs are the
CLI implementations. A run with externally annotated sheets is needed for physical
error; the independent global reference here measures numerical agreement in turns.
"""

import argparse
import hashlib
import itertools
import json
import shutil
import sqlite3
import subprocess
import time
import zipfile
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import cg

MIN_COVERAGE = 0.99
MAX_FIELD_ERROR_TURNS = 0.01
MAX_RELATIVE_RESIDUAL = 0.01


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def freeze_inputs(source, destination):
    destination.mkdir(parents=True)
    for name in ("FIBRES.json", "PREPARED.json"):
        shutil.copyfile(source / name, destination / name)
    for name in ("maps", "fibres"):
        shutil.copytree(source / name, destination / name)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sources(archive):
    from winding_field import field, scroll

    import block_solver
    import field_solver

    core = Path(block_solver.__file__).resolve().parent
    cli = Path(field.__file__).resolve().parent

    def revision(directory):
        result = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
        return result.stdout.strip() if result.returncode == 0 else None

    cli_sha = revision(cli)
    if archive:
        with zipfile.ZipFile(archive) as bundle:
            for file in (cli / "field.py", cli / "scroll.py"):
                matches = [s for s in bundle.namelist() if s.endswith("/src/winding_field/" + file.name)]
                if len(matches) != 1 or bundle.read(matches[0]) != file.read_bytes():
                    raise ValueError("CLI source does not match the supplied ZIP")
            cli_sha = bundle.comment.decode("ascii") or None
    modules = [Path(x.__file__) for x in (block_solver, field_solver, field, scroll)]
    return dict(
        core_revision=revision(core),
        cli_revision=cli_sha,
        cli_archive_sha256=digest(archive) if archive else None,
        files_sha256={p.name: digest(p) for p in [*modules, Path(__file__)]},
    )


def interpolation(points, shape, origin, spacing):
    """Build a trilinear evaluation matrix independently of the solver stencil code."""
    position = ((points - origin) / spacing)[:, ::-1]
    if np.any(position < -1e-8) or np.any(position > np.asarray(shape) - 1 + 1e-8):
        raise ValueError("pair endpoint outside reference grid")
    position = np.clip(position, 0, np.asarray(shape) - 1)
    base = np.minimum(position.astype(int), np.asarray(shape) - 2)
    fraction = position - base
    indices, coeff = [], []
    for offset in itertools.product((0, 1), repeat=3):
        indices.append(np.ravel_multi_index((base + offset).T, shape))
        coeff.append(np.where(offset, fraction, 1 - fraction).prod(axis=1))
    row = np.tile(np.arange(len(points)), 8)
    return sparse.csr_matrix(
        (np.concatenate(coeff), (row, np.concatenate(indices))), shape=(len(points), int(np.prod(shape)))
    )


def reference_system(source, pair_weight):
    """Share only the CLI input observations and endpoints, then form independent CSR equations."""
    from winding_field import field
    from winding_field.artifacts import Tiles

    meta, fibres = [read_json(source / name) for name in ("PREPARED.json", "FIBRES.json")]
    geometry = field.field_geometry(meta)
    shape = tuple(geometry["shape_zyx"])
    lo, hi = np.zeros(3, dtype=int), np.array(shape)
    with closing(Tiles(source / "maps", readonly=True)) as maps:
        cal = field.calibration(maps, meta)
        target, weights, observed = field.sample_prior(maps, meta, geometry, cal, lo, hi)
        with closing(sqlite3.connect((source / "fibres/fibres.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
            points = field._pair_points(db, meta, fibres, geometry, maps, lo, hi)
    ids = np.arange(np.prod(shape)).reshape(shape)
    matrices, targets = [], []
    for axis, pitch in enumerate(geometry["spacing_xyz"][::-1]):
        left, right = [slice(None)] * 3, [slice(None)] * 3
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        a, b = ids[tuple(left)].ravel(), ids[tuple(right)].ravel()
        w = np.sqrt((weights.flat[a].astype(float) + weights.flat[b]) / 2)
        gradient = target[..., 2 - axis].astype(float).ravel()
        row = np.arange(len(a))
        matrices.append(sparse.csr_matrix((np.r_[-w, w], (np.r_[row, row], np.r_[a, b])), shape=(len(row), ids.size)))
        targets.append(w * (gradient[a] + gradient[b]) * pitch / 2)
    count = 0
    if points is not None:
        count = len(points[0])
        p, q = [interpolation(x, shape, geometry["origin_xyz"], geometry["spacing_xyz"]) for x in points]
        matrices.append(np.sqrt(pair_weight) * (p - q))
        targets.append(np.zeros(count))
    design = sparse.vstack(matrices, format="csr")
    return (design.T @ design).tocsr(), design.T @ np.concatenate(targets), observed, count


def solve_reference(matrix, rhs, shape, anchor):
    free = np.ones(len(rhs), dtype=bool)
    index = np.ravel_multi_index(anchor["index_zyx"], shape)
    free[index] = False
    reduced = matrix[free][:, free]
    b = rhs[free] - matrix[free, index].toarray().ravel() * anchor["value"]
    x, status = cg(reduced, b, M=sparse.diags(1 / reduced.diagonal()), rtol=1e-11, atol=0.0, maxiter=20000)
    if status:
        raise RuntimeError(f"global SciPy CG did not converge: {status}")
    full = np.full(len(rhs), anchor["value"], dtype=np.float64)
    full[free] = x
    return full.reshape(shape), free, float(np.linalg.norm(b))


def crop_inputs(source, run, lo, hi):
    from winding_field.artifacts import Tiles

    run.mkdir(parents=True)
    shutil.copyfile(source / "FIBRES.json", run / "FIBRES.json")
    shutil.copytree(source / "fibres", run / "fibres")
    meta = read_json(source / "PREPARED.json")
    fibres = read_json(source / "FIBRES.json")
    shape = (hi - lo).tolist()
    with closing(Tiles(source / "maps", readonly=True)) as original:
        if not fibres.get("spatial_index") and meta["prediction"] != "qual-v2":
            if max(original.shape) > original.chunk:
                raise ValueError("unindexed fibres must come from one original map chunk")
        names = list(original.load((0, 0, 0)))
        with closing(
            Tiles(
                run / "maps",
                shape,
                max(shape),
                identity=dict(parent=meta["tiles_sha256"], crop=[lo.tolist(), hi.tolist()]),
            )
        ) as cropped:
            cropped.write((0, 0, 0), original.read_many(names, lo, hi))
            meta["tiles_sha256"] = cropped.identity()
            meta["identity"] = cropped.meta["identity"]
    roi0 = np.asarray(meta["roi_lo_zyx"])
    stride = int(meta["stride"])
    meta.update(
        origin_xyz=(np.asarray(meta["origin_xyz"]) + lo[::-1] * meta["spacing_xyz"]).tolist(),
        shape_zyx=shape,
        roi_lo_zyx=(roi0 + lo * stride).tolist(),
        roi_hi_zyx=(roi0 + (hi - 1) * stride + 1).tolist(),
    )
    write_json(run / "PREPARED.json", meta)


def run_field(run, config):
    from winding_field import field

    start = time.perf_counter()
    result = field.solve(run, config)
    elapsed = time.perf_counter() - start
    if result["status"] != "FIELD_READY":
        raise RuntimeError(f"field solve failed: {result['status']}")
    write_json(run / "RUN.json", dict(stages=dict(field=dict(status=result["status"]))))
    return result, elapsed


def errors(values, valid, ref, expected, matrix, rhs, free, scale):
    # Shift the whole stored field to the reference gauge. All rows annihilate constants.
    pin_error = float(values.ravel()[~free][0] - ref.ravel()[~free][0])
    canonical = values.ravel() - pin_error
    unshifted = values.ravel().copy()
    unshifted[~free] = ref.ravel()[~free]
    residual = float(np.linalg.norm((matrix @ canonical - rhs)[free]))
    dirichlet_residual = float(np.linalg.norm((matrix @ unshifted - rhs)[free]))
    measured = valid & expected
    if not expected.any():
        raise ValueError("no supported input observations")
    if not measured.any():
        raise ValueError("no common covered nodes")
    delta = (values - ref)[measured]
    shift = float(np.median(delta))
    abs_shape = np.abs(delta - shift)
    return dict(
        common_nodes=int(measured.sum()),
        expected_nodes=int(expected.sum()),
        fraction=float(measured.sum() / expected.sum()),
        median_offset_turns=shift,
        raw_rmse_turns=float(np.sqrt(np.mean(delta**2))),
        raw_max_abs_turns=float(np.max(np.abs(delta))),
        aligned_p95_abs_turns=float(np.percentile(abs_shape, 95)),
        aligned_rmse_turns=float(np.sqrt(np.mean(abs_shape**2))),
        aligned_max_abs_turns=float(abs_shape.max()),
        reference_pin_error_turns=pin_error,
        absolute_global_residual=residual,
        relative_global_residual=residual / scale if scale else None,
        relative_dirichlet_residual_without_shift=dirichlet_residual / scale if scale else None,
    )


def numerical_checks(outcome, mode):
    checks = dict(coverage=outcome["fraction"] >= MIN_COVERAGE)
    if mode == "absolute":
        checks["raw_max"] = outcome["raw_max_abs_turns"] <= MAX_FIELD_ERROR_TURNS
        checks["pin"] = abs(outcome["reference_pin_error_turns"]) <= MAX_FIELD_ERROR_TURNS
        residual = outcome["relative_dirichlet_residual_without_shift"]
    elif mode == "shape":
        checks["p95"] = outcome["aligned_p95_abs_turns"] <= MAX_FIELD_ERROR_TURNS
        residual = outcome["relative_global_residual"]
    else:
        raise ValueError(f"unknown numerical comparison mode: {mode}")
    checks["residual"] = residual is not None and residual <= MAX_RELATIVE_RESIDUAL
    return checks


def add_acceptance_argument(parser):
    parser.add_argument(
        "--require",
        choices=("shape", "absolute"),
        help="exit unsuccessfully if any route or sweep budget misses the selected numerical gate",
    )


def surface_errors(values, support, meta, annotations):
    """Score frozen signed levels against crossings on the annotated surface normals.

    JSON contains frame, ct_metadata_sha256, provenance, sign (+1 or -1), anchor
    {xyz_um, level}, and samples [{xyz_um, normal_xyz, level, half_gap_um}]. Normals
    use physical XYZ. The external anchor fixes only phase. All annotated samples
    remain in denominators, including targets outside the crop and missing crossings.
    """
    if (
        annotations.get("schema") != "winding-surface-points-v1"
        or not annotations.get("provenance")
        or annotations.get("frame") != meta["frame"]
        or not meta["source"]["metadata_sha256"]
        or annotations.get("ct_metadata_sha256") != meta["source"]["metadata_sha256"]
        or annotations.get("sign") not in (-1, 1)
    ):
        raise ValueError("invalid or mismatched external surface frame, CT, provenance or sign")
    pitch = float(meta["spacing_xyz"][0])
    origin = np.asarray(meta["origin_xyz"])

    def sample(points):
        indices = ((np.asarray(points) - origin) / pitch)[:, ::-1].T
        kwargs = dict(order=1, mode="constant", prefilter=False)
        result = map_coordinates(values, indices, cval=np.nan, **kwargs)
        density = map_coordinates(support.astype(float), indices, cval=0.0, **kwargs)
        result[density < 1 - 1e-12] = np.nan
        return result

    def point(row):
        level, xyz = row["level"], np.asarray(row["xyz_um"], float)
        if type(level) is not int or xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("expected integer wrap level and finite physical XYZ")
        return xyz, level

    anchor, level0 = point(annotations["anchor"])
    baseline = sample([anchor])[0]
    signed = annotations["sign"]
    annotations_rows = annotations["samples"]
    if not annotations_rows:
        raise ValueError("empty external reference")
    available, mismatches, distances, ratios = 0, 0, [], []
    for row in annotations_rows:
        xyz, level = point(row)
        norm = np.asarray(row["normal_xyz"], float)
        gap = float(row["half_gap_um"])
        if norm.shape != (3,) or not np.isclose(np.linalg.norm(norm), 1, atol=1e-5) or not np.isfinite(gap) or gap <= 0:
            raise ValueError("need unit physical XYZ normal and positive independent half-gap")
        # Search up to a whole annotated gap in each direction. Never bridge a missing sample.
        steps = max(4, int(np.ceil(2 * gap / (pitch / 4))))
        t = np.linspace(-2 * gap, 2 * gap, 2 * steps + 1)
        v = signed * (sample(xyz + t[:, None] * norm) - baseline) + level0 - level
        if np.isfinite(v[steps]):
            available += 1
            mismatches += int(abs(v[steps]) > 0.5)
        # A flat run at the target level has no unique sheet intersection.
        adjacent = np.isfinite(v[:-1]) & np.isfinite(v[1:])
        changes = np.flatnonzero(adjacent & (v[:-1] * v[1:] <= 0) & (v[1:] != v[:-1]))
        if changes.size:
            u = changes
            roots = t[u] - v[u] * (t[u + 1] - t[u]) / (v[u + 1] - v[u])
            distance = float(min(abs(roots)))
            distances.append(distance / pitch)
            ratios.append(distance / gap)
    n = len(annotations_rows)
    return dict(
        total_samples=n,
        anchor_covered=bool(np.isfinite(baseline)),
        phase_covered=available,
        winding_class_mismatches=mismatches,
        crossings_covered=len(ratios),
        crossing_coverage=len(ratios) / n,
        within_half_gap_fraction_all=sum(r <= 1 for r in ratios) / n,
        p95_distance_vox_on_crossings=float(np.percentile(distances, 95)) if distances else None,
        p95_distance_over_half_gap_on_crossings=float(np.percentile(ratios, 95)) if ratios else None,
    )


def main(args):
    import scipy
    import torch
    from winding_field import field, scroll

    torch.set_num_threads(1)
    source, out = args.prepared.resolve(), args.output.resolve()
    meta = read_json(source / "PREPARED.json")
    shape = np.array(meta["shape_zyx"])
    pitch = meta["spacing_xyz"][0]
    split = shape[2] // 2
    if (
        meta.get("bounded_preparation")
        or not np.allclose(pitch, meta["spacing_xyz"])
        or not 0 < args.overlap < min(split, shape[2] - split)
        or min(shape) < 8
        or args.block >= max(shape)
    ):
        raise ValueError("requires isotropic ordinary prepared grid with room for both tiles")
    if min(args.schwarz_sweeps) < 1 or len(set(args.schwarz_sweeps)) != len(args.schwarz_sweeps):
        raise ValueError("Schwarz sweep budgets must be positive and distinct")
    out.mkdir(parents=True, exist_ok=False)
    settings = dict(
        device="cpu",
        rtol=args.rtol,
        maxiter=args.maxiter,
        fibre_weight=args.fibre_weight,
        field_memory="all",
        field_chunk=int(shape.max()),
        field_halo=0,
        sweeps=1,
    )
    prior = out / "prior"
    freeze_inputs(source, prior)
    _, prior_time = run_field(prior, dict(settings, field_spacing_um=pitch * 4))
    settings.update(field_prior=str(prior), field_prior_calibration="inherit")
    matrix, rhs, expected, pairs = reference_system(source, args.fibre_weight)
    comparison = {}
    require = getattr(args, "require", None)
    mode = require or "shape"
    reference = None
    first_anchor = None
    annotations = read_json(args.annotations) if args.annotations else None

    def score(run):
        with field.open_field(run) as saved:
            values, valid = saved.read([0, 0, 0], shape)
        # Require all fine voxels stored before using them in the global residual.
        receipt = read_json(run / "FIELD.json")
        from winding_field.surface_sources import FieldSource

        desc = dict(
            kind="chunks",
            path=str(run / "field/CHECKPOINT.json"),
            sha256=receipt["checkpoint_sha256"],
            support_policy="stored",
        )
        with FieldSource(desc, receipt["geometry"]) as stored:
            if not stored.read([0, 0, 0], shape)[1].all():
                raise ValueError("global residual needs a fully stored field")
        outcome = errors(values, valid, reference, expected, matrix, rhs, free, scale)
        checks = numerical_checks(outcome, mode)
        outcome.update(criterion=checks, pass_numerical=all(checks.values()))
        if annotations:
            outcome["physical"] = surface_errors(values, valid, meta, annotations)
        return outcome

    for sweeps in args.schwarz_sweeps:
        run = out / f"schwarz-{sweeps}"
        freeze_inputs(source, run)
        result, seconds = run_field(
            run,
            dict(
                settings,
                field_chunk=args.block,
                field_halo=args.halo,
                field_coarse_factor=args.coarse_factor,
                sweeps=sweeps,
            ),
        )
        anchor = read_json(run / "field/CHECKPOINT.json")["identity"]["source_identity"]["field_prior"]["anchor"]
        if reference is None:
            reference, free, scale = solve_reference(matrix, rhs, tuple(shape), anchor)
            reference_residual = (
                float(np.linalg.norm((matrix @ reference.ravel() - rhs)[free]) / scale) if scale else None
            )
        elif anchor != first_anchor:
            raise ValueError("Schwarz gauge changed with sweep budget")
        first_anchor = anchor
        comparison[run.name] = dict(
            seconds=seconds, sweeps=sweeps, scope="all", rows=result["fibre_constraint_rows"], **score(run)
        )
    plan = out / "plan"
    tiles, local = [], []
    for i, (start, end) in enumerate(((0, split), (split, shape[2]))):
        clo, chi = np.array([0, 0, start]), np.r_[shape[:2], end]
        lo = np.maximum(0, clo - [0, 0, args.overlap])
        hi = np.minimum(shape, chi + [0, 0, args.overlap])
        tile = dict(
            id=f"000-000-{i:03}",
            key=[0, 0, i],
            core_lo=clo.tolist(),
            core_hi=(chi - 1).tolist(),
            nodes_lo=lo.tolist(),
            nodes_hi=(hi - 1).tolist(),
            supported=True,
        )
        run = plan / "tiles" / tile["id"]
        crop_inputs(source, run, lo, hi)
        result, seconds = run_field(run, dict(settings, field_scope="supported"))
        tiles.append(tile)
        local.append(dict(tile=tile["id"], rows=result["fibre_constraint_rows"], seconds=seconds))
    grid = dict(
        shape_zyx=shape.tolist(),
        ratio=1,
        voxel_lo_zyx=meta["roi_lo_zyx"],
        origin_zyx_um=meta["origin_xyz"][::-1],
        spacing_um=pitch,
    )
    write_json(plan / "TILES.json", dict(schema=scroll.PLAN_SCHEMA, grid=grid, overlap_nodes=args.overlap, tiles=tiles))
    merged = out / "tiles-merged"
    started = time.perf_counter()
    result = scroll.merge(argparse.Namespace(plan=plan, output=merged, workers=1, allow_missing=False, join="overlap"))
    join_seconds = time.perf_counter() - started
    comparison["tiles"] = dict(
        local=local,
        join_seconds=join_seconds,
        seconds=sum(t["seconds"] for t in local) + join_seconds,
        sweeps_per_tile=1,
        seam_p95=result["worst_seam_p95_abs_dW"],
        **score(merged),
    )
    summary = dict(
        source=meta["source"],
        frame=meta["frame"],
        maps_sha256=meta["tiles_sha256"],
        fibres=read_json(source / "FIBRES.json"),
        roi_zyx=[meta["roi_lo_zyx"], meta["roi_hi_zyx"]],
        code=sources(args.cli_source_archive),
        input_hashes={name: digest(source / name) for name in ["PREPARED.json", "FIBRES.json", "fibres/fibres.sqlite"]},
        criteria=dict(
            mode=mode,
            required=require is not None,
            min_observation_coverage=MIN_COVERAGE,
            max_global_residual=MAX_RELATIVE_RESIDUAL,
            **(
                {"max_aligned_p95_turns": MAX_FIELD_ERROR_TURNS}
                if mode == "shape"
                else {"max_raw_error_turns": MAX_FIELD_ERROR_TURNS, "max_abs_pin_error_turns": MAX_FIELD_ERROR_TURNS}
            ),
        ),
        residual=(
            "Free rows over the fixed-eliminated RHS norm. Shape shifts all stored values to the reference pin. "
            "Absolute uses the stored free values and the prescribed pin."
        ),
        shape_zyx=shape.tolist(),
        spacing_um=pitch,
        shape_gauge="subtract one median on common observations",
        anchor=first_anchor,
        full_pair_rows=pairs,
        prior_seconds=prior_time,
        prior_pitch_um=pitch * 4,
        reference_relative_residual=reference_residual,
        reference_rtol=1e-11,
        schwarz_block=args.block,
        schwarz_halo=args.halo,
        schwarz_coarse_factor=args.coarse_factor,
        tile_overlap_per_side=args.overlap,
        local_rtol=args.rtol,
        local_maxiter=args.maxiter,
        fibre_weight=args.fibre_weight,
        numpy=np.__version__,
        torch=torch.__version__,
        scipy=scipy.__version__,
        comparison=comparison,
        annotations_sha256=digest(args.annotations) if args.annotations else None,
        surface_provenance=annotations["provenance"] if annotations else None,
    )
    write_json(out / "comparison.json", summary)
    print(json.dumps(summary, indent=2))
    return int(require is not None and not all(route["pass_numerical"] for route in comparison.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cli-source-archive",
        type=Path,
        help="GitHub CLI source ZIP; verify field/merge code and capture its revision",
    )
    parser.add_argument(
        "--annotations", type=Path, help="Independent winding-surface-points-v1 JSON, see surface_errors"
    )
    parser.add_argument("--schwarz-sweeps", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--block", type=int, default=16)
    parser.add_argument("--halo", type=int, default=2)
    parser.add_argument("--coarse-factor", type=int, default=4)
    parser.add_argument("--overlap", type=int, default=6)
    parser.add_argument("--fibre-weight", type=float, default=1)
    parser.add_argument("--rtol", type=float, default=1e-7)
    parser.add_argument("--maxiter", type=int, default=12000)
    add_acceptance_argument(parser)
    raise SystemExit(main(parser.parse_args()))
