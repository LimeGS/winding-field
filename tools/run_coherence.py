#!/usr/bin/env python3
"""Run approved coherence features on synthetic truth or hash-bound real data.

synthetic: all five stages, analytic truth/negative controls.
global: balanced split and full-domain continuous/consensus ablations on fixed cache.
local: native geometry/separation and unsigned arrival, bounded observation crop.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
sys.path.insert(0, str(BASE / "benchmarks" / "winding"))
import metrics as benchmark

from anisotropic_reference import exterior_seeds, solve_arrival
from coherence_pipeline import compile_fibres, compile_separation, match_trace
from dataset_config import artifact_path as artifact
from dataset_config import (
    field_accuracy_options,
    load_dataset,
    mode_constraints,
    native_to_world,
    observation_recipe,
    record_field_accuracy,
    validate_afv,
)
from evaluation_split import build_fibre_split, validate_fibre_split, write_fibre_fit
from field_certification import certify_outputs, configured_plan
from field_constraints import QuadraticConstraints, combine_constraints, solve_with_relations
from field_topology import build_transversal_inventory, geometry_charts
from paris_data import (
    black_mask,
    black_value,
    exterior_faces,
    load_paris_box,
    sample_source,
    sample_surface_probability,
    save_field,
)
from patch_check import sha256
from winding_surface_observations import (
    WINDING_MODEL_CONSTRAINTS,
    annotate_fibre_breaks,
    compile_winding_model_constraints,
    load_synchronized_tiles,
)


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def source_hashes():
    return {
        name: sha256(BASE / "src" / name)
        for name in (
            "coherence_pipeline.py",
            "field_constraints.py",
            "field_solver.py",
            "evaluation_split.py",
            "dataset_config.py",
            "paris_data.py",
            "common.py",
            "physical_grid.py",
            "winding_surface_observations.py",
        )
    }


def _winding_phase_allowed(dataset, base):
    if not dataset.get("cache") and dataset.get("prediction", {}).get("normal_encoding") == "winding_phase":
        return set(base) | set(WINDING_MODEL_CONSTRAINTS)
    return set(base)


def _winding_phase_setup(dataset, origin, spacing, shape, fibres, parameters, *, step):
    if dataset.get("cache") or dataset.get("prediction", {}).get("normal_encoding") != "winding_phase":
        return fibres, None, None, None
    tiles, signs, load_meta = load_synchronized_tiles(dataset, origin, spacing, shape)
    annotated, cut_audit = annotate_fibre_breaks(
        fibres,
        tiles,
        afv_cut_phase_turns=parameters.get("afv_cut_phase_turns", 0.45),
        afv_cut_min_cosine=parameters.get("afv_cut_min_cosine", 0.25),
    )
    model_stencil, model_quad, model_audit = compile_winding_model_constraints(
        tiles,
        signs,
        origin,
        spacing,
        shape,
        sheet_step=step,
        phase_pair_weight=parameters.get("phase_pair_weight", 0.0),
        max_phase_span_turns=parameters.get("max_phase_span_turns", 5.5),
        embedding_pair_weight=parameters.get("embedding_pair_weight", 0.0),
        embedding_min_cosine=parameters.get("embedding_min_cosine", 0.85),
    )
    extra_audit = dict(
        afv_breaks=cut_audit,
        winding_model_constraints=model_audit,
        tile_sync=load_meta["sync"],
    )
    return annotated, model_stencil, model_quad, extra_audit


def finish(out, result):
    write(out / "RESULTS.json", result)
    write(out / "MANIFEST.json", {str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob("*")) if p.is_file()})
    return result


def validate_cached_reference(path, plan, shape):
    metadata_path = Path(str(path) + ".json")
    m = json.loads(metadata_path.read_text())
    if (
        sha256(path) != plan["baseline_sha256"]
        or sha256(metadata_path) != plan["baseline_metadata_sha256"]
        or m["step"] != plan["calibration_step"]
        or list(shape) != m["shape_zyx"]
        or m["field_sha256"] != plan["baseline_sha256"]
        or not m["solver"]["converged"]
    ):
        raise ValueError("reference bytes, calibration or grid differs from frozen cache provenance")
    origin = np.asarray(m["origin_xyz"], float)
    h = np.asarray(m["spacing_xyz"], float)
    if origin.shape != (3,) or h.shape != (3,) or not np.isfinite([origin, h]).all() or (h <= 0).any():
        raise ValueError("invalid reference coordinate metadata")
    return m


def nodal_control(a, b, origin, h, shape, weight):
    indices = np.rint((np.stack([a, b], axis=1) - origin) / h).astype(int)[:, :, ::-1]
    pairs = np.ravel_multi_index(indices.reshape(-1, 3).T, shape).reshape(-1, 2)
    n = len(pairs)
    rows = np.repeat(np.arange(n), 2)
    matrix = coo_matrix((np.tile([1.0, -1.0], n), (rows, pairs.ravel())), shape=(n, int(np.prod(shape))))
    return QuadraticConstraints(matrix, weight)


def run_gradient_cases(
    out,
    target,
    weights,
    meta,
    fibres,
    device="cpu",
    fixed=None,
    relations=(),
    stages=None,
    chart_volume=None,
    parameters=None,
    extra_constraints=None,
    extra_audit=None,
):
    parameters = parameters or {}
    accuracy = field_accuracy_options(parameters, meta["step"])
    fibres = list(fibres) if chart_volume is not None else fibres
    pair, consensus, audit = compile_fibres(
        fibres,
        meta["origin_xyz"],
        meta["spacing_xyz"],
        weights.shape,
        voxel_mm=meta["voxel_um"] / 1000,
        pitch_mm=parameters.get("pitch_mm", 0.15),
        pair_weight=parameters.get("pair_weight", 0.1),
    )
    a, b = audit.pop("a_xyz"), audit.pop("b_xyz")
    np.savez_compressed(out / "constraint_points.npz", a_xyz=a, b_xyz=b)
    nodal = nodal_control(
        a,
        b,
        np.array(meta["origin_xyz"]),
        np.array(meta["spacing_xyz"]),
        weights.shape,
        parameters.get("pair_weight", 0.1),
    )
    consensus, normalization = match_trace(consensus, nodal.trace)
    charted_available = True
    if chart_volume is not None:
        try:
            charted_pair, charted_consensus, charted = compile_fibres(
                fibres,
                meta["origin_xyz"],
                meta["spacing_xyz"],
                weights.shape,
                voxel_mm=meta["voxel_um"] / 1000,
                pitch_mm=parameters.get("pitch_mm", 0.15),
                pair_weight=parameters.get("pair_weight", 0.1),
                chart_volume=chart_volume,
            )
            charted.pop("a_xyz")
            charted.pop("b_xyz")
            consensus, normalization = match_trace(charted_consensus, charted_pair.trace)
            audit["charted_observations"] = charted
        except ValueError as exc:
            if str(exc) != "no usable fibre observations":
                raise
            charted_available = False
            audit["charted_status"] = "UNAVAILABLE_NO_UNAMBIGUOUS_STENCILS"
    if "trace_target" in parameters:
        pair, pair_norm = match_trace(pair, parameters["trace_target"])
        consensus, consensus_norm = match_trace(consensus, parameters["trace_target"])
        nodal, nodal_norm = match_trace(nodal, parameters["trace_target"])
        audit["common_trace_matching"] = dict(pair=pair_norm, consensus=consensus_norm, nodal=nodal_norm)
    if extra_constraints is not None:
        extra_constraints.save(out / "winding_model_constraints.npz")
    if extra_audit:
        audit.update(extra_audit)
    write(
        out / "constraint-audit.json",
        dict(
            audit,
            afv_sha256=meta.get("afv_sha256"),
            split_assignment_sha256=meta.get("split_assignment_sha256"),
            production=meta.get("production"),
            normalization=normalization,
            pair_digest=pair.digest,
            consensus_digest=consensus.digest,
        ),
    )
    fit_audit_hash = sha256(out / "constraint-audit.json")
    pair.save(out / "pairs.npz")
    consensus.save(out / "consensus.npz")
    for name, c in (("pairs", pair), ("consensus", consensus)):
        write(
            Path(str(out / (name + ".npz")) + ".json"),
            dict(
                frame=meta["frame"],
                voxel_um=meta["voxel_um"],
                origin_xyz=meta["origin_xyz"],
                spacing_xyz=meta["spacing_xyz"],
                shape_zyx=list(weights.shape),
                step=meta["step"],
                constraint_digest=c.digest,
                file_sha256=sha256(out / (name + ".npz")),
            ),
        )
    compiled_separation = (
        compile_separation(relations, meta["origin_xyz"], meta["spacing_xyz"], weights.shape, meta["step"], weight=3)
        if relations
        else None
    )
    cases = {}
    fields = {}
    settings = [
        ("B1", nodal, None, None),
        ("B2", pair, None, None),
        ("B3", consensus, None, None),
        ("B3-R", consensus, 0.5 * meta["step"], None),
        ("B4", consensus, 0.5 * meta["step"], compiled_separation),
    ]
    for name, c, robust, separation in settings:
        if stages is not None and name not in stages:
            continue
        if not charted_available and name in ("B3", "B3-R"):
            cases[name] = dict(converged=False, status="UNAVAILABLE_NO_UNAMBIGUOUS_STENCILS")
            continue
        if not charted_available and name == "B4":
            c = None
            robust = None  # Separation-only diagnostic; never reuse uncharted consensus silently.
        if extra_constraints is not None and name in ("B2", "B3", "B3-R", "B4"):
            c = combine_constraints([c, extra_constraints])
        started = time.time()
        print(
            "SOLVE",
            name,
            "rows",
            c.matrix.shape[0] if c is not None else 0,
            "trace",
            c.trace if c is not None else 0,
            flush=True,
        )
        field, info = solve_with_relations(
            target,
            weights,
            meta["spacing_xyz"],
            constraints=c,
            separation=separation,
            robust_delta=robust,
            outer_iterations=100 if robust is not None else 20,
            fixed=fixed,
            device=device,
            rtol=parameters.get("rtol", 1e-5 if robust is not None else 0.001),
            maxiter=parameters.get("maxiter", 4000),
            **accuracy,
        )
        record_field_accuracy(info, parameters, meta["step"])
        # Per-sample weights may be large: saved as arrays, not millions of JSON floats.
        factors = np.asarray(info.pop("robust_factors"), np.float32)
        np.save(out / (name + "-robust-factors.npy"), factors)
        info.update(
            constraint_digest=c.digest if c is not None else None,
            separation_digest=separation.digest if separation is not None else None,
        )
        write(out / (name + "-solver.json"), info)
        cases[name] = dict(
            info,
            wall_s=time.time() - started,
            geometry_relations=len(relations),
            field_status="computed" if info["converged"] else "failed",
        )
        fields[name] = field
        if info["converged"]:
            save_field(
                out / (name + ".npy"),
                field,
                dict(
                    meta,
                    backend="signed_gradient_coherence",
                    stage=name,
                    fibre_fit=dict(
                        audit="constraint-audit.json",
                        sha256=fit_audit_hash,
                        ids_key="pair_fibre_ids" if name in ("B1", "B2") else "fibre_ids",
                    )
                    if meta.get("afv_sha256") and chart_volume is None
                    else None,
                    constraint_pairs=c.matrix.shape[0] if c is not None and name in ("B1", "B2") else None,
                    constraint_observations=c.matrix.shape[0] if c is not None else 0,
                    constraint_digest=c.digest if c is not None else None,
                    constraint_trace=c.trace if c is not None else 0,
                    relation_authority="prediction_hypothesis" if relations else "none",
                ),
                info,
                meta["step"],
            )
        else:
            np.save(out / (name + "-FAILED.npy"), field)
        print("RESULT", name, info["converged"], info.get("relative_residual"), flush=True)
    return fields, cases


def synthetic_run(out):
    out = Path(out)
    out.mkdir(exist_ok=False)
    shape = (5, 7, 9)
    *_, x = np.indices(shape)
    target = np.zeros((*shape, 3), np.float32)
    target[..., 0] = 1
    weights = np.ones(shape, np.float32)
    fibres = [dict(fibre_id=i, points_xyz=np.array([[i, 0.2, 2.0], [i, 5.8, 2.0]])) for i in (1, 3, 5, 7)]
    meta = dict(
        frame="synthetic_parallel_sheets",
        origin_xyz=[0, 0, 0],
        spacing_xyz=[1, 1, 1],
        voxel_um=1000,
        step=1,
        shape_zyx=list(shape),
    )
    relations = [
        dict(
            a_xyz=[1, 3, 2],
            b_xyz=[2, 3, 2],
            min_difference_sheets=0.8,
            authority="controlled_synthetic_truth",
            order_authority="controlled_synthetic_truth",
        )
    ]
    fields, cases = run_gradient_cases(out, target, weights, meta, fibres, relations=relations)
    n = np.zeros_like(target)
    n[..., 0] = 1
    seeds = np.zeros(shape, bool)
    seeds[:, :, 0] = True
    arrival, info = solve_arrival(n, [1] * 3, seeds, c_parallel=0.002, c_perp=1, maxiter=100)
    np.save(out / "B5.npy", arrival)
    cases["B5"] = info
    truth = x.astype(float)
    measured = {k: float(np.max(abs(f - truth))) for k, f in fields.items()}
    measured["B5"] = float(np.max(abs(arrival - truth)))
    separation = all(abs(f[2, 3, 2] - f[2, 3, 1]) > 0.79 for f in fields.values())
    collapse = abs(np.zeros(shape)[2, 3, 2] - np.zeros(shape)[2, 3, 1]) < 0.79
    return finish(
        out,
        dict(
            cases=cases,
            synthetic_max_errors=measured,
            synthetic_separation_control=separation,
            synthetic_collapse_control_rejected=bool(collapse),
            authority="controlled_synthetic_truth_not_real_scroll_validation",
        ),
    )


def afv_records(dataset):
    from common import arclength

    return [
        dict(
            fibre_id=fid,
            length_mm=float(arclength(native_to_world(p, dataset["afv"]), dataset["voxel_um"] / 1000)[-1]),
            source_lineage=sorted(benchmark.lineage(annotation)),
        )
        for fid, p, annotation in benchmark.iter_fibres(dataset["afv"]["path"])
    ]


def real_fibres(db, train, transform, lo=None, hi=None):
    for fid, p, annotation in benchmark.iter_fibres(db):
        if train is not None and fid not in train:
            continue
        p = native_to_world(p, transform)
        if lo is not None and not ((p.max(0) >= lo).all() and (p.min(0) <= hi).all()):
            continue
        # Unprovided break/cut annotations are not invented. Geometry policy remains declared.
        yield dict(fibre_id=fid, points_xyz=p)


def make_split(dataset, out):
    db = dataset["afv"]["path"]
    supplied = artifact(dataset, "split")
    if supplied is not None:
        manifest = json.loads(supplied.read_text())
        validate_fibre_split(manifest, sha256(db))
    elif "calibration_ids" in dataset.get("context", {}):
        context = dataset["context"]
        manifest = build_fibre_split(
            afv_records(dataset), context["calibration_ids"], seed=context.get("split_seed", 0)
        )
        manifest["afv_sha256"] = sha256(db)
    else:
        return None
    write(out / "split.json", manifest)
    return manifest


def score_fields(dataset, out, fields):
    case = artifact(dataset, "evaluation_case")
    if case is None:
        return {name: dict(status="NOT_EVALUATED", reason="no evaluation case supplied") for name in fields}
    import evaluate as evaluator

    producer_path = out / "receipt.json"
    producer = json.loads(producer_path.read_text()) if producer_path.is_file() else {}
    result = {}
    for name in fields:
        path = out / (name + ".npy")
        if not path.is_file():
            result[name] = dict(status="NOT_EVALUATED", reason="candidate was not published")
            continue
        metadata_path = Path(str(path) + ".json")
        metadata = json.loads(metadata_path.read_text())
        emitted = producer.get("artifacts", {}).get(name)
        if emitted is not None and (
            sha256(path) != emitted["field_sha256"] or sha256(metadata_path) != emitted["metadata_sha256"]
        ):
            raise ValueError("candidate differs from producer receipt")
        destination = out / (name + "-evaluation")
        command = [
            "--case",
            str(case),
            "--field",
            str(path),
            "--metadata",
            str(metadata_path),
            "--output",
            str(destination),
        ]
        if metadata.get("support") is not None:
            if not isinstance(metadata["support"], str):
                raise ValueError("producer support must name a mask artifact")
            support = path.parent / metadata["support"]
            expected = metadata.get("support_sha256", producer.get("support_sha256"))
            if producer.get("support_sha256") is not None and expected != producer["support_sha256"]:
                raise ValueError("support binding differs from producer receipt")
            command += ["--support", str(support)]
            if expected is not None:
                command += ["--support-sha256", expected]
        if evaluator.main(command) != 0:
            error = (
                json.loads((destination / "ERROR.json").read_text()) if (destination / "ERROR.json").is_file() else {}
            )
            raise ValueError(f"candidate evaluation failed: {error.get('message', destination)}")
        result[name] = json.loads((destination / "SUMMARY.json").read_text())
    return result


def observations(dataset):
    grid = dataset["grid"]
    lo, h = np.array(grid["origin_xyz"]), np.array(grid["spacing_xyz"])
    shape = tuple(grid["shape_zyx"])
    hi = lo + h * np.array(shape[::-1])
    cache = dataset.get("cache")
    if cache:
        for name in ("target", "weights", "fixed", "metadata"):
            if sha256(cache[name]["path"]) != cache[name]["sha256"]:
                raise ValueError(f"cached input changed: {name}")
        m = json.loads(Path(cache["metadata"]["path"]).read_text())
        declared = observation_recipe(dataset)
        bound = m.get("observation_config", {})
        for group, entries in declared.items():
            if not isinstance(bound.get(group), dict) or any(
                bound[group].get(name) != value for name, value in entries.items()
            ):
                raise ValueError(
                    "cache observation provenance does not match declared inputs; use a bound cache or cache-only configuration"
                )
        expected = dict(grid, frame=dataset["frame"], voxel_um=dataset["voxel_um"], step=dataset["sheet_step"])
        if any(m.get(k) != v for k, v in expected.items()):
            raise ValueError("cache frame/grid/calibration differs from dataset")
        target, weights, fixed = [
            np.load(cache[k]["path"], mmap_mode="r", allow_pickle=False) for k in ("target", "weights", "fixed")
        ]
        if target.shape != (*shape, 3) or weights.shape != shape or fixed.shape != shape:
            raise ValueError("cache array/grid mismatch")
    else:
        target, weights, _, m = load_paris_box(lo, hi, spacing=h, dataset=dataset, shape_zyx=shape)
        fixed = np.full(shape, np.nan, np.float32)
    if not cache or "exterior_faces" in dataset.get("context", {}):
        declared = exterior_faces(dataset)
        reads = []
        interior = [slice(None)] * 3
        has_black = False
        if declared:
            if "ct" not in dataset.get("sources", {}):
                raise ValueError("declared exterior faces require a CT source to verify the fixed mask")
            background = black_value(dataset)
        for axis, side in declared:
            index = 0 if side == 0 else shape[axis] - 1
            face = [slice(None)] * 3
            face[axis] = slice(index, index + 1)
            face = tuple(face)
            start = [0, 0, 0]
            start[axis] = index
            ct = sample_source(dataset, "ct", lo, h, fixed[face].shape, order=0, receipts=reads, start_zyx=start)
            black = black_mask(ct, background)
            has_black |= bool(black.any())
            if cache:
                if not np.all(np.where(black, fixed[face] == 0, np.isnan(fixed[face]))):
                    raise ValueError("cached fixed values differ from declared exterior CT anchors")
            else:
                fixed[face] = np.where(black, 0.0, np.nan)
            # After checking each declared face, exclude it from the remaining volume.
            previous = interior[axis]
            interior[axis] = slice(1, previous.stop) if side == 0 else slice(previous.start, -1)
        if cache and any(not np.isnan(plane).all() for plane in fixed[tuple(interior)]):
            raise ValueError("cached fixed values outside declared exterior faces")
        if declared:
            if not has_black:
                raise ValueError("declared exterior faces have no black CT anchors")
            m.update(
                anchor_source_receipts=reads,
                black_value=background,
                exterior_authority=dataset["context"]["exterior_authority"],
                exterior_faces=dataset["context"]["exterior_faces"],
            )
        else:
            m.pop("black_value", None)
            m.update(
                exterior_authority="none; numerical node-zero gauge only", exterior_faces=[], anchor_source_receipts=[]
            )
    m = dict(
        m,
        step=dataset["sheet_step"],
        calibration=dataset["calibration"],
        dataset_config_sha256=dataset["config_sha256"],
    )
    return target, weights, fixed, m


def global_run(dataset, out, device, production=False, stages=None):
    controls = mode_constraints(
        dataset,
        _winding_phase_allowed(dataset, {"pair_weight", "pitch_mm", "trace_target"}),
        "global coherence",
    )
    out.mkdir(exist_ok=False)
    afv_identity = validate_afv(dataset)
    target, weights, fixed, m = observations(dataset)
    split = make_split(dataset, out)
    train = None if split is None or production else {r["fibre_id"] for r in split["fibres"] if r["split"] == "train"}
    afv_hash = afv_identity["sha256"]
    write(out / "inputs.json", dict(dataset=dataset, afv=afv_identity, source_sha256=source_hashes()))
    m.update(
        afv_sha256=afv_hash,
        split_manifest_sha256=sha256(out / "split.json") if split is not None else None,
        production=train is None,
        split_assignment_sha256=split["manifest_sha256"] if split is not None else None,
    )
    params = {**controls, **dataset.get("solver", {})}
    fibres, _, model_quad, extra_audit = _winding_phase_setup(
        dataset,
        m["origin_xyz"],
        m["spacing_xyz"],
        weights.shape,
        real_fibres(dataset["afv"]["path"], train, dataset["afv"]),
        params,
        step=m["step"],
    )
    fields, cases = run_gradient_cases(
        out,
        target,
        weights,
        m,
        fibres,
        device,
        fixed,
        stages=stages or ["B2"],
        parameters=params,
        extra_constraints=model_quad,
        extra_audit=extra_audit,
    )
    scores = score_fields(dataset, out, fields)
    return finish(
        out,
        dict(
            cases=cases,
            scores=scores,
            production=train is None,
            split_sha256=sha256(out / "split.json") if split is not None else None,
            limitation="Global stages1-3; native transversal geometry and unsigned arrival are exercised separately in the local run.",
        ),
    )


def continuous_pilot_run(dataset, out, device):
    from coarse_reference import load_external_reference, run_pilot_arrays

    controls = mode_constraints(
        dataset,
        _winding_phase_allowed(dataset, {"pair_weight", "pitch_mm", "trace_target"}),
        "continuous pilot",
    )
    out.mkdir(exist_ok=False)
    validate_afv(dataset)
    split = make_split(dataset, out)
    reference_path = artifact(dataset, "reference_field")
    if reference_path is None:
        raise ValueError("continuous-pilot requires artifacts.reference_field")
    reference_metadata = artifact(dataset, "reference_metadata") or Path(str(reference_path) + ".json")
    grid = dataset["grid"]
    lo, h = np.array(grid["origin_xyz"]), np.array(grid["spacing_xyz"])
    hi = lo + h * np.array(grid["shape_zyx"][::-1])
    target, weights, _, m = load_paris_box(lo, hi, spacing=h, dataset=dataset, shape_zyx=grid["shape_zyx"])
    _, ref_meta, identity = load_external_reference(
        reference_path,
        reference_metadata,
        m["frame"],
        lo,
        h,
        np.array(weights.shape),
        dataset["sheet_step"],
        voxel_um=dataset["voxel_um"],
        exact_step="field_atol_turns" in dataset.get("solver", {}),
    )
    train = None if split is None else {r["fibre_id"] for r in split["fibres"] if r["split"] == "train"}
    fibres, _, model_quad, extra_audit = _winding_phase_setup(
        dataset,
        lo,
        h,
        weights.shape,
        real_fibres(dataset["afv"]["path"], train, dataset["afv"], lo, hi),
        controls,
        step=ref_meta["step"],
    )
    pair, _, audit = compile_fibres(
        fibres,
        lo,
        h,
        weights.shape,
        voxel_mm=dataset["voxel_um"] / 1000,
        pair_weight=controls.get("pair_weight", 3),
        pitch_mm=controls.get("pitch_mm", 0.15),
    )
    if "trace_target" in controls:
        pair, normalization = match_trace(pair, controls["trace_target"])
        audit["common_trace_matching"] = normalization
    if model_quad is not None:
        model_quad.save(out / "winding_model_constraints.npz")
        pair = combine_constraints([pair, model_quad])
    if extra_audit:
        audit.update(extra_audit)
    a, b = audit.pop("a_xyz"), audit.pop("b_xyz")
    np.savez_compressed(out / "physical_pairs.npz", a_xyz=a, b_xyz=b)
    pair.save(out / "continuous.npz")
    write(
        out / "audit.json",
        dict(
            audit,
            constraint_digest=pair.digest,
            reference=identity,
            afv_sha256=sha256(dataset["afv"]["path"]),
            split_sha256=sha256(out / "split.json") if split is not None else None,
        ),
    )
    m.update(
        afv_sha256=sha256(dataset["afv"]["path"]),
        continuous_audit_sha256=sha256(out / "audit.json"),
        step=ref_meta["step"],
    )
    results = out / "pilot"
    results.mkdir()
    m["fibre_fit"] = write_fibre_fit(
        results / "fit.json",
        m["afv_sha256"],
        split["manifest_sha256"] if split else None,
        audit["pair_fibre_ids"],
        parents=[(ref_meta, reference_metadata)],
    )
    _, _, _, receipt = run_pilot_arrays(
        target,
        weights,
        h,
        origin_xyz=lo,
        halo=dataset.get("context", {}).get("halo", 16),
        sweeps=dataset.get("context", {}).get("sweeps", 4),
        sheet_step=ref_meta["step"],
        device=device,
        rtol=dataset.get("solver", {}).get("rtol", 1e-5),
        maxiter=dataset.get("solver", {}).get("maxiter", 4000),
        output=results,
        metadata=m,
        external_reference=reference_path,
        external_metadata=reference_metadata,
        constraints=pair,
        field_atol_turns=dataset.get("solver", {}).get("field_atol_turns"),
    )
    passed = receipt["status"] == "PASS"
    names = ("assembled", "monolithic") if passed else ("monolithic",)
    scores = score_fields(dataset, results, names) if "monolithic" in receipt["artifacts"] else {}
    return finish(
        out,
        dict(
            cases={
                "continuous_pilot": dict(
                    converged=passed,
                    status=receipt["status"],
                    comparison_passed=receipt.get("comparison_passed", False),
                    global_converged=receipt.get("global_converged", False),
                    global_residual_converged=receipt.get("global_residual_converged", False),
                    global_relative_residual=receipt["passes"][-1]["global_relative_residual"]
                    if receipt["passes"]
                    else None,
                )
            },
            scores=scores,
            scope="configured pilot, continuous rows and verified global reference",
        ),
    )


def arrival_observations(dataset, origin, spacing, target, ct, step):
    """Build the same physical domain and metric for both B5 entry points."""
    norms = np.linalg.norm(target, axis=-1)
    if "surface" in dataset.get("sources", {}):
        material = (
            sample_source(dataset, "surface", origin, spacing, norms.shape, order=0)
            > dataset["prediction"]["surface_threshold"]
        )
    else:
        material = (
            sample_surface_probability(dataset, origin, spacing, norms.shape)
            > dataset["prediction"]["surface_threshold"]
        )
    black = black_mask(ct, black_value(dataset))
    contradictory = black & material
    air = black & ~material
    support = ((norms > 1e-6) & ~contradictory) | air
    directors = np.divide(target, norms[..., None], out=np.zeros_like(target), where=norms[..., None] > 1e-6)
    directors[(norms <= 1e-6) & air] = [1, 0, 0]  # Air has isotropic cost.
    parallel = dataset.get("context", {}).get("air_sheets_per_mm", 0.1 / 45) * dataset["voxel_um"] / 1000 * step
    perpendicular = np.where(air, parallel, np.maximum(norms, parallel))
    return material, air, contradictory, support, directors, parallel, perpendicular


def arrival_boundary_run(dataset, out, device=None):
    """Arrival on the declared grid using explicit fixed/CT evidence."""
    mode_constraints(dataset, set(), "arrival-boundary")
    if "field_atol_turns" in dataset.get("solver", {}):
        raise ValueError("field_atol_turns is unsupported for pure arrival-boundary; use context.arrival_tolerance")
    if "rtol" in dataset.get("solver", {}):
        raise ValueError("CG rtol is unsupported for arrival-boundary; use context.arrival_tolerance")
    if (device or dataset.get("solver", {}).get("device", "cpu")) != "cpu":
        raise ValueError("arrival-boundary currently supports only the CPU backend")
    out.mkdir(exist_ok=False)
    target, _weights, fixed, m = observations(dataset)
    g = np.asarray(target)
    origin, h = np.array(m["origin_xyz"]), np.array(m["spacing_xyz"])
    ct = sample_source(dataset, "ct", origin, h, g.shape[:3], order=0)
    material, air, contradictory, valid, n, cp, cn = arrival_observations(dataset, origin, h, g, ct, m["step"])
    verified = np.isfinite(fixed)
    boundary = np.zeros(verified.shape, bool)
    for axis, side in exterior_faces(dataset):
        index = [slice(None)] * 3
        index[axis] = side
        boundary[tuple(index)] = True
    verified &= boundary
    seeds = exterior_seeds(material, air, verified_exterior=verified)
    field, info = solve_arrival(
        n,
        h,
        seeds,
        support=valid,
        c_parallel=cp,
        c_perp=cn,
        maxiter=dataset.get("solver", {}).get("maxiter", 500),
        tolerance=dataset.get("context", {}).get("arrival_tolerance", 1e-4),
    )
    np.save(out / "arrival.npy", field)
    np.save(out / "support.npy", np.isfinite(field))
    np.save(out / "seeds.npy", seeds)
    info.update(
        origin_xyz=origin.tolist(),
        spacing_xyz=h.tolist(),
        shape_zyx=list(field.shape),
        step=m["step"],
        seed_authority="explicitly declared exterior faces AND fixed anchors AND observed black CT",
        seed_mask_sha256=sha256(out / "seeds.npy"),
        dataset_config_sha256=dataset["config_sha256"],
        black_value=black_value(dataset),
        contradictory_material_black_ct_nodes=int(contradictory.sum()),
        scope="bounded exterior-boundary probe, not a whole-scroll winding field",
    )
    return finish(out, dict(cases={"B5": info}))


def local_run(dataset, out, device):
    """Geometry/separation and bounded arrival on the configured physical grid."""
    controls = mode_constraints(
        dataset,
        _winding_phase_allowed(dataset, {"pair_weight", "pitch_mm", "trace_target"}),
        "local coherence",
    )
    out.mkdir(exist_ok=False)
    validate_afv(dataset)
    split = make_split(dataset, out)
    grid = dataset["grid"]
    lo, h = np.array(grid["origin_xyz"]), np.array(grid["spacing_xyz"])
    hi = lo + h * np.array(grid["shape_zyx"][::-1])
    target, weights, _pairs, m = load_paris_box(lo, hi, spacing=h, dataset=dataset, shape_zyx=grid["shape_zyx"])
    m["step"] = dataset["sheet_step"]
    p = sample_surface_probability(dataset, lo, h, weights.shape)
    ct = sample_source(dataset, "ct", lo, h, weights.shape, order=0)
    norms = np.linalg.norm(target, axis=-1)
    directors = np.divide(target, norms[..., None], out=np.zeros_like(target), where=norms[..., None] > 1e-6)
    directors[norms < 1e-6] = [1, 0, 0]
    from coarse_reference import load_external_reference, sample_reference

    path = artifact(dataset, "reference_field")
    if path is None:
        raise ValueError("local mode requires artifacts.reference_field")
    reference_metadata = artifact(dataset, "reference_metadata") or Path(str(path) + ".json")
    certified = "field_atol_turns" in dataset.get("solver", {})
    source, reference_meta, reference_identity = load_external_reference(
        path,
        reference_metadata,
        m["frame"],
        lo,
        h,
        np.array(weights.shape),
        m["step"],
        voxel_um=dataset["voxel_um"],
        exact_step=certified,
    )
    reference_dtype = np.float64 if certified else np.float32
    reference = sample_reference(source, reference_meta, lo, h, weights.shape, dtype=reference_dtype)
    write(out / "reference.json", reference_identity)
    fixed = np.full(weights.shape, np.nan, reference_dtype)
    for axis in range(3):
        for side in (0, -1):
            ix = [slice(None)] * 3
            ix[axis] = side
            fixed[tuple(ix)] = reference[tuple(ix)]
    default_source_spacing = (
        dataset["sources"]["surface"]["spacing_xyz"]
        if "surface" in dataset["sources"]
        else m["winding_observations"]["source_spacing_xyz"]
    )
    inventory = build_transversal_inventory(
        p,
        directors,
        lo,
        h,
        dataset["voxel_um"] / 1000,
        reference,
        max_profiles=500,
        support=norms > 1e-6,
        profile_step_mm=dataset.get("context", {}).get(
            "profile_step_mm", min(default_source_spacing) * dataset["voxel_um"] / 1000
        ),
    )
    write(out / "topology.json", inventory)
    charts, chart_info = geometry_charts(p, directors, h * dataset["voxel_um"] / 1000, observed_support=norms > 1e-6)
    np.save(out / "charts.npy", charts)
    write(out / "charts.json", chart_info)
    train = None if split is None else {r["fibre_id"] for r in split["fibres"] if r["split"] == "train"}
    params = {**controls, **dataset.get("solver", {})}
    fibres, _, model_quad, extra_audit = _winding_phase_setup(
        dataset,
        lo,
        h,
        weights.shape,
        real_fibres(dataset["afv"]["path"], train, dataset["afv"], lo, hi),
        params,
        step=m["step"],
    )
    _fields, cases = run_gradient_cases(
        out,
        target,
        weights,
        m,
        fibres,
        device,
        fixed,
        inventory["relations"],
        chart_volume=charts,
        parameters=params,
        extra_constraints=model_quad,
        extra_audit=extra_audit,
    )
    # Bound metric-ray storage without changing the configured physical grid.
    crop = (slice(0, dataset.get("context", {}).get("arrival_max_nodes_per_axis", 32)),) * 3
    material, air, contradictory, valid, n, cp, costs = arrival_observations(
        dataset, lo, h, target[crop], ct[crop], m["step"]
    )
    verified = np.zeros_like(air)
    for axis, side in exterior_faces(dataset):
        if side == -1 and air.shape[axis] != weights.shape[axis]:
            continue  # A truncated leading crop does not retain the parent's maximum face.
        index = [slice(None)] * 3
        index[axis] = side
        verified[tuple(index)] = True
    verified &= np.isfinite(fixed[crop])
    seeds = exterior_seeds(material, air, verified_exterior=verified)
    if not seeds.any():
        cases["B5"] = dict(
            converged=False,
            status="UNAVAILABLE_NO_OBSERVED_EXTERIOR",
            known_nodes=0,
            contradictory_material_black_ct_nodes=int(contradictory.sum()),
        )
    else:
        arrival, info = solve_arrival(
            n,
            h,
            seeds,
            support=valid,
            c_parallel=cp,
            c_perp=costs,
            maxiter=dataset.get("solver", {}).get("maxiter", 500),
            tolerance=dataset.get("context", {}).get("arrival_tolerance", 1e-4),
        )
        if "field_atol_turns" in dataset.get("solver", {}):
            info["convergence_criterion"] = "arrival_residual"
        info["contradictory_material_black_ct_nodes"] = int(contradictory.sum())
        np.save(out / "B5.npy", arrival)
        np.save(out / "B5-seeds.npy", seeds)
        np.save(out / "B5-support.npy", np.isfinite(arrival))
        write(out / "B5-solver.json", info)
        cases["B5"] = dict(
            info,
            origin_xyz=lo.tolist(),
            spacing_xyz=h.tolist(),
            shape_zyx=list(arrival.shape),
            step=m["step"],
            black_value=black_value(dataset),
            seed_mask_sha256=sha256(out / "B5-seeds.npy"),
            seed_authority="declared parent exterior faces retained in this crop, fixed support and observed CT",
            scope="bounded_observation_crop_not_whole_reference",
        )
    inputs = dict(target=target, weights=weights, probability=p, ct=ct, directors=directors)
    for name, array in inputs.items():
        np.save(out / (name + "-input.npy"), array)
    return finish(
        out,
        dict(
            cases=cases,
            charts=chart_info,
            topology=dict(accepted=len(inventory["relations"]), ambiguous=inventory["ambiguous_profiles"]),
            limitation="Conservative prediction relations, not verified laminae; bounded arrival support is explicitly retained.",
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("synthetic", "global", "local", "arrival-boundary", "continuous-pilot"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, help="explicit dataset JSON; required for real-data modes")
    p.add_argument("--device", help="override configured solver device (otherwise CPU)")
    p.add_argument("--production", action="store_true")
    p.add_argument("--stages", nargs="+", choices=("B1", "B2", "B3", "B3-R", "B4"))
    p.add_argument("--certificate-plan", type=Path, help="independent requests for selected field outputs")
    p.add_argument("--certificate-output", type=Path, help="new directory for verified field bundles")
    a = p.parse_args()
    if (a.certificate_plan is None) != (a.certificate_output is None):
        p.error("provide both --certificate-plan and --certificate-output")
    if a.certificate_output is not None and (
        a.certificate_output.exists() or a.certificate_output.resolve().is_relative_to(a.output.resolve())
    ):
        p.error("certificate output must be a new directory outside the solver output")
    plan = a.certificate_plan
    destination = a.certificate_output
    configured = False
    if a.mode == "synthetic":
        result = synthetic_run(a.output)
    else:
        if a.config is None:
            p.error("real-data modes require --config; no dataset is selected implicitly")
        dataset = load_dataset(a.config)
        default_plan = configured_plan(dataset) if plan is None else None
        configured = default_plan is not None
        if configured:
            plan = default_plan
            destination = a.output.with_name(a.output.name + ".certificates")
        device = a.device or dataset.get("solver", {}).get("device", "cpu")
        if a.mode == "global":
            result = global_run(dataset, a.output, device, a.production, a.stages)
        elif a.mode == "arrival-boundary":
            result = arrival_boundary_run(dataset, a.output, device)
        elif a.mode == "continuous-pilot":
            result = continuous_pilot_run(dataset, a.output, device)
        else:
            result = local_run(dataset, a.output, device)
    print("DONE", json.dumps({k: v.get("converged") for k, v in result["cases"].items()}), flush=True)
    if plan is not None:
        if a.mode == "continuous-pilot":
            requested = ("pilot/assembled.npy", "pilot/monolithic.npy")
        elif a.mode == "arrival-boundary":
            requested = ("arrival.npy",)
        else:
            requested = tuple(f"{name}.npy" for name in result["cases"])
        digest = dataset["artifacts"]["certificate_plan"]["sha256"] if configured else None
        if not certify_outputs(
            a.output, plan, destination, required=requested if configured else (), plan_digest=digest
        ):
            return 2
    return 0 if all(case.get("converged") is True for case in result["cases"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
