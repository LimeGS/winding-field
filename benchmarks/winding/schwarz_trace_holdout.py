"""Refit Schwarz and tiles after holding out whole automatically extracted streamline IDs.

Usage requires the same core and CLI on PYTHONPATH as compare_schwarz_tiles.py.
The split is independent of coordinates, field values and coverage. Scores measure
within-trace constancy conditional on a single predicted map and registered ROI.
"""

import argparse
import hashlib
import io
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import compare_schwarz_tiles as routes
import numpy as np
from scipy.ndimage import map_coordinates


def selected_records(prepared, count, seed):
    receipt = routes.read_json(prepared / "FIBRES.json")
    path = prepared / "fibres/fibres.sqlite"
    if receipt.get("identity", {}).get("method") != "bounded-streamlines-v1" or receipt.get("spatial_index"):
        raise ValueError("expected an ordinary bounded-streamlines-v1 trace table")
    if routes.digest(path) != receipt["sha256"]:
        raise ValueError("trace database differs from its receipt")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        columns = [row[1] for row in db.execute("PRAGMA table_info(curves)")]
        if columns != ["id", "tile", "points"]:
            raise ValueError("expected streamline fragments identified by curves.id")
        records = db.execute("SELECT id,tile,points FROM curves ORDER BY id").fetchall()
    if len(records) != receipt["count"] or not 1 <= count < len(records):
        raise ValueError("need held-out and training traces and a matching trace count")
    ranked = sorted(records, key=lambda row: hashlib.sha256(f"{seed}:{row[0]}".encode()).digest())
    held_ids = {row[0] for row in ranked[:count]}
    train = [row for row in records if row[0] not in held_ids]

    def geometry_key(points):
        points = np.ascontiguousarray(points, dtype="<f8")
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("expected at least two finite physical XYZ vertices in each streamline")
        return min(hashlib.sha256(points.tobytes()).digest(), hashlib.sha256(points[::-1].tobytes()).digest())

    held = {i: np.load(io.BytesIO(blob), allow_pickle=False) for i, _, blob in records if i in held_ids}
    train_geometry = {geometry_key(np.load(io.BytesIO(blob), allow_pickle=False)) for _, _, blob in train}
    if any(geometry_key(points) in train_geometry for points in held.values()):
        raise ValueError("a held-out trace is duplicated under another training ID, possibly reversed")
    return train, held, receipt


def stage_training(prepared, training, train, source_receipt):
    """Build a fresh SQLite database containing only training trace blobs before computing any field."""
    training.mkdir()
    shutil.copyfile(prepared / "PREPARED.json", training / "PREPARED.json")
    shutil.copytree(prepared / "maps", training / "maps")
    (training / "fibres").mkdir()
    path = training / "fibres/fibres.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE curves(id INTEGER PRIMARY KEY, tile TEXT, points BLOB)")
        db.execute("CREATE INDEX curves_tile ON curves(tile)")
        db.executemany("INSERT INTO curves VALUES (?,?,?)", train)
        db.commit()
    # No original AFV or alternate trace archive is copied into training or into any solver input.
    receipt = dict(source_receipt)
    receipt.pop("afv_sha256", None)
    receipt.update(
        count=len(train),
        sha256=routes.digest(path),
        subset={"source_trace_db_sha256": source_receipt["sha256"], "training_ids": [row[0] for row in train]},
    )
    routes.write_json(training / "FIBRES.json", receipt)
    return receipt["sha256"]


def samples(data, observed, points, meta):
    xyz = (points - meta["origin_xyz"]) / meta["spacing_xyz"]
    coords = xyz[:, ::-1].T
    kwargs = dict(order=1, prefilter=False, mode="constant")
    sampled = map_coordinates(data, coords, cval=np.nan, **kwargs)
    # Every vertex of the trilinear stencil with nonzero weight must be observed.
    coverage = map_coordinates(observed.astype(float), coords, cval=0.0, **kwargs)
    return sampled, np.isfinite(sampled) & (coverage >= 1 - 1e-12)


def score_fields(runs, meta, training, held):
    from winding_field import field
    from winding_field.artifacts import Tiles

    shape = meta["shape_zyx"]
    with closing(Tiles(training / "maps", readonly=True)) as maps:
        cal = field.calibration(maps, meta)
        _, _, observed = field.sample_prior(
            maps, meta, field.field_geometry(meta), cal, np.zeros(3, int), np.array(shape)
        )
    fields = {}
    for name, run in runs.items():
        result = routes.read_json(run / "FIELD.json")
        geo = result["geometry"]
        if any(geo[k] != meta[k] for k in ("shape_zyx", "spacing_xyz", "origin_xyz")):
            raise ValueError(f"output field does not share the prepared physical grid: {name}")
        with field.open_field(run) as saved:
            fields[name] = saved.read([0, 0, 0], shape)
    rows, pooled, widths = [], {name: [] for name in runs}, {name: [] for name in runs}
    for trace_id, points in held.items():
        _, source_valid = samples(np.zeros(shape), observed, points, meta)
        evaluated = {name: samples(values, valid, points, meta) for name, (values, valid) in fields.items()}
        common = np.logical_and.reduce([source_valid, *[v for _, v in evaluated.values()]])
        row = dict(
            trace_id=trace_id,
            points=len(points),
            length_um=float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
            source_supported_points=int(source_valid.sum()),
            common_points=int(common.sum()),
            methods={},
        )
        for name, (values, mask) in evaluated.items():
            result = dict(points_on_source_support=int(np.count_nonzero(source_valid & mask)), p95_minus_p05_turns=None)
            if common.sum() >= 2:
                x = values[common]
                width = float(np.percentile(x, 95) - np.percentile(x, 5))
                result["p95_minus_p05_turns"] = width
                pooled[name].extend(np.abs(x - np.median(x)))
                widths[name].append(width)
            row["methods"][name] = result
        rows.append(row)
    n = sum(row["points"] for row in rows)
    supported = sum(row["source_supported_points"] for row in rows)
    common = sum(row["common_points"] for row in rows)
    return dict(
        trace_count=len(held),
        native_points=n,
        source_supported_points=supported,
        source_supported_fraction=supported / n,
        common_points=common,
        common_fraction_all=common / n,
        common_fraction_supported=common / supported if supported else None,
        common_evaluable_traces=sum(row["common_points"] >= 2 for row in rows),
        methods={
            name: dict(
                covered_source_points=sum(row["methods"][name]["points_on_source_support"] for row in rows),
                p95_trace_width_turns=float(np.percentile(widths[name], 95)) if widths[name] else None,
                median_trace_width_turns=float(np.median(widths[name])) if widths[name] else None,
                p95_abs_within_trace_deviation_turns=float(np.percentile(pooled[name], 95)) if pooled[name] else None,
            )
            for name in runs
        },
        traces=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory for train-only inputs, fields and report"
    )
    parser.add_argument("--cli-source-archive", type=Path)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--schwarz-sweeps", type=int, nargs="+", default=[8])
    routes.add_acceptance_argument(parser)
    args = parser.parse_args()
    source, out = args.prepared.resolve(), args.output.resolve()
    meta = routes.read_json(source / "PREPARED.json")
    train, held, receipt = selected_records(source, args.count, args.seed)
    if receipt["identity"]["maps"] != meta["tiles_sha256"] or receipt["coordinates"] != "XYZ micrometres":
        raise ValueError("trace receipt does not match the prepared maps/coordinates")
    out.mkdir(parents=True, exist_ok=False)
    training, result_dir = out / "training", out / "routes"
    training_sha = stage_training(source, training, train, receipt)
    options = argparse.Namespace(
        prepared=training,
        output=result_dir,
        schwarz_sweeps=args.schwarz_sweeps,
        block=16,
        halo=2,
        coarse_factor=4,
        overlap=6,
        fibre_weight=1,
        rtol=1e-7,
        maxiter=12000,
        annotations=None,
        cli_source_archive=args.cli_source_archive,
        require=args.require,
    )
    route_status = routes.main(options)
    comparison = routes.read_json(result_dir / "comparison.json")
    # Check the DB physically present in every input, including the coarsest prior and both tile fits.
    copies = sorted(result_dir.glob("**/fibres/fibres.sqlite"))
    expected_copies = 1 + len(args.schwarz_sweeps) + 2
    if len(copies) != expected_copies or any(routes.digest(p) != training_sha for p in copies):
        raise RuntimeError("a fitted route did not exclusively use the training trace database")
    runs = {f"schwarz-{s}": result_dir / f"schwarz-{s}" for s in args.schwarz_sweeps}
    runs["tiles"] = result_dir / "tiles-merged"
    report = dict(
        scope="Constancy along held-out automatic streamline fragments; the CT predictor and its maps are shared. "
        "Nearby traces can follow the same sheet. A constant field would score zero; no absolute winding, sheet "
        "spacing or agreement with a human annotation is established.",
        scoring="For each trace use its native XYZ vertices on observed trilinear stencils common to all outputs. "
        "Width is q95 minus q05 in turns. The p95 of widths weights each trace equally. The pooled metric "
        "weights each common vertex of traces with at least two such vertices once.",
        source=meta["source"],
        frame=meta["frame"],
        shape_zyx=meta["shape_zyx"],
        origin_xyz=meta["origin_xyz"],
        spacing_xyz=meta["spacing_xyz"],
        roi_zyx=[meta["roi_lo_zyx"], meta["roi_hi_zyx"]],
        prediction=meta["prediction"],
        predictor_model_sha256=meta.get("model_sha256"),
        maps_sha256=meta["tiles_sha256"],
        original_fibres=receipt,
        original_prepared_sha256=routes.digest(source / "PREPARED.json"),
        training_db_sha256=training_sha,
        split=dict(
            rule="first N curve IDs ordered by SHA256(UTF8(seed:id))",
            seed=args.seed,
            training_ids=[r[0] for r in train],
            held_out_ids=list(held),
        ),
        train_only_fit_inputs=[str(p.parent.parent.relative_to(result_dir)) for p in copies],
        calibration="Computed from the unchanged predictor maps in the train-only prior, then inherited by both routes.",
        code={**comparison["code"], "holdout_runner_sha256": routes.digest(Path(__file__))},
        route_comparison_sha256=routes.digest(result_dir / "comparison.json"),
        checkpoints_sha256={k: routes.digest(v / "field/CHECKPOINT.json") for k, v in runs.items()},
        scores=score_fields(runs, meta, training, held),
    )
    routes.write_json(out / "trace_holdout.json", report)
    return route_status


if __name__ == "__main__":
    raise SystemExit(main())
