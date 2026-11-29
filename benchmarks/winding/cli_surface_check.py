"""Run with pytest when the external winding-field CLI is available."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "compare_schwarz_tiles", Path(__file__).with_name("compare_schwarz_tiles.py")
)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def test_analytic_planes_through_real_field_and_overlap_merge(tmp_path):
    """The stand-alone CLI is an external dependency for this integration test."""
    import argparse
    import io
    import sqlite3

    from winding_field.artifacts import Tiles

    prepared = tmp_path / "analytic"
    prepared.mkdir()
    shape = (12, 12, 20)
    z, y, x = np.indices(shape)
    normals = np.zeros((*shape, 3), dtype="float32")
    normals[..., 2] = 1
    maps = Tiles(prepared / "maps", shape, 32, identity="analytic parallel planes")
    maps.write(
        (0, 0, 0),
        dict(
            normals=normals,
            density=np.full(shape, 0.25, dtype="float32"),
            support=np.ones(shape, bool),
            presence=(z % 4 == 0).astype("float32"),
        ),
    )
    meta = dict(
        tiles_sha256=maps.identity(),
        shape_zyx=list(shape),
        spacing_xyz=[1.0] * 3,
        origin_xyz=[0.0] * 3,
        roi_lo_zyx=[0] * 3,
        roi_hi_zyx=list(shape),
        stride=1,
        frame="synthetic-planes",
        prediction="sd2",
        source=dict(metadata_sha256="analytic-source"),
    )
    maps.close()
    comparison.write_json(prepared / "PREPARED.json", meta)
    (prepared / "fibres").mkdir()
    path = prepared / "fibres/fibres.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE curves (id INTEGER PRIMARY KEY, tile TEXT, points BLOB)")
        for j in (3, 7):
            b = io.BytesIO()
            np.save(b, np.array([[i, j, 4] for i in range(20)], dtype=float))
            db.execute("INSERT INTO curves VALUES (?, '0_0_0', ?)", (j, b.getvalue()))
    db.close()
    comparison.write_json(prepared / "FIBRES.json", dict(count=2, sha256=comparison.digest(path)))
    annotations = tmp_path / "independent.json"
    # Known isosurfaces are z=4k. None of these points is used by the field solve.
    samples = [
        dict(xyz_um=[i, j, k], level=k // 4, half_gap_um=2, normal_xyz=[0, 0, 1])
        for i in (4, 10, 15)
        for j in (2, 6)
        for k in (4, 8)
    ]
    comparison.write_json(
        annotations,
        dict(
            schema="winding-surface-points-v1",
            sign=1,
            frame=meta["frame"],
            ct_metadata_sha256="analytic-source",
            provenance="analytic planes z=4k",
            anchor=dict(xyz_um=[1, 1, 0], level=0),
            samples=samples,
        ),
    )
    out = tmp_path / "result"
    status = comparison.main(
        argparse.Namespace(
            prepared=prepared,
            output=out,
            overlap=4,
            block=10,
            halo=2,
            coarse_factor=2,
            schwarz_sweeps=[4],
            rtol=1e-7,
            maxiter=2000,
            fibre_weight=1,
            annotations=annotations,
            cli_source_archive=None,
            require="absolute",
        )
    )
    result = comparison.read_json(out / "comparison.json")
    assert status == 0 and result["criteria"]["mode"] == "absolute"
    for mode in ("schwarz-4", "tiles"):
        assert result["comparison"][mode]["pass_numerical"]
        physical = result["comparison"][mode]["physical"]
        assert physical["total_samples"] == physical["crossings_covered"] == len(samples)
        assert physical["winding_class_mismatches"] == 0
        assert physical["within_half_gap_fraction_all"] == 1
        assert physical["p95_distance_vox_on_crossings"] < 1e-4


def test_kernel_verifies_field_emitted_by_external_tile_merge(tmp_path):
    import argparse
    import hashlib
    import json
    import subprocess
    import sys

    from winding_field import scroll
    from winding_field.artifacts import Tiles

    from field_solver import solve_field
    from field_store import BlockStore

    root = tmp_path / "plan"
    plan_tiles = []
    geometry = {
        "frame": "analytic",
        "voxel_um": 1,
        "origin_xyz": [0, 0, 0],
        "spacing_xyz": [1, 1, 1],
        "shape_zyx": [1, 1, 4],
        "sheet_step": 1,
    }
    for i, start in enumerate((0, 1)):
        tid = str(i)
        run = root / "tiles" / tid
        run.mkdir(parents=True)
        tile_geometry = {**geometry, "shape_zyx": [1, 1, 3], "origin_xyz": [start, 0, 0]}
        shape = (1, 1, 3)
        target = np.broadcast_to([1.0, 0.0, 0.0], (*shape, 3))
        anchors = np.array([[[float(start), np.nan, np.nan]]])
        selected, status = solve_field(target, np.ones(shape), fixed=anchors, dtype="float64", device="cpu", rtol=1e-12)
        assert status["converged"]
        with BlockStore(run / "field", shape, 3, {"origin": start}) as store:
            store.commit((0, 0, 0), selected, {}, observed=np.ones(shape, bool))
        comparison.write_json(run / "RUN.json", {"stages": {"field": True}})
        comparison.write_json(run / "PREPARED.json", tile_geometry)
        comparison.write_json(
            run / "FIELD.json",
            {"geometry": tile_geometry, "checkpoint_sha256": comparison.digest(run / "field/CHECKPOINT.json")},
        )
        maps = Tiles(run / "maps", shape, 3, identity=tid)
        maps.write((0, 0, 0), {"presence": np.ones(shape, np.float32)})
        maps.close()
        plan_tiles.append(
            {
                "id": tid,
                "supported": True,
                "nodes_lo": [0, 0, start],
                "nodes_hi": [0, 0, start + 2],
                "core_lo": [0, 0, 2 * i],
                "core_hi": [0, 0, 2 * i + 1],
            }
        )
    comparison.write_json(
        root / "TILES.json",
        {
            "schema": scroll.PLAN_SCHEMA,
            "tiles": plan_tiles,
            "overlap_nodes": 1,
            "grid": {"shape_zyx": [1, 1, 4], "origin_zyx_um": [0, 0, 0], "spacing_um": 1},
        },
    )
    output = tmp_path / "merged"
    scroll.merge(argparse.Namespace(plan=root, output=output, workers=1, allow_missing=False, join="overlap"))

    spec = tmp_path / "problem.json"
    spec.write_text(
        json.dumps(
            {
                "shape_zyx": geometry["shape_zyx"],
                "anchors": [[0, 0]],
                "geometry": {k: geometry[k] for k in ("frame", "origin_xyz", "spacing_xyz", "voxel_um")},
                "observations": [{"terms": [[i, -1], [i + 1, 1]], "weight": 1, "target": 1} for i in range(3)],
            }
        )
    )
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "version": 1,
                "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
                "property": "max_error_turns",
                "tolerance": "1/1000000",
                "raw_units_per_turn": 1,
            }
        )
    )
    checker = Path(__file__).resolve().parents[2] / "lean-verification/scripts/certify_field.py"
    run = subprocess.run(
        [sys.executable, str(checker), str(spec), str(output), "--request", str(request)],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert json.loads(run.stdout)["field_metadata_sha256"] == comparison.digest(output / "FIELD.json")
