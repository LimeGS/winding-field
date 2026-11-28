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
    comparison.main(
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
        )
    )
    result = comparison.read_json(out / "comparison.json")
    for mode in ("schwarz-4", "tiles"):
        physical = result["comparison"][mode]["physical"]
        assert physical["total_samples"] == physical["crossings_covered"] == len(samples)
        assert physical["winding_class_mismatches"] == 0
        assert physical["within_half_gap_fraction_all"] == 1
        assert physical["p95_distance_vox_on_crossings"] < 1e-4
