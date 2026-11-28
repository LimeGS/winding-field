"""Fibre decoding, read-only IO, calibration and reporting on synthetic data."""

import sqlite3
import struct

import numpy as np
import pytest

import common


@pytest.mark.parametrize("damage", [None, "gap", "endpoint", "count"])
def test_counted_afv_validates_complete_blocks_even_for_partial_box(tmp_path, damage):
    import json

    f = tmp_path / "input.afv"
    points = np.array([[0, 0, 0], [1, 0, 0], [5, 0, 0], [1, 1, 0], [0, 1, 0]], dtype="<f8")
    with sqlite3.connect(f) as db:
        db.executescript("""
          CREATE TABLE fibers(id INTEGER, annotation TEXT, point_count INTEGER);
          CREATE TABLE blocks(id INTEGER, fiber_id INTEGER, first_segment INTEGER, points BLOB);
          CREATE TABLE block_bounds(id INTEGER, min_x REAL, max_x REAL, min_y REAL, max_y REAL, min_z REAL, max_z REAL);
        """)
        db.execute("INSERT INTO fibers VALUES (1,?,?)", (json.dumps({}), len(points) + int(damage == "count")))
        for i, (first, chunk) in enumerate([(0, points[:3]), (2, points[2:])]):
            if i and damage == "endpoint":
                chunk = chunk.copy()
                chunk[0, 0] += 1
            db.execute("INSERT INTO blocks VALUES (?,1,?,?)", (i, first + (i and damage == "gap"), chunk.tobytes()))
            db.execute(
                "INSERT INTO block_bounds VALUES (?,?,?,?,?,?,?)",
                (i, *np.stack([chunk.min(0), chunk.max(0)], axis=1).ravel()),
            )
    # This box touches only the second block. Decode the entire selected fibre before clipping.
    box = dict(x0=0, x1=2, y0=1, y1=2, z0=0, z1=1)
    if damage:
        with pytest.raises(ValueError, match="AFV"):
            common.load_fibers(f, box)
        with pytest.raises(ValueError, match="AFV"):
            list(common.iter_fibre_records(f))
    else:
        np.testing.assert_array_equal(list(common.iter_fibre_records(f))[0]["points_xyz"], points)
        clipped = common.load_fibers(f, dict(box, y0=0))
        assert [fid for fid, _ in clipped] == [1, 1]
        np.testing.assert_array_equal(clipped[0][1], points[:2])
        np.testing.assert_array_equal(clipped[1][1], points[-2:])


def test_fibre_reader_requires_explicit_path_even_when_data_environment_exists(tmp_path, monkeypatch):
    monkeypatch.setenv("WREV_DATA", str(tmp_path))
    with pytest.raises(ValueError, match="explicit"):
        common.load_fibers(None, dict(x0=0, x1=1, y0=0, y1=1, z0=0, z1=1))


def test_fibre_blocks_are_ordered_then_clipped_with_exclusive_upper_bound(paris_inputs, monkeypatch):
    box = dict(x0=64, x1=256, y0=0, y1=100, z0=0, z1=100)
    rows = common.load_fibers(paris_inputs.afv, box)
    assert [fid for fid, _ in rows] == [1]
    np.testing.assert_array_equal(rows[0][1], [[64, 64, 64], [128, 64, 64], [192, 64, 64]])
    assert common.load_fibers(paris_inputs.afv, box, min_pts=4) == []
    full = common.load_fibers(paris_inputs.afv, box, clip=False)
    np.testing.assert_array_equal(full[0][1], paris_inputs.points)
    with pytest.raises((TypeError, ValueError)):
        common.load_fibers(box)


def test_missing_fibre_database_is_not_created(tmp_path):
    path = tmp_path / "missing.afv"
    with pytest.raises(sqlite3.OperationalError):
        common.load_fibers(path, dict(x0=0, x1=1, y0=0, y1=1, z0=0, z1=1))
    assert not path.exists()


def test_malformed_fibre_blob_closes_the_connection(paris_inputs, monkeypatch):
    with sqlite3.connect(paris_inputs.afv) as db:
        db.execute("UPDATE blocks SET points=? WHERE fiber_id=1", (b"x",))
    db.close()
    connect = sqlite3.connect
    opened = []

    def track_connection(*args, **kwargs):
        connection = connect(*args, **kwargs)
        opened.append(connection)
        return connection

    monkeypatch.setattr(common.sqlite3, "connect", track_connection)
    with pytest.raises(struct.error):
        common.load_fibers(paris_inputs.afv, dict(x0=0, x1=300, y0=0, y1=100, z0=0, z1=100))
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")


def test_streamed_records_preserve_lineage_and_read_only_source(paris_inputs):
    before = paris_inputs.afv.read_bytes()
    records = list(common.iter_fibre_records(paris_inputs.afv))
    assert [r["fibre_id"] for r in records] == [1, 2]
    assert records[0]["annotation"] == {"sourceCollectionUUID": "A", "sourceFiberIDs": [1]}
    np.testing.assert_array_equal(records[0]["points_xyz"], paris_inputs.points)
    assert paris_inputs.afv.read_bytes() == before


def test_trilinear_preserves_a_non_cubic_linear_field():
    z, y, x = np.indices((3, 4, 5))
    assert common.trilinear(100 * z + 10 * y + x, 0.25, 1.5, 2.75) == pytest.approx(42.75)


@pytest.mark.parametrize("extra_p99", [False, True])
def test_report_preserves_bin_boundaries_and_empty_denominators(capsys, extra_p99):
    common.report([(0.5, 0), (1.0, 2), (1.5, 4)], bins=[(0.5, 1.5), (1.5, 2.5), (3, 4)], extra_p99=extra_p99)
    lines = capsys.readouterr().out.splitlines()
    assert ("p99" in lines[0]) is extra_p99
    assert lines[1].split()[1:3] == ["2", "1.000"]
    assert lines[2].split()[1:3] == ["1", "4.000"]
    assert lines[3].endswith("-")
