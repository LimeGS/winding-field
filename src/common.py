#!/usr/bin/env python3
"""Shared numerical and read-only fibre helpers.

Conventions (follow these in every script here):
- Fibre coordinates are raw stored XYZ values; callers declare their physical
  units and conversion to the selected field's world frame.
- A "field" maps position -> winding index (float sheets from the outside).
  Level sets at integers are sheets.
- Benchmark numbers come in (span_mm, abs difference in sheets) pairs and
  are reported with report() using Jaime's bins, so tables stay comparable.

Data paths are explicit; no scroll registry or host-location search is used.
"""

import itertools
import json
import sqlite3
import struct
from contextlib import closing
from pathlib import Path

import numpy as np

# Jaime's table bins (span in mm). Keep identical everywhere.
BINS = [
    (0.5, 1.5),
    (1.5, 2.5),
    (2.5, 3.5),
    (3.5, 5),
    (5, 7.5),
    (7.5, 10),
    (10, 15),
    (15, 20),
    (20, 25),
    (25, 30),
    (30, 45),
]


def decode_lasagna_normals(nx, ny):
    """Hemisphere encoding per villa/lasagna/docs/normal_smoothing.md."""
    x = np.clip((np.asarray(nx, dtype=np.float32) - 128) / 127, -1, 1)
    y = np.clip((np.asarray(ny, dtype=np.float32) - 128) / 127, -1, 1)
    z = np.sqrt(np.maximum(0, 1 - x * x - y * y))
    n = np.stack([x, y, z], -1)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def _afv_points(rows, point_count=None):
    """Decode one complete ordered fibre, validating offsets and shared endpoints.

    Older count-free tables may omit the shared endpoint and store contiguous
    point offsets. A fibre must use the same convention throughout.
    """
    chunks = []
    size = 0
    shared = True if point_count is not None else None
    for first, blob in rows:
        if len(blob) % 24:
            raise struct.error("AFV block must contain complete float64 XYZ triples")
        points = np.frombuffer(blob, dtype="<f8").reshape(-1, 3)
        if (
            not len(points)
            or type(first) is not int
            or (point_count is not None and (len(points) < 2 or not np.isfinite(points).all()))
        ):
            raise ValueError("invalid AFV block")
        if chunks and shared is None:
            shared = first == size - 1
        repeats = bool(chunks) and bool(shared)
        if first != size - int(repeats):
            raise ValueError("discontinuous AFV block offsets")
        if repeats:
            if len(points) < 2 or not np.array_equal(chunks[-1][-1], points[0]):
                raise ValueError("discontinuous AFV block endpoints")
            points = points[1:]
        chunks.append(points)
        size += len(points)
    if not chunks or (point_count is not None and (type(point_count) is not int or size != point_count)):
        raise ValueError("AFV fibre point count mismatch")
    return np.concatenate(chunks)


def _has_point_count(connection):
    return any(col[1] == "point_count" for col in connection.execute("PRAGMA table_info(fibers)"))


def load_fibers(db, bbox, min_pts=2, clip=True):
    """Fibre centrelines inside a native XYZ bbox: [(fiber_id, float64 points)].

    Block order is preserved (matters for
    zero-cost backbones: never sort, only dedupe consecutive voxels).
    With clip=False the full centrelines are returned (callers mask manually).
    """
    if not isinstance(db, (str, Path)) or not str(db):
        raise ValueError("explicit AFV path required")
    q = """SELECT DISTINCT b.fiber_id FROM block_bounds r JOIN blocks b ON b.id=r.id
           WHERE r.max_x>=:x0 AND r.min_x<=:x1 AND r.max_y>=:y0 AND r.min_y<=:y1
             AND r.max_z>=:z0 AND r.min_z<=:z1"""
    out = []
    with closing(sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True)) as c:
        ids = [r[0] for r in c.execute(q, bbox)]
        counted = _has_point_count(c)
        for fid in ids:
            rows = c.execute("SELECT first_segment, points FROM blocks WHERE fiber_id=? ORDER BY first_segment", (fid,))
            count = (
                c.execute("SELECT coalesce(point_count,-1) FROM fibers WHERE id=?", (fid,)).fetchone()[0]
                if counted
                else None
            )
            P = _afv_points(rows, count)
            keep = (
                (P[:, 0] >= bbox["x0"])
                & (P[:, 0] < bbox["x1"])
                & (P[:, 1] >= bbox["y0"])
                & (P[:, 1] < bbox["y1"])
                & (P[:, 2] >= bbox["z0"])
                & (P[:, 2] < bbox["z1"])
            )
            if not clip:
                out.append((fid, P))
            else:
                edges = np.diff(np.r_[False, keep, False].astype(np.int8))
                for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                    if end - start >= min_pts:
                        out.append((fid, P[start:end]))
    out.sort(key=lambda row: row[0])
    return out


def arclength(P, vox_mm):
    """Cumulative arclength (mm) along a centreline."""
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1) * vox_mm
    return np.concatenate([[0.0], np.cumsum(seg)])


def iter_fibre_records(afv_path):
    """Read-only streaming native XYZ polylines, annotation lineage and stable IDs."""
    with closing(sqlite3.connect(Path(afv_path).resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        count = "coalesce(f.point_count,-1)" if _has_point_count(connection) else "NULL"
        query = f"""SELECT f.id,f.annotation,{count},b.first_segment,b.points FROM fibers f LEFT JOIN blocks b
                 ON b.fiber_id=f.id ORDER BY f.id,b.first_segment"""
        for (fid, annotation, declared), group in itertools.groupby(connection.execute(query), key=lambda row: row[:3]):
            points = _afv_points(((first, blob) for _, _, _, first, blob in group if blob is not None), declared)
            yield dict(fibre_id=int(fid), points_xyz=points, annotation=json.loads(annotation))


def trilinear(F, z, y, x):
    """Trilinear sample of a ZYX field at fractional indices (clipped)."""
    nz, ny, nx = F.shape
    z = min(max(z, 0.0), nz - 1.001)
    y = min(max(y, 0.0), ny - 1.001)
    x = min(max(x, 0.0), nx - 1.001)
    z0, y0, x0 = int(z), int(y), int(x)
    fz, fy, fx = z - z0, y - y0, x - x0
    c = F[z0 : z0 + 2, y0 : y0 + 2, x0 : x0 + 2]
    return (
        c[0, 0, 0] * (1 - fz) * (1 - fy) * (1 - fx)
        + c[1, 0, 0] * fz * (1 - fy) * (1 - fx)
        + c[0, 1, 0] * (1 - fz) * fy * (1 - fx)
        + c[0, 0, 1] * (1 - fz) * (1 - fy) * fx
        + c[1, 1, 0] * fz * fy * (1 - fx)
        + c[1, 0, 1] * fz * (1 - fy) * fx
        + c[0, 1, 1] * (1 - fz) * fy * fx
        + c[1, 1, 1] * fz * fy * fx
    )


def report(diffs, bins=BINS, extra_p99=True):
    """Jaime-style table over (span_mm, sheet-diff) pairs."""
    head = (
        f"{'span (mm)':>9} {'n':>6} {'median':>7} {'p90':>6} "
        + (f"{'p99':>6} " if extra_p99 else "")
        + f"{'%<0.5':>6} {'%<1':>5} {'%<2':>5}"
    )
    print(head)
    for lo, hi in bins:
        v = np.array([d for s, d in diffs if lo <= s < hi])
        if len(v) == 0:
            print(f"{lo:>4}-{hi:<4} {'-':>6}")
            continue
        line = (
            f"{lo:>4}-{hi:<4} {len(v):>6} {np.median(v):>7.3f} {np.percentile(v, 90):>6.2f} "
            + (f"{np.percentile(v, 99):>6.2f} " if extra_p99 else "")
            + f"{100 * (v < 0.5).mean():>6.1f} {100 * (v < 1).mean():>5.1f} "
            f"{100 * (v < 2).mean():>5.1f}"
        )
        print(line)
