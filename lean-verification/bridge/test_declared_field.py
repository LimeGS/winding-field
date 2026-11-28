"""An external rational specification may accept or reject the same saved binary64 artifact."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def test_external_problem_binds_saved_field_and_scales_energy_budget(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/certify_field.py"
    specfile, field, flux = (tmp_path / name for name in ("problem.json", "field.npy", "flux.json"))
    # E = (2/3) (x - 3/4)^2. At x=1 the gap is exactly 1/24.
    rows = [{"terms": [[0, "1/4"]], "target": "3/16", "weight": "32/3"}]
    specfile.write_text(json.dumps({"shape_zyx": [1, 1, 1], "anchors": [], "observations": rows}))
    flux.write_text('["0"]')
    np.save(field, np.array([[[1.0]]], dtype=np.float32))

    def verify(*options):
        result = subprocess.run(
            [sys.executable, str(script), str(specfile), str(field), *options],
            capture_output=True,
            text=True,
            timeout=90,
        )
        receipt = json.loads(result.stdout)
        assert receipt["field_sha256"] == hashlib.sha256(field.read_bytes()).hexdigest()
        assert receipt["certified"] is (result.returncode == 0)
        return receipt["certified"]

    assert not verify()
    assert verify("--budget", "1/24", "--witness", str(flux))
    assert not verify("--budget", "1/25", "--witness", str(flux))
    np.save(field, np.array([[[0.75]]], dtype=np.float64))
    assert verify()


def test_ambiguous_problem_json_refused(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/certify_field.py"
    specfile, field = tmp_path / "problem.json", tmp_path / "field.npy"
    specfile.write_text('{"shape_zyx":[1,1,1],"anchors":[[0,1]],"anchors":[[0,0]],"observations":[]}')
    np.save(field, np.zeros((1, 1, 1)))
    result = subprocess.run(
        [sys.executable, str(script), str(specfile), str(field)], capture_output=True, text=True, timeout=90
    )
    assert result.returncode and "duplicate problem key: anchors" in result.stderr


def test_same_declared_objective_certifies_all_three_persisted_routes(tmp_path):
    from itertools import product

    from block_solver import solve_blocks
    from coarse_reference import run_pilot_arrays
    from constraint_templates import StencilConstraints
    from field_solver import solve_field
    from paris_data import save_field

    shape = (3, 4, 6)
    spacing = (1, 1, 1)
    _, yy, _ = np.indices(shape)
    target = np.broadcast_to([0.0, 1.0, 0.0], (*shape, 3)).copy()
    weights = np.ones(shape)
    endpoints = [(0, 0, 0), (0, 0, 5)]
    pair = np.ravel_multi_index(np.array(endpoints).T, shape).reshape(1, 2)
    stencils = StencilConstraints.pairs([[0, 0, 0]], [[5, 0, 0]], (0, 0, 0), spacing, shape, weight=3)
    rows = []
    for point in np.ndindex(shape):
        for axis in range(3):
            neighbour = tuple(p + (k == axis) for k, p in enumerate(point))
            if neighbour[axis] < shape[axis]:
                left, right = (int(np.ravel_multi_index(p, shape)) for p in (point, neighbour))
                rows.append({"terms": [[left, -1], [right, 1]], "target": int(axis == 1), "weight": 1})
    rows.append({"terms": [[int(pair[0, 0]), -1], [int(pair[0, 1]), 1]], "target": 0, "weight": 3})

    spec = tmp_path / "problem.json"
    spec.write_text(json.dumps({"shape_zyx": shape, "anchors": [[0, 0]], "observations": rows}))
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "max_error_turns",
                "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
                "tolerance": "1/1000",
                "raw_units_per_turn": 1,
            }
        )
    )
    optimum = tmp_path / "optimum.json"
    optimum.write_text(json.dumps(yy.ravel().tolist()))

    mono, mono_info = solve_field(target, weights, spacing, pairs=pair, rtol=1e-12, dtype="float64", device="cpu")
    tile_dir = tmp_path / "tiles"
    tile_dir.mkdir()
    _, tile, _, _ = run_pilot_arrays(
        target,
        weights,
        spacing,
        pairs=pair,
        halo=1,
        sweeps=4,
        sheet_step=1,
        rtol=1e-7,
        output=tile_dir,
    )
    assert tile is not None
    paths = [tmp_path / "mono.npy", tile_dir / "assembled.npy", tmp_path / "blocks"]
    save_field(paths[0], mono, {}, mono_info)

    def observations(lo, hi):
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        return target[box].astype("float32"), weights[box].astype("float32"), np.ones(tuple(hi - lo), bool), {}

    solve_blocks(
        paths[2],
        shape,
        3,
        {"fixture": "certified-output"},
        observations,
        origin_xyz=(0, 0, 0),
        spacing_xyz=spacing,
        order=list(product(range(1), range(2), range(2))),
        constraints=stencils,
        sweeps=48,
        halo=1,
        rtol=1e-12,
        device="cpu",
    )
    script = Path(__file__).resolve().parents[1] / "scripts/certify_field.py"

    request_digest = hashlib.sha256(request.read_bytes()).hexdigest()

    def verify(field):
        return subprocess.run(
            [
                sys.executable,
                str(script),
                str(spec),
                str(field),
                "--request",
                str(request),
                "--request-sha256",
                request_digest,
                "--optimum",
                str(optimum),
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )

    for field in paths:
        checked = verify(field)
        assert checked.returncode == 0, checked.stdout + checked.stderr
        assert json.loads(checked.stdout)["verdict"] == "certified"

    checkpoint = paths[2] / "CHECKPOINT.json"
    manifest = json.loads(checkpoint.read_text())
    manifest["chunks"].pop(next(iter(manifest["chunks"])))
    checkpoint.write_text(json.dumps(manifest))
    checked = verify(paths[2])
    assert checked.returncode and "does not contain every owned chunk" in checked.stderr

    mono[0, 0, 1] += 1
    np.save(paths[0], mono)
    checked = verify(paths[0])
    assert checked.returncode == 1 and json.loads(checked.stdout)["verdict"] == "inconclusive"

    spec.write_text(json.dumps({"shape_zyx": shape, "anchors": [[0, 0]], "observations": rows[:-1]}))
    checked = verify(paths[1])
    assert checked.returncode and "problem digest differs" in checked.stderr

    relaxed = json.loads(request.read_text())
    relaxed["tolerance"] = "1/2"
    request.write_text(json.dumps(relaxed))
    checked = verify(paths[0])
    assert checked.returncode and "verification request digest differs" in checked.stderr


def test_grouped_request_checks_complete_weighted_consensus(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/certify_field.py"
    spec, req, field = (tmp_path / name for name in ("problem.json", "request.json", "field.npy"))
    # Both group deviations must match. Since x0=0, the second must be x1-2=0.
    spec.write_text(
        json.dumps(
            {
                "shape_zyx": [1, 1, 2],
                "anchors": [[0, 0]],
                "observations": [
                    {"group": 1, "terms": [[0, 1]], "target": 0, "weight": 3},
                    {"group": 1, "terms": [[1, 1]], "target": 2, "weight": 1},
                ],
            }
        )
    )
    req.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "exact_minimum",
                "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
            }
        )
    )
    for value, expected in ((2, True), (1, False)):
        np.save(field, np.array([[[0, value]]], np.float64))
        run = subprocess.run(
            [sys.executable, str(script), str(spec), str(field), "--request", str(req)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert (run.returncode == 0) is expected
        assert json.loads(run.stdout)["certified"] is expected


def test_generated_exact_witness_bounds_rounded_field_in_requested_units(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/certify_field.py"
    spec, request, field = (tmp_path / name for name in ("problem.json", "request.json", "field.npy"))
    spec.write_text(
        json.dumps(
            {
                "shape_zyx": [1, 1, 1],
                "anchors": [],
                "observations": [{"terms": [[0, 3]], "target": 5, "weight": 1}],
            }
        )
    )
    np.save(field, np.array([[[5 / 3]]], dtype=np.float64))
    options = {
        "version": 1,
        "property": "max_error_turns",
        "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
        "raw_units_per_turn": 2,
    }
    for tolerance, accepted in (("1/2000000000000000", True), ("1/2000000000000000000", False)):
        request.write_text(json.dumps(dict(options, tolerance=tolerance)))
        run = subprocess.run(
            [sys.executable, str(script), str(spec), str(field), "--request", str(request)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert json.loads(run.stdout)["certified"] is accepted
        assert (run.returncode == 0) is accepted


def test_independent_grid_recipe_reconstructs_edges_and_world_fibre(tmp_path):
    from field_solver import solve_field

    shape = (1, 2, 3)
    spacing = (1, 2, 1)
    gradient = np.broadcast_to([0.0, 0.5, 0.0], (*shape, 3)).copy()
    weights = np.ones(shape)
    script = Path(__file__).resolve().parents[1] / "scripts/certify_field.py"
    spec, request, field = (tmp_path / name for name in ("grid.json", "request.json", "field.npy"))

    def operand(name, values):
        path = tmp_path / name
        np.save(path, values)
        return {"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    ct = np.full((1, 5, 5), 255, dtype=np.uint16)
    ct[:, 1, :] = 0
    recipe = {
        "spacing_xyz": spacing,
        "origin_xyz": [10, 20, 30],
        "target": operand("gradient.npy", gradient),
        "weights": operand("weights.npy", weights),
        "ct": {
            "volume": operand("ct.npy", ct),
            "black": 0,
            "anchor": 0,
            "exterior_faces": ["y_min"],
            "origin_xyz": [9, 19, 30],
            "spacing_xyz": [1, 1, 1],
        },
        "fibres": [{"from_xyz": ["21/2", 20, 30], "to_xyz": [12, 20, 30], "target": 0, "weight": 3}],
    }
    spec.write_text(json.dumps({"shape_zyx": shape, "anchors": [], "grid": recipe}))
    request.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "max_error_turns",
                "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
                "tolerance": "1/1000000",
                "raw_units_per_turn": 1,
            }
        )
    )
    fixed = np.full(shape, np.nan)
    fixed[:, 0, :] = 0
    values, _ = solve_field(gradient, weights, spacing, fixed=fixed, dtype="float64", device="cpu", rtol=1e-12)
    np.save(field, values)

    def verify():
        return subprocess.run(
            [sys.executable, str(script), str(spec), str(field), "--request", str(request)],
            capture_output=True,
            text=True,
            timeout=90,
        )

    run = verify()
    assert run.returncode == 0, run.stderr + run.stdout
    gradient[..., 1] *= -1
    np.save(tmp_path / "gradient.npy", gradient)
    run = verify()
    assert run.returncode and "grid operand digest differs" in run.stderr


def test_publish_atomically_binds_request_proof_and_original_bytes(tmp_path):
    from zipfile import ZipFile

    script = Path(__file__).resolve().parents[1] / "scripts/certify_field.py"
    spec, request, field, bundle = (tmp_path / name for name in ("spec.json", "request.json", "out.npy", "seal.zip"))
    spec.write_text(json.dumps({"shape_zyx": [1, 1, 1], "anchors": [[0, 3]], "observations": []}))
    request.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "exact_minimum",
                "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
            }
        )
    )
    digest = hashlib.sha256(request.read_bytes()).hexdigest()

    def run(value):
        np.save(field, np.array([[[value]]], dtype=np.float32))
        return subprocess.run(
            [
                sys.executable,
                str(script),
                str(spec),
                str(field),
                "--request",
                str(request),
                "--request-sha256",
                digest,
                "--publish",
                str(bundle),
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )

    assert run(4).returncode and not bundle.exists()
    assert run(3).returncode == 0
    original = bundle.read_bytes()
    with ZipFile(bundle) as saved:
        receipt = json.loads(saved.read("receipt.json"))
        assert receipt["certified"] is True
        assert saved.read("field.npy") == field.read_bytes()
        assert hashlib.sha256(saved.read("certificate.lean")).hexdigest() == receipt["proof_sha256"]
        assert hashlib.sha256(saved.read("request.json")).hexdigest() == digest
    assert run(3).returncode and bundle.read_bytes() == original


def test_legacy_certificate_binds_signed_index_equations_and_lower_median(tmp_path):
    from paris_solve import solve_legacy

    script = Path(__file__).resolve().parents[1] / "scripts/certify_field.py"
    shape = (1, 1, 2)
    spacing = (2, 1, 1)
    gradient = np.broadcast_to([0.5, 0.0, 0.0], (*shape, 3))
    weights = np.ones(shape)
    values, info = solve_legacy(gradient, weights, np.empty((0, 2), dtype=np.int64), spacing, "cpu", 1.0)
    assert info["converged"]
    np.testing.assert_array_equal(values.ravel(), [1, 0])
    operands = {}
    for quantity, array in (("target", gradient), ("weights", weights)):
        path = tmp_path / (quantity + ".npy")
        np.save(path, array)
        operands[quantity] = {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    spec, request, field = (tmp_path / name for name in ("spec.json", "request.json", "field.npy"))
    spec.write_text(
        json.dumps(
            {
                "shape_zyx": shape,
                "anchors": [],
                "grid": {**operands, "spacing_xyz": spacing},
            }
        )
    )
    request.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "legacy_max_error_turns",
                "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
                "tolerance": 2,
                "raw_units_per_turn": 1,
            }
        )
    )
    for offset, accepted in ((0, True), (1, False)):
        np.save(field, values + offset)
        run = subprocess.run(
            [sys.executable, str(script), str(spec), str(field), "--request", str(request)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert run.stdout, run.stderr
        assert json.loads(run.stdout)["certified"] is accepted


def test_residual_enclosure_checks_weighted_dominance_and_tolerance(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/certify_field.py"
    spec, request, field, witness = (
        tmp_path / name for name in ("spec.json", "request.json", "field.npy", "radius.json")
    )
    spec.write_text(
        json.dumps(
            {
                "shape_zyx": [1, 1, 3],
                "anchors": [[0, 0]],
                "observations": [{"terms": [[i, -1], [i + 1, 1]], "weight": 1, "target": 1} for i in range(2)],
            }
        )
    )
    request.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "residual_max_error_turns",
                "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
                "tolerance": "1/500",
                "raw_units_per_turn": 1,
            }
        )
    )

    def verify(delta, radius):
        witness.write_text(json.dumps({"radius": [0, *radius]}))
        np.save(field, np.array([[[0.0, 1 + delta, 2 + delta]]]))
        run = subprocess.run(
            [sys.executable, str(script), str(spec), str(field), "--request", str(request), "--optimum", str(witness)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert run.stdout, run.stderr
        return json.loads(run.stdout)["certified"]

    assert verify(2**-12, ["1/1000", "3/2000"])
    assert not verify(2**-12, ["1/1000", "1/1000"])  # Last row has no strict margin.
    assert not verify(2**-7, ["1/1000", "3/2000"])


def test_afv_inventory_rejects_a_missing_selected_fibre_even_if_rehashed(tmp_path):
    import sqlite3
    from contextlib import closing

    script = Path(__file__).resolve().parents[1] / "scripts/certify_field.py"
    spec, req, field, afv = (tmp_path / name for name in ("grid.json", "request.json", "field.npy", "f.afv"))
    with closing(sqlite3.connect(afv)) as db:
        db.executescript(
            "CREATE TABLE fibers(id INTEGER, annotation TEXT);"
            "CREATE TABLE blocks(fiber_id INTEGER, first_segment INTEGER, points BLOB);"
        )
        for fid in (1, 2):
            points = np.array([[0, 0, 0], [1, 0, 0]], dtype="<f8")
            db.execute("INSERT INTO fibers VALUES (?, '{}')", (fid,))
            db.execute("INSERT INTO blocks VALUES (?, 0, ?)", (fid, points.tobytes()))
        db.commit()

    def operand(name, array):
        path = tmp_path / name
        np.save(path, array)
        return {"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    grid = {
        "spacing_xyz": [2, 1, 1],
        "origin_xyz": [10, 0, 0],
        "afv": {
            "path": afv.name,
            "sha256": hashlib.sha256(afv.read_bytes()).hexdigest(),
            "scale_xyz": [2, 1, 1],
            "offset_xyz": [10, 0, 0],
            "excluded_ids": [],
        },
        "target": operand("g.npy", np.zeros((1, 1, 2, 3))),
        "weights": operand("w.npy", np.ones((1, 1, 2))),
        "fibres": [{"fibre_id": fid, "from_index": 0, "to_index": 1, "target": 0, "weight": fid} for fid in (1, 2)],
    }
    np.save(field, np.zeros((1, 1, 2)))

    def verify():
        spec.write_text(json.dumps({"shape_zyx": [1, 1, 2], "anchors": [[0, 0]], "grid": grid}))
        req.write_text(
            json.dumps(
                {
                    "version": 1,
                    "property": "exact_minimum",
                    "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
                }
            )
        )
        return subprocess.run(
            [sys.executable, str(script), str(spec), str(field), "--request", str(req)],
            capture_output=True,
            text=True,
            timeout=90,
        )

    valid = verify()
    assert valid.returncode == 0, valid.stderr + valid.stdout
    grid["fibres"].pop()
    omitted = verify()
    assert omitted.returncode and "AFV fibre 2 has neither rows nor an explicit exclusion" in omitted.stderr


def test_cli_merge_snapshot_binds_geometry_calibration_and_checkpoint(tmp_path):
    from field_store import BlockStore

    script = Path(__file__).resolve().parents[1] / "scripts/certify_field.py"
    merge = tmp_path / "merge"
    merge.mkdir()
    shape = (1, 1, 2)
    with BlockStore(merge / "field", shape, 2, {"schema": "winding-scroll-merge-v1"}) as store:
        store.commit((0, 0, 0), np.array([[[0.0, 1.0]]]), {}, observed=np.ones(shape, bool))
    checkpoint = merge / "field/CHECKPOINT.json"
    field_meta = merge / "FIELD.json"
    geometry = {"origin_xyz": [12, 0, 0], "spacing_xyz": [1, 2, 3], "frame": "synthetic", "voxel_um": 1}
    metadata = {
        "geometry": {**geometry, "shape_zyx": shape, "sheet_step": 2},
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "missing_tiles": [],
    }
    field_meta.write_text(json.dumps(metadata))
    spec, request = (tmp_path / name for name in ("spec.json", "request.json"))
    spec.write_text(
        json.dumps(
            {
                "shape_zyx": shape,
                "geometry": geometry,
                "anchors": [[0, 0]],
                "observations": [{"terms": [[0, -1], [1, 1]], "target": 1, "weight": 1}],
            }
        )
    )
    requested = {
        "version": 1,
        "property": "max_error_turns",
        "tolerance": 0,
        "raw_units_per_turn": 2,
        "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
    }

    def verify():
        request.write_text(json.dumps(requested))
        return subprocess.run(
            [sys.executable, str(script), str(spec), str(merge), "--request", str(request)],
            capture_output=True,
            text=True,
            timeout=90,
        )

    run = verify()
    assert run.returncode == 0, run.stdout + run.stderr
    assert json.loads(run.stdout)["field_metadata_sha256"] == hashlib.sha256(field_meta.read_bytes()).hexdigest()
    requested["raw_units_per_turn"] = 1
    run = verify()
    assert run.returncode and "calibration differs" in run.stderr
    requested["raw_units_per_turn"] = 2
    metadata["missing_tiles"] = ["tile"]
    field_meta.write_text(json.dumps(metadata))
    run = verify()
    assert run.returncode and "missing tiles" in run.stderr
