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
