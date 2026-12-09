"""Resistance spanning-forest L-infinity error certificate bridge tests."""

import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from block_solver import solve_blocks
from field_store import BlockStore

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
CHECKER = SCRIPTS / "certify_field.py"


def _frac_str(value):
    return str(Fraction(float(value)))


def _grid_problem_spec(shape, gradients, weights, prescribed):
    nodes = list(np.ndindex(shape))
    index = {pt: i for i, pt in enumerate(nodes)}
    anchors = [[index[pt], _frac_str(prescribed[pt])] for pt in nodes if np.isfinite(prescribed[pt])]
    observations = []
    for pt in nodes:
        for axis in range(3):
            if pt[axis] + 1 >= shape[axis]:
                continue
            nbr = list(pt)
            nbr[axis] += 1
            nbr = tuple(nbr)
            component = 2 - axis
            target = 0.5 * (float(gradients[pt][component]) + float(gradients[nbr][component]))
            weight = 0.5 * (float(weights[pt]) + float(weights[nbr]))
            observations.append(
                {
                    "terms": [[index[pt], -1], [index[nbr], 1]],
                    "target": _frac_str(target),
                    "weight": _frac_str(weight),
                }
            )
    return {"shape_zyx": list(shape), "anchors": anchors, "observations": observations}


def _solve_3d_volume(root, shape, gradients, weights, prescribed):
    def crop(lo, hi):
        return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))

    def load_obs(lo, hi):
        sel = crop(lo, hi)
        w = weights[sel]
        return gradients[sel], w, np.ones(w.shape, dtype=bool), {}

    chunk = 4
    order = list(product(*(range((n + chunk - 1) // chunk) for n in shape)))
    identity = {"case": "resistance-certificate-3d", "shape": list(shape)}
    solve_blocks(
        root,
        shape,
        chunk=chunk,
        identity=identity,
        load_observations=load_obs,
        origin_xyz=(0, 0, 0),
        spacing_xyz=(1, 1, 1),
        order=order,
        halo=1,
        coarse_factor=2,
        fixed=lambda lo, hi: prescribed[crop(lo, hi)],
        sweeps=6,
        dtype="float32",
        device="cpu",
    )
    manifest = json.loads((root / "CHECKPOINT.json").read_text())
    with BlockStore(root, shape, chunk, manifest["identity"], resume=True) as store:
        return store.read((0, 0, 0), shape).astype(np.float32)


def _run_checker(spec_path, field_path, req_path, *extra):
    digest = hashlib.sha256(req_path.read_bytes()).hexdigest()
    cmd = [
        sys.executable,
        str(CHECKER),
        str(spec_path),
        str(field_path),
        "--request",
        str(req_path),
        "--request-sha256",
        digest,
        *extra,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=240)


def test_3d_fp32_npy_and_blockstore_resistance_certificates(tmp_path):
    shape = (6, 8, 8)  # 384 nodes (> 256 monolithic exact-witness limit)
    z, y, x = np.indices(shape)
    gradients = np.stack(
        (
            0.125 + 0.03125 * (y % 4),
            -0.0625 + 0.03125 * (z % 4),
            0.0625 - 0.015625 * (x % 4),
        ),
        axis=-1,
    ).astype(np.float32)
    weights = (1.0 + 0.25 * (z % 2) + 0.125 * (y % 2)).astype(np.float32)
    prescribed = np.full(shape, np.nan)
    prescribed[0, 0, 0] = 0.25
    prescribed[5, 7, 7] = -0.25

    store_dir = tmp_path / "block_store"
    solved_fp32 = _solve_3d_volume(store_dir, shape, gradients, weights, prescribed)
    field_npy = tmp_path / "solved.npy"
    np.save(field_npy, solved_fp32)

    spec_path = tmp_path / "problem.json"
    req_path = tmp_path / "request.json"
    spec_path.write_text(json.dumps(_grid_problem_spec(shape, gradients, weights, prescribed)))
    spec_sha = hashlib.sha256(spec_path.read_bytes()).hexdigest()
    req_path.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "resistance_max_error_turns",
                "spec_sha256": spec_sha,
                "tolerance": "1/8",
                "raw_units_per_turn": "1",
            }
        )
    )

    npy_zip = tmp_path / "npy_cert.zip"
    good_npy = _run_checker(spec_path, field_npy, req_path, "--block-nodes", "192", "--publish", str(npy_zip))
    assert good_npy.returncode == 0, good_npy.stdout + good_npy.stderr
    receipt = json.loads(good_npy.stdout)
    assert receipt["certified"] is True
    assert receipt["verdict"] == "certified"
    assert receipt["property"] == "resistance_max_error_turns"
    assert receipt["owner_count"] == 2
    with ZipFile(npy_zip) as archive:
        listing = [json.loads(line) for line in archive.read("owners.jsonl").splitlines()]
        assert [(row["lo"], row["hi"]) for row in listing] == [(0, 192), (192, 384)]
        for row in listing:
            assert hashlib.sha256(archive.read(row["proof"])).hexdigest() == row["sha256"]
        assert hashlib.sha256(archive.read("FieldModel.lean")).hexdigest() == receipt["model_sha256"]
        assert hashlib.sha256(archive.read("owners.jsonl")).hexdigest() == receipt["proof_sha256"]
        bound_src = archive.read("GlobalErrorBound.lean")
        assert hashlib.sha256(bound_src).hexdigest() == receipt["composition_sha256"]
        assert b"theorem certified_field_error_bound" in bound_src

    store_zip = tmp_path / "store_cert.zip"
    good_store = _run_checker(spec_path, store_dir, req_path, "--block-nodes", "192", "--publish", str(store_zip))
    assert good_store.returncode == 0, good_store.stdout + good_store.stderr
    store_receipt = json.loads(good_store.stdout)
    assert store_receipt["certified"] is True
    assert store_receipt["owner_count"] == 2
    with ZipFile(store_zip) as archive:
        store_listing = [json.loads(line) for line in archive.read("owners.jsonl").splitlines()]
        assert [(row["lo"], row["hi"]) for row in store_listing] == [(0, 192), (192, 384)]
        assert b"theorem certified_field_error_bound" in archive.read("GlobalErrorBound.lean")


def test_3d_fp32_resistance_rejects_tight_budget_and_perturbations(tmp_path):
    shape = (3, 4, 4)  # 48 nodes across three 16-node owners
    z, y, x = np.indices(shape)
    gradients = np.stack(
        (
            0.125 + 0.03125 * y,
            -0.0625 + 0.03125 * z,
            0.0625 - 0.015625 * x,
        ),
        axis=-1,
    ).astype(np.float32)
    weights = (1.0 + 0.25 * (z % 2) + 0.125 * (y % 2)).astype(np.float32)
    prescribed = np.full(shape, np.nan)
    prescribed[0, 0, 0] = 0.25
    prescribed[2, 3, 3] = -0.25

    store_dir = tmp_path / "block_store"
    solved_fp32 = _solve_3d_volume(store_dir, shape, gradients, weights, prescribed)
    field_npy = tmp_path / "solved.npy"
    np.save(field_npy, solved_fp32)

    spec_path = tmp_path / "problem.json"
    req_path = tmp_path / "request.json"
    tight_req_path = tmp_path / "tight_request.json"
    spec_path.write_text(json.dumps(_grid_problem_spec(shape, gradients, weights, prescribed)))
    spec_sha = hashlib.sha256(spec_path.read_bytes()).hexdigest()
    req_path.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "resistance_max_error_turns",
                "spec_sha256": spec_sha,
                "tolerance": "1/8",
                "raw_units_per_turn": "1",
            }
        )
    )
    tight_req_path.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "resistance_max_error_turns",
                "spec_sha256": spec_sha,
                "tolerance": "1/10000000",
                "raw_units_per_turn": "1",
            }
        )
    )

    good = _run_checker(spec_path, field_npy, req_path, "--block-nodes", "16")
    assert good.returncode == 0, good.stdout + good.stderr
    good_receipt = json.loads(good.stdout)
    assert good_receipt["certified"] is True
    assert good_receipt["owner_count"] == 3

    tight = _run_checker(spec_path, field_npy, tight_req_path, "--block-nodes", "16")
    assert tight.returncode == 1, tight.stdout + tight.stderr
    tight_receipt = json.loads(tight.stdout)
    assert tight_receipt["certified"] is False
    assert "GlobalErrorBound.lean" in tight_receipt["kernel_diagnostic"]

    # Perturbing a free node breaks the global L-infinity budget in GlobalErrorBound.lean.
    perturbed_free = solved_fp32.copy()
    perturbed_free[1, 2, 2] += np.float32(0.5)
    perturbed_free_path = tmp_path / "perturbed_free.npy"
    np.save(perturbed_free_path, perturbed_free)
    bad_free = _run_checker(spec_path, perturbed_free_path, req_path, "--block-nodes", "16")
    assert bad_free.returncode == 1, bad_free.stdout + bad_free.stderr
    bad_free_receipt = json.loads(bad_free.stdout)
    assert bad_free_receipt["certified"] is False
    assert "failed_owner" not in bad_free_receipt

    # Perturbing the anchor at (2, 3, 3) (index 47) triggers rejection in owner [32, 48).
    perturbed_anchor = solved_fp32.copy()
    perturbed_anchor[2, 3, 3] += np.float32(0.5)
    perturbed_anchor_path = tmp_path / "perturbed_anchor.npy"
    np.save(perturbed_anchor_path, perturbed_anchor)
    bad_anchor = _run_checker(spec_path, perturbed_anchor_path, req_path, "--block-nodes", "16")
    assert bad_anchor.returncode == 1, bad_anchor.stdout + bad_anchor.stderr
    bad_anchor_receipt = json.loads(bad_anchor.stdout)
    assert bad_anchor_receipt["certified"] is False
    assert bad_anchor_receipt["failed_owner"] == [32, 48]


def test_soft_single_node_ground_pin_without_hard_anchors(tmp_path):
    spec_path = tmp_path / "soft_spec.json"
    req_path = tmp_path / "soft_req.json"
    field_path = tmp_path / "soft.npy"
    # [1, 2, 3] chain grounded only by a soft 1-node observation at node 0: x[0] ≈ 2.
    observations = [{"terms": [[0, 1]], "target": 2, "weight": 4}]
    for u, v in [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]:
        observations.append({"terms": [[u, -1], [v, 1]], "target": 1, "weight": 1})
    spec_path.write_text(json.dumps({"shape_zyx": [1, 2, 3], "anchors": [], "observations": observations}))
    req_path.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "resistance_max_error_turns",
                "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
                "tolerance": "1/8",
                "raw_units_per_turn": "1",
            }
        )
    )
    # Exact minimizer has x[0]=2, x[1]=3, x[2]=4, x[3]=3, x[4]=4, x[5]=5.
    np.save(field_path, np.array([[[2.0, 3.0, 4.0], [3.0, 4.0, 5.0]]], dtype=np.float32))
    good = _run_checker(spec_path, field_path, req_path, "--block-nodes", "3")
    assert good.returncode == 0, good.stdout + good.stderr
    assert json.loads(good.stdout)["certified"] is True

    np.save(field_path, np.array([[[2.25, 3.0, 4.0], [3.0, 4.0, 5.0]]], dtype=np.float32))
    bad = _run_checker(spec_path, field_path, req_path, "--block-nodes", "3")
    assert bad.returncode == 1, bad.stdout + bad.stderr
    assert json.loads(bad.stdout)["certified"] is False


def test_resistance_rejects_external_optimum_and_disconnected_graph(tmp_path):
    spec_path = tmp_path / "problem.json"
    req_path = tmp_path / "request.json"
    opt_path = tmp_path / "optimum.json"
    field_path = tmp_path / "field.npy"

    spec_path.write_text(
        json.dumps(
            {
                "shape_zyx": [1, 1, 4],
                "anchors": [[0, 0]],
                "observations": [
                    {"terms": [[0, -1], [1, 1]], "target": 1, "weight": 1},
                    {"terms": [[2, -1], [3, 1]], "target": 1, "weight": 1},
                ],
            }
        )
    )
    req_path.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "resistance_max_error_turns",
                "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
                "tolerance": "1/4",
                "raw_units_per_turn": "1",
            }
        )
    )
    opt_path.write_text(json.dumps([0, 1, 0, 1]))
    np.save(field_path, np.array([[[0.0, 1.0, 0.0, 1.0]]], dtype=np.float32))

    with_opt = _run_checker(spec_path, field_path, req_path, "--optimum", str(opt_path))
    assert with_opt.returncode != 0
    assert "external minimizer witness" in with_opt.stderr

    disconnected = _run_checker(spec_path, field_path, req_path)
    assert disconnected.returncode != 0
    assert "unreachable" in disconnected.stderr


@pytest.mark.parametrize("bad_partition", [[(0, 2), (3, 4)], [(0, 3), (2, 4)]])
def test_global_error_bound_rejects_incomplete_or_overlapping_owners(tmp_path, monkeypatch, capsys, bad_partition):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import certificate_chunks
    import certify_field

    spec_path = tmp_path / "problem.json"
    req_path = tmp_path / "request.json"
    field_path = tmp_path / "field.npy"
    spec_path.write_text(
        json.dumps(
            {
                "shape_zyx": [1, 1, 4],
                "anchors": [[0, 0]],
                "observations": [
                    {"terms": [[0, -1], [1, 1]], "target": 1, "weight": 1},
                    {"terms": [[1, -1], [2, 1]], "target": 1, "weight": 1},
                    {"terms": [[2, -1], [3, 1]], "target": 1, "weight": 1},
                ],
            }
        )
    )
    req_path.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "resistance_max_error_turns",
                "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
                "tolerance": "1/8",
                "raw_units_per_turn": "1",
            }
        )
    )
    np.save(field_path, np.array([[[0.0, 1.0, 2.0, 3.0]]], dtype=np.float32))

    monkeypatch.setattr(certificate_chunks, "owner_ranges", lambda _size, _block: iter(bad_partition))
    code = certify_field.main(
        [
            str(spec_path),
            str(field_path),
            "--request",
            str(req_path),
            "--request-sha256",
            hashlib.sha256(req_path.read_bytes()).hexdigest(),
            "--block-nodes",
            "2",
        ]
    )
    out = capsys.readouterr().out
    assert code == 1
    assert json.loads(out)["certified"] is False
