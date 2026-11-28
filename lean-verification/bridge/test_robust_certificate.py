"""Exercise the joint Huber and soft separation objective on saved solver outputs."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from field_constraints import QuadraticConstraints, solve_with_relations

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/certify_field.py"


@pytest.mark.parametrize("hinge", [False, True])
def test_certify_saved_robust_fit_with_free_group_center(tmp_path, hinge):
    shape = (1, 1, 2)
    constraints = QuadraticConstraints(csr_matrix([[1, 0], [0, 1], [0, 1]]), targets=[0, 0, 8], groups=[0, 0, -1])
    separation = QuadraticConstraints(csr_matrix([[0, 1]]), targets=2) if hinge else None
    field, info = solve_with_relations(
        np.zeros((*shape, 3)),
        np.ones(shape),
        constraints=constraints,
        separation=separation,
        fixed=np.array([[[0.0, np.nan]]]),
        robust_delta=1,
        rtol=1e-10,
        maxiter=200,
        dtype="float64",
        device="cpu",
        outer_iterations=100,
    )
    if hinge:
        assert info["separation_violations"] == 1
    rows = [
        {"terms": [[0, -1], [1, 1]], "target": 0, "weight": 1, "loss": "square"},
        {"terms": [[0, 1]], "target": 0, "weight": 1, "loss": "huber", "delta": 1, "group": 0},
        {"terms": [[1, 1]], "target": 0, "weight": 1, "loss": "huber", "delta": 1, "group": 0},
        {"terms": [[1, 1]], "target": 8, "weight": 1, "loss": "huber", "delta": 1},
    ]
    if hinge:
        rows.append({"terms": [[1, 1]], "target": 2, "weight": 1, "loss": "lower_hinge"})
    spec, request, output, witness = (
        tmp_path / name for name in ("problem.json", "request.json", "field.npy", "witness.json")
    )
    spec.write_text(json.dumps({"shape_zyx": shape, "anchors": [[0, 0]], "observations": rows}))
    request.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "robust_energy_gap",
                "energy_budget": "1/100000000",
                "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
            }
        )
    )
    x, c = ("6/5", "3/5") if hinge else ("2/3", "1/3")
    reference = {"reference": [0, x], "reference_centers": {"0": c}, "candidate_centers": {"0": c}}

    def verify():
        np.save(output, field)
        witness.write_text(json.dumps(reference))
        run = subprocess.run(
            [sys.executable, str(SCRIPT), str(spec), str(output), "--request", str(request), "--optimum", str(witness)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert run.stdout, run.stderr
        return json.loads(run.stdout)

    assert verify()["certified"]
    field.flat[1] = 0.1
    assert not verify()["certified"]
