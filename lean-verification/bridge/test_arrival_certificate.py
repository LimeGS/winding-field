"""Check the delivered B5 values against finite ray trees, including the NaN domain."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from anisotropic_reference import solve_arrival

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/certify_field.py"


def verify(tmp_path, specification, field, tolerance):
    spec, request, output = (tmp_path / name for name in ("arrival.json", "request.json", "arrival.npy"))
    spec.write_text(json.dumps(specification))
    request.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "arrival_max_error",
                "tolerance": tolerance,
                "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
            }
        )
    )
    np.save(output, field)
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(spec), str(output), "--request", str(request)],
        capture_output=True,
        text=True,
        timeout=90,
    )


def test_arrival_checks_persisted_fp32_even_when_iteration_change_is_zero(tmp_path):
    shape = (2, 2, 2)
    axis = np.zeros((*shape, 3))
    axis[..., 0] = 1
    seed = np.zeros(shape, dtype=bool)
    seed.flat[0] = True
    support = seed.copy()
    support.flat[1] = True
    cost = 1 + 2**-25
    arrival, info = solve_arrival(axis, [1, 1, 1], seed, support=support, c_parallel=cost, c_perp=cost, tolerance=1e-10)
    assert info["converged"] and info["bellman_update_residual"] == 0
    assert arrival.flat[1] == 1
    spec = {
        "shape_zyx": list(shape),
        "seeds": [0],
        "rays": [{"node": 1, "cost": "33554433/33554432", "slots": [[0, 1]]}],
    }
    for tol, accepted in (("1/10000000", True), ("1/10000000000", False)):
        run = verify(tmp_path, spec, arrival, tol)
        assert run.stdout, run.stderr
        assert json.loads(run.stdout)["certified"] is accepted


def test_arrival_hyperedge_and_unreachable_cycle(tmp_path):
    # The mixed ray must wait for both child values. Vertices 3 and 4 are a
    # closed cycle and neither is reachable. The final value is chart local.
    spec = {
        "shape_zyx": [1, 1, 5],
        "seeds": [0],
        "offsets": [0, 0, 1, 0, 0],
        "rays": [
            {"node": 1, "cost": 2, "slots": [[0, 1]]},
            {"node": 2, "cost": "1/2", "slots": [[0, "1/2"], [1, "1/2"]]},
            {"node": 2, "cost": 5, "slots": [[0, 1]]},
            {"node": 3, "cost": 1, "slots": [[4, 1]]},
            {"node": 4, "cost": 1, "slots": [[3, 1]]},
        ],
    }
    field = np.array([[[0.0, 2.0, 0.5, np.nan, np.nan]]])
    run = verify(tmp_path, spec, field, 0)
    assert run.returncode == 0, run.stderr + run.stdout
    field.flat[4] = 0
    run = verify(tmp_path, spec, field, 0)
    assert run.returncode and "candidate finite mask differs" in run.stderr


def test_public_runner_publishes_only_when_b5_request_checks(tmp_path):
    from test_dataset_runner import arrival_dataset

    config = arrival_dataset(tmp_path / "inputs")
    data = json.loads(config.read_text())
    data["grid"]["shape_zyx"] = [2, 2, 2]
    data["solver"].pop("rtol")
    data["context"]["air_sheets_per_mm"] = 2 / 3
    for name, definition in data["sources"].items():
        operand = config.parent / definition["path"]
        arr = np.load(operand)[:2, :2, :2].copy()
        if name == "ct":
            arr.fill(0)
            arr.flat[1] = 255
        elif name == "surface":
            arr.fill(255)
            arr.flat[0] = 0
        np.save(operand, arr)
    config.write_text(json.dumps(data))
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "shape_zyx": [2, 2, 2],
                "seeds": [0],
                "rays": [{"node": 1, "cost": 2, "slots": [[0, 1]]}],
            }
        )
    )
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "version": 1,
                "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
                "property": "arrival_max_error",
                "tolerance": 0,
            }
        )
    )
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "arrival.npy": {
                    "request": request.name,
                    "spec": spec.name,
                    "request_sha256": hashlib.sha256(request.read_bytes()).hexdigest(),
                },
            }
        )
    )
    data["artifacts"]["certificate_plan"] = {
        "path": str(plan),
        "sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
    }
    config.write_text(json.dumps(data))
    output = tmp_path / "fields"
    sealed = tmp_path / "fields.certificates"
    runner = Path(__file__).resolve().parents[2] / "tools/run_coherence.py"
    args = [
        sys.executable,
        str(runner),
        "arrival-boundary",
        "--config",
        str(config),
        "--output",
        str(output),
    ]
    run = subprocess.run(args, capture_output=True, text=True, timeout=90)
    publication = json.loads((sealed / "CERTIFICATION.json").read_text())
    assert run.returncode == 0, f"{run.stderr}\n{run.stdout}\n{publication}"
    assert publication["certified"]
    assert publication["fields"]["arrival.npy"]["receipt"]["property"] == "arrival_max_error"
    assert (sealed / "arrival.zip").is_file()
