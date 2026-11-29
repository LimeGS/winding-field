"""Owner restrictions bind crossing rows to one frozen candidate."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest


def test_row_stream_checks_every_owner_and_rejects_a_perturbed_boundary(tmp_path):
    checker = Path(__file__).resolve().parents[1] / "scripts/certify_field.py"
    rows, spec, request, field, bundle = (
        tmp_path / n for n in ("rows.jsonl", "spec.json", "request.json", "field.npy", "proof.zip")
    )
    rows.write_text(
        "".join(json.dumps({"terms": [[i, -1], [i + 1, 1]], "target": 1, "weight": 1}) + "\n" for i in range(4))
    )
    spec.write_text(
        json.dumps(
            {
                "shape_zyx": [1, 1, 5],
                "anchors": [[0, 0]],
                "rows_file": {"path": rows.name, "sha256": hashlib.sha256(rows.read_bytes()).hexdigest()},
            }
        )
    )
    request.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "exact_minimum",
                "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
            }
        )
    )
    args = [
        sys.executable,
        str(checker),
        str(spec),
        str(field),
        "--request",
        str(request),
        "--request-sha256",
        hashlib.sha256(request.read_bytes()).hexdigest(),
        "--block-nodes",
        "2",
    ]
    values = np.arange(5, dtype=np.float64).reshape(1, 1, 5)
    np.save(field, values)
    good = subprocess.run([*args, "--publish", str(bundle)], capture_output=True, text=True, timeout=90)
    assert good.returncode == 0, good.stdout + good.stderr
    with ZipFile(bundle) as archive:
        listing = [json.loads(line) for line in archive.read("owners.jsonl").splitlines()]
        assert [(row["lo"], row["hi"]) for row in listing] == [(0, 2), (2, 4), (4, 5)]
        receipt = json.loads(archive.read("receipt.json"))
        for name, key in [
            ("FieldModel.lean", "model_sha256"),
            ("owners.jsonl", "proof_sha256"),
            ("GlobalMinimum.lean", "composition_sha256"),
        ]:
            assert hashlib.sha256(archive.read(name)).hexdigest() == receipt[key]
        assert b"theorem certified_global_minimum" in archive.read("GlobalMinimum.lean")
        for row in listing:
            assert hashlib.sha256(archive.read(row["proof"])).hexdigest() == row["sha256"]
        assert archive.read("observations.jsonl") == rows.read_bytes()
    values.flat[2] += 1
    np.save(field, values)
    bad = subprocess.run(args, capture_output=True, text=True, timeout=90)
    assert bad.returncode == 1, bad.stderr
    assert json.loads(bad.stdout)["failed_owner"] == [0, 2]


def fractional_problem():
    return {
        "shape_zyx": [1, 1, 3],
        "anchors": [[0, "3/2"]],
        "observations": [
            {"terms": [[0, "-1/2"], [1, 1], [0, "-1/2"]], "target": 0, "weight": "3/5"},
            {"terms": [[0, -1], [1, 1]], "target": 2, "weight": "1/5"},
            {"terms": [[1, -1], [2, 1]], "target": "-3/4", "weight": 1},
            {"terms": [], "target": "5/7", "weight": 2},
            {"terms": [[2, 1]], "target": 100, "weight": 0},
        ],
    }


def request_args(tmp_path, spec, values):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec))
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "version": 1,
                "property": "exact_minimum",
                "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
            }
        )
    )
    field = tmp_path / "field.npy"
    np.save(field, np.asarray(values, dtype=np.float32).reshape(spec["shape_zyx"]))
    return [
        str(spec_path),
        str(field),
        "--request",
        str(request),
        "--request-sha256",
        hashlib.sha256(request.read_bytes()).hexdigest(),
        "--publish",
        str(tmp_path / "proof.zip"),
    ]


@pytest.mark.parametrize("partition", [[(0, 1), (2, 3)], [(0, 2), (1, 3)]], ids=["gap", "overlap"])
def test_global_composition_rejects_locally_valid_incomplete_or_overlapping_owners(
    tmp_path, monkeypatch, capsys, partition
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import certificate_chunks
    import certify_field

    monkeypatch.setattr(certificate_chunks, "owner_ranges", lambda size, block_nodes: partition)
    args = request_args(tmp_path, fractional_problem(), [1.5, 2, 1.25])
    assert certify_field.main([*args, "--block-nodes", "1"]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["owner_count"] == len(partition) and "failed_owner" not in receipt
    assert "GlobalMinimum.lean" in receipt["kernel_diagnostic"]
    assert not (tmp_path / "proof.zip").exists()


def test_shared_candidate_and_fractional_anchors(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import certify_field

    # At this minimum the first two rows have unequal nonzero residuals which cancel by weight.
    args = request_args(tmp_path, fractional_problem(), [1.5, 2, 1.25])
    assert certify_field.main([*args, "--block-nodes", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["certified"]
    (tmp_path / "proof.zip").unlink()
    # Translation preserves all row deviations. Only the independent anchor detects the change.
    np.save(tmp_path / "field.npy", np.array([2, 2.5, 1.75], dtype=np.float32).reshape(1, 1, 3))
    assert certify_field.main([*args, "--block-nodes", "1"]) == 1
    assert json.loads(capsys.readouterr().out)["failed_owner"] == [0, 1]
    assert not (tmp_path / "proof.zip").exists()


def test_automatic_owner_selection_on_a_chain(tmp_path):
    n = 65
    spec = {
        "shape_zyx": [1, 1, n],
        "anchors": [[0, 0]],
        "observations": [{"terms": [[i, -1], [i + 1, 1]], "target": 1, "weight": 1} for i in range(n - 1)],
    }
    args = request_args(tmp_path, spec, range(n))
    checker = Path(__file__).resolve().parents[1] / "scripts/certify_field.py"
    run = subprocess.run([sys.executable, str(checker), *args], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    receipt = json.loads(run.stdout)
    assert receipt["owner_count"] == 2 and receipt["composition_sha256"]
