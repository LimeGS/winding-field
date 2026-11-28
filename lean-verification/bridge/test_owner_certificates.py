"""Owner restrictions bind crossing rows to one frozen candidate."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np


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
    values.flat[2] += 1
    np.save(field, values)
    bad = subprocess.run(args, capture_output=True, text=True, timeout=90)
    assert bad.returncode == 1, bad.stderr
    assert json.loads(bad.stdout)["failed_owner"] == [0, 2]
