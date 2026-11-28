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
