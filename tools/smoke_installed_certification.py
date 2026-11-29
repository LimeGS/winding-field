"""Exercise the installed verifier from an isolated working directory."""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import field_certification


def main():
    installed = Path(field_certification.__file__).resolve()
    if not installed.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"verifier imported from outside the installation: {installed}")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        spec = root / "problem.json"
        request = root / "request.json"
        field = root / "field.npy"
        spec.write_text(
            json.dumps(
                {
                    "shape_zyx": [1, 1, 3],
                    "anchors": [[0, 0]],
                    "observations": [
                        {"terms": [[0, -1], [1, 1]], "target": 1, "weight": 1},
                        {"terms": [[1, -1], [2, 1]], "target": 2, "weight": 1},
                    ],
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
        command = [sys.executable, "-I", "-m", "field_certification", str(spec), str(field), "--request", str(request)]
        for options in ([], ["--block-nodes", "1"]):
            for value in (3.0, 4.0):
                np.save(field, np.array([[[0.0, 1.0, value]]]))
                run = subprocess.run([*command, *options], cwd=root, capture_output=True, text=True, check=False)
                expected = value == 3.0
                if not run.stdout:
                    raise RuntimeError(run.stderr)
                receipt = json.loads(run.stdout)
                if (run.returncode == 0) != expected or receipt["certified"] != expected:
                    raise RuntimeError(run.stdout + run.stderr)
                if expected and options and receipt["owner_count"] != 3:
                    raise RuntimeError(f"expected three single-node owners: {receipt}")
        print("Installed monolithic and per-owner verifiers accepted the minimizer and rejected a perturbed field.")


if __name__ == "__main__":
    main()
