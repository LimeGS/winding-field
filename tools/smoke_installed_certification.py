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
                    "shape_zyx": [1, 1, 2],
                    "anchors": [[0, 0]],
                    "observations": [{"terms": [[0, -1], [1, 1]], "target": 1, "weight": 1}],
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
        for value in (1.0, 2.0):
            np.save(field, np.array([[[0.0, value]]]))
            run = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
            expected = value == 1.0
            if (run.returncode == 0) != expected or not run.stdout or json.loads(run.stdout)["certified"] != expected:
                raise RuntimeError(run.stdout + run.stderr)
        print("Installed verifier accepted the minimizer and rejected the perturbed saved field.")


if __name__ == "__main__":
    main()
