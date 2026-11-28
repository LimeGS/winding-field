"""Certificate policies for persisted fields published by core runners."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from dataset_config import artifact_path, sha256
from field_store import atomic_json

BASE = Path(__file__).resolve().parents[1]


@contextmanager
def verifier_script():
    """Use a built checkout or compile the installed sources in a writable workspace."""
    source = BASE / "lean-verification"
    if (source / "scripts/certify_field.py").is_file():
        yield source / "scripts/certify_field.py"
        return
    installed = Path(__file__).with_name("winding_field_verification")
    if not (installed / "scripts/certify_field.py").is_file():
        raise RuntimeError("Lean verifier sources are missing from this installation")
    if shutil.which("lake") is None:
        raise RuntimeError("Install Lean through Elan and put lake on PATH to certify fields")
    with tempfile.TemporaryDirectory(prefix="winding-field-lean-") as temporary:
        project = Path(temporary) / "verification"
        shutil.copytree(installed, project, ignore=shutil.ignore_patterns("__pycache__", ".lake"))
        run = subprocess.run(
            ["lake", "--wfail", "build", "WindingPilot"], cwd=project, capture_output=True, text=True, check=False
        )
        if run.returncode:
            raise RuntimeError("Lean verifier build failed:\n" + run.stdout + run.stderr)
        yield project / "scripts/certify_field.py"


def main():
    """Expose the same checker from an installed numerical core."""
    try:
        with verifier_script() as script:
            return subprocess.call([sys.executable, str(script), *sys.argv[1:]])
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 2


def certify_outputs(root, plan, destination, *, required=(), plan_digest=None):
    """Verify selected persisted products against requests supplied outside the solver."""
    raw = plan.read_bytes()
    if plan_digest is not None and hashlib.sha256(raw).hexdigest() != plan_digest:
        raise ValueError("certification plan changed")
    requests = json.loads(raw)
    if not isinstance(requests, dict) or not requests:
        raise ValueError("certification plan needs at least one persisted field")
    missing = set(required) - requests.keys()
    if missing:
        raise ValueError(f"certification plan omits published fields: {sorted(missing)}")
    commands = []
    names = set()
    root = root.resolve()
    for produced, declaration in requests.items():
        field = (root / produced).resolve()
        if field == root or not field.is_relative_to(root):
            raise ValueError("certification field must be within the solver output")
        if set(declaration) not in (
            {"spec", "request", "request_sha256"},
            {"spec", "request", "request_sha256", "optimum"},
            {"spec", "request", "request_sha256", "block_nodes"},
        ):
            raise ValueError("certificate entry needs a spec, request and independently pinned request digest")
        name = field.stem + ".zip"
        if name in names:
            raise ValueError("certification plan produces duplicate bundle names")
        names.add(name)
        cmd = [
            sys.executable,
            str((plan.parent / declaration["spec"]).resolve()),
            str(field),
            "--request",
            str((plan.parent / declaration["request"]).resolve()),
            "--request-sha256",
            declaration["request_sha256"],
            "--publish",
            str(destination / name),
        ]
        if "optimum" in declaration:
            cmd.extend(["--optimum", str((plan.parent / declaration["optimum"]).resolve())])
        if "block_nodes" in declaration:
            cmd.extend(["--block-nodes", str(declaration["block_nodes"])])
        commands.append((produced, name, cmd))

    with verifier_script() as script:
        destination.mkdir(exist_ok=False)
        results = {}
        for produced, name, cmd in commands:
            proc = subprocess.run([cmd[0], str(script), *cmd[1:]], check=False, capture_output=True, text=True)
            if proc.returncode == 0:
                results[produced] = {
                    "name": name,
                    "sha256": sha256(destination / name),
                    "receipt": json.loads(proc.stdout),
                }
            else:
                results[produced] = {"certified": False, "diagnostic": (proc.stdout + proc.stderr).strip()}
    accepted = all("receipt" in result for result in results.values())
    atomic_json(destination / "CERTIFICATION.json", {"certified": accepted, "fields": results})
    return accepted


def configured_plan(dataset, key="certificate_plan"):
    if dataset is None or key not in dataset.get("artifacts", {}):
        return None
    if not dataset["artifacts"][key].get("sha256"):
        raise ValueError(f"{key} must pin the plan digest")
    return artifact_path(dataset, key)


def certify_configured(dataset, root, required, *, key="certificate_plan", destination=None):
    plan = configured_plan(dataset, key)
    if plan is None:
        return
    root = Path(root)
    if destination is None:
        destination = root.with_name(root.name + ".certificates")
    if not certify_outputs(root, plan, destination, required=required, plan_digest=dataset["artifacts"][key]["sha256"]):
        raise ValueError("persisted field failed certification")


if __name__ == "__main__":
    raise SystemExit(main())
