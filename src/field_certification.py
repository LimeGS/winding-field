"""Certificate policies for persisted fields published by core runners."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from dataset_config import artifact_path, sha256
from field_store import atomic_json

BASE = Path(__file__).resolve().parents[1]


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
            str(BASE / "lean-verification/scripts/certify_field.py"),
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

    destination.mkdir(exist_ok=False)
    results = {}
    for produced, name, cmd in commands:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode == 0:
            results[produced] = {"name": name, "sha256": sha256(destination / name), "receipt": json.loads(proc.stdout)}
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
