"""Kernel-check a saved small field against independently declared rational observations."""

import argparse
import hashlib
import io
import json
import math
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate problem key: {key}")
        result[key] = value
    return result


def rational(value):
    if type(value) not in (int, str):
        raise ValueError("use integers or exact rational strings such as '3/8' in the specification")
    return Fraction(value)


def node(index, count):
    if type(index) is not int or not 0 <= index < count:
        raise ValueError("node outside the declared flat ZYX grid")
    return index


def scaled(values):
    denominator = math.lcm(*(v.denominator for v in values))
    return [int(v * denominator) for v in values], denominator


def lean_list(values):
    return "[" + ", ".join(map(str, values)) + "]"


def field_literal(values):
    numbers, denominator = scaled(values)
    return f"⟨fun i => ({lean_list(numbers)} : List Int)[i]?.getD 0, {denominator}, by decide⟩"


def certificate(spec, array, budget, witness):
    dims = spec["shape_zyx"]
    if not isinstance(dims, list) or len(dims) != 3 or any(type(d) is not int or d <= 0 for d in dims):
        raise ValueError("expected three positive ZYX dimensions")
    if array.shape != tuple(dims) or array.dtype.kind != "f" or array.dtype.itemsize not in (4, 8):
        raise ValueError("candidate must be a matching FP32 or FP64 NPY")
    if not np.isfinite(array).all():
        raise ValueError("candidate has nonfinite nodes")
    size = array.size
    anchors = {}
    for i, v in spec["anchors"]:
        i = node(i, size)
        if i in anchors:
            raise ValueError("duplicate hard anchor")
        anchors[i] = rational(v)
    rows = []
    for row in spec["observations"]:
        if set(row) != {"terms", "target", "weight"}:
            raise ValueError("an observation requires terms, target and weight")
        coeffs = {}
        for i, c in row["terms"]:
            i = node(i, size)
            coeffs[i] = coeffs.get(i, 0) + rational(c)
        w, t = rational(row["weight"]), rational(row["target"])
        if w < 0:
            raise ValueError("negative observation weight")
        rows.append((dict(sorted((i, c) for i, c in coeffs.items() if c)), t, w))
    if not any(c and w for c, _, w in rows) and len(anchors) != size:
        raise ValueError("unconstrained volume without positive observations")
    if set(spec) - {"shape_zyx", "anchors", "observations", "sources"}:
        raise ValueError("unrecognized problem keys")

    # Clearing row coefficients globally (including targets) and weights only multiplies E.
    scale = math.lcm(*(v.denominator for c, t, _ in rows for v in (*c.values(), t)))
    weights, weight_scale = scaled([w for _, _, w in rows])
    entries = []
    for (coeffs, target, _), weight in zip(rows, weights, strict=True):
        terms = lean_list(f"({i}, {int(c * scale)})" for i, c in coeffs.items())
        entries.append(f"⟨{weight}, coeff {terms}, {int(target * scale)}⟩")

    candidate = field_literal([Fraction.from_float(float(v)) for v in array.flat])
    fixed = field_literal([anchors.get(i, Fraction(0)) for i in range(size)])
    n = int(size)
    header = f"""import WindingPilot.DualBound
open WindingPilot.Optimality WindingPilot.DualBound
open WindingPilot.Energy (Row)
set_option maxRecDepth 100000
def coeff (terms : List (Nat × Int)) (i : Nat) : Int :=
  ((terms.find? fun t => t.1 == i).map Prod.snd).getD 0
def rows : List Row := {lean_list(entries)}
def p : Problem := ⟨List.range {n}, rows, fun i => !({lean_list(anchors)} : List Nat).contains i, {fixed}⟩
def x : QField := {candidate}
"""
    nz, ny, nx = dims
    if budget is None:
        if witness is not None:
            raise ValueError("a dual witness requires an energy budget")
        return header + f"example := checkVolume_sound {nz} {ny} {nx} p x (by decide)\n"
    if budget < 0 or not isinstance(witness, list) or len(witness) != len(rows):
        raise ValueError("a nonnegative energy budget requires one dual witness value per row")
    flux, denominator = scaled([rational(v) * scale for v in witness])
    known = {}
    for (c, t, w), value in zip(rows, flux, strict=True):
        key = (tuple(c.items()), t, w)
        if known.setdefault(key, value) != value:
            raise ValueError("identical observations must use the same witness value")
    limit = budget * scale**2 * weight_scale
    nz, ny, nx = dims
    return (
        header
        + f"""def witness : Witness :=
  ⟨fun s => (((rows.zip ({lean_list(flux)} : List Int)).find? fun e =>
    s.weight == e.1.weight && s.target == e.1.target &&
    (List.range {n}).all fun i => s.coeff i == e.1.coeff i).map Prod.snd).getD 0, {denominator}, by decide⟩
def limit : Budget := ⟨{limit.numerator}, {limit.denominator}, by decide⟩
example := acceptsVolume_sound {nz} {ny} {nx} p x witness limit (by decide)
"""
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("field", type=Path)
    parser.add_argument("--budget", type=rational, help="allowed absolute excess weighted energy")
    parser.add_argument("--witness", type=Path, help="JSON list of exact rational flux coefficients")
    parser.add_argument("--proof", type=Path, help="save the generated Lean source to a new file")
    args = parser.parse_args(argv)
    # Hash the same bytes we parse and certify, including the candidate array header.
    raw = args.spec.read_bytes()
    spec = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(spec, dict):
        raise ValueError("expected a JSON problem object")
    field_bytes = args.field.read_bytes()
    receipt = {"spec_sha256": hashlib.sha256(raw).hexdigest(), "field_sha256": hashlib.sha256(field_bytes).hexdigest()}
    for source in spec.get("sources", []):
        if sha256(args.spec.parent / source["path"]) != source["sha256"]:
            raise ValueError(f"evidence hash mismatch: {source['path']}")
    witness = None
    if args.witness:
        w = args.witness.read_bytes()
        witness = json.loads(w)
        receipt["witness_sha256"] = hashlib.sha256(w).hexdigest()
    with tempfile.TemporaryDirectory() as work:
        script = Path(work) / "Field.lean"
        proof = certificate(spec, np.load(io.BytesIO(field_bytes), allow_pickle=False), args.budget, witness).encode()
        script.write_bytes(proof)
        receipt["proof_sha256"] = hashlib.sha256(proof).hexdigest()
        if args.proof:
            with args.proof.open("xb") as out:
                out.write(proof)
        run = subprocess.run(
            ["lake", "env", "lean", "-DwarningAsError=true", str(script)], cwd=PROJECT, capture_output=True, text=True
        )
    receipt.update(certified=run.returncode == 0, energy_budget=None if args.budget is None else str(args.budget))
    if run.returncode:
        receipt["kernel_diagnostic"] = (run.stdout + run.stderr).strip()
    print(json.dumps(receipt, indent=2))
    return int(run.returncode != 0)


if __name__ == "__main__":
    raise SystemExit(main())
