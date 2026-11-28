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


def checkpoint_field(root):
    """Read the same decoded numbers as BlockStore while holding its writer lease."""
    from field_store import BlockStore

    manifest_path = root / "CHECKPOINT.json"
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw, object_pairs_hook=unique_keys)
    shape, chunk = manifest["shape"], manifest["chunk"]
    with BlockStore(root, shape, chunk, manifest["identity"], resume=True) as store:
        if manifest_path.read_bytes() != raw:
            raise ValueError("checkpoint changed before its lease was acquired")
        # Missing chunks otherwise decode as synthetic zero in the numerical reader.
        expected = math.prod((extent + chunk - 1) // chunk for extent in shape)
        if len(manifest["chunks"]) != expected:
            raise ValueError("checkpoint does not contain every owned chunk")
        field = store.read([0, 0, 0], shape)
    return field, hashlib.sha256(raw).hexdigest()


def minimizing_witness(size, anchors, rows):
    """Propose an exact solution of the small, reduced normal equations."""
    free = [index for index in range(size) if index not in anchors]
    columns = {node: column for column, node in enumerate(free)}
    width = len(free)
    system = [[Fraction(0) for _ in range(width + 1)] for _ in free]
    for terms, target, weight in rows:
        target -= sum(coefficient * anchors[index] for index, coefficient in terms.items() if index in anchors)
        local = [(columns[index], coefficient) for index, coefficient in terms.items() if index in columns]
        for i, ci in local:
            system[i][-1] += weight * ci * target
            for j, cj in local:
                system[i][j] += weight * ci * cj

    pivots = []
    for col in range(width):
        top = len(pivots)
        pivot = next((i for i in range(top, width) if system[i][col]), None)
        if pivot is None:
            continue
        system[top], system[pivot] = system[pivot], system[top]
        row = system[top]
        divisor = row[col]
        for i in range(top + 1, width):
            factor = system[i][col] / divisor
            if factor:
                system[i][col:] = [a - factor * b for a, b in zip(system[i][col:], row[col:], strict=True)]
        pivots.append(col)
    values = [Fraction(0)] * width
    for row, col in reversed(list(zip(system[: len(pivots)], pivots, strict=True))):
        values[col] = (row[-1] - sum(row[j] * values[j] for j in range(col + 1, width))) / row[col]
    out = [anchors.get(i, Fraction(0)) for i in range(size)]
    for node, value in zip(free, values, strict=True):
        out[node] = value
    return out


def certificate(spec, array, budget, witness, field_limit=None, optimum=None):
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
    groups = {}
    for row in spec["observations"]:
        if set(row) - {"group"} != {"terms", "target", "weight"}:
            raise ValueError("an observation requires terms, target and weight")
        coeffs = {}
        for i, c in row["terms"]:
            i = node(i, size)
            coeffs[i] = coeffs.get(i, 0) + rational(c)
        w, t = rational(row["weight"]), rational(row["target"])
        if w < 0:
            raise ValueError("negative observation weight")
        entry = (dict(sorted((i, c) for i, c in coeffs.items() if c)), t, w)
        if "group" in row:
            group = row["group"]
            if type(group) is not int or group < 0:
                raise ValueError("group must be a nonnegative integer")
            if w:
                groups.setdefault(group, []).append(entry)
        else:
            rows.append(entry)
    if groups and witness is not None:
        raise ValueError("the energy witness format currently accepts independent observations only")
    # Weighted variance equals the sum of squared pair differences with
    # weights wi*wj/mass. Apply only to small specifications in this checker.
    for entries in groups.values():
        mass = sum(weight for _, _, weight in entries)
        for index, (left, lt, lw) in enumerate(entries):
            for right, rt, rw in entries[index + 1 :]:
                delta = left.copy()
                for i, c in right.items():
                    delta[i] = delta.get(i, 0) - c
                rows.append(({i: c for i, c in sorted(delta.items()) if c}, lt - rt, lw * rw / mass))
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
    if field_limit is not None:
        if budget is not None or witness is not None or field_limit < 0:
            raise ValueError("field accuracy needs its own nonnegative budget")
        if optimum is None:
            if n > 256:
                raise ValueError("provide an exact minimizing witness for volumes above 256 nodes")
            values = minimizing_witness(n, anchors, rows)
        elif isinstance(optimum, list) and len(optimum) == n:
            values = [rational(value) for value in optimum]
        else:
            raise ValueError("provide one exact minimizing value per node")
        reference = field_literal(values)
        return (
            header
            + f"""def y : QField := {reference}
def limit : Budget := ⟨{field_limit.numerator}, {field_limit.denominator}, by decide⟩
example := checkFieldBudget_sound {nz} {ny} {nx} p x y limit (by decide)
"""
        )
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


def request_options(raw, spec_bytes, optimum):
    request = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(request, dict) or request.get("version") != 1:
        raise ValueError("expected a version 1 verification request")
    if request.get("spec_sha256") != hashlib.sha256(spec_bytes).hexdigest():
        raise ValueError("problem digest differs from the independent request")
    keys = {"version", "spec_sha256", "property"}
    match request.get("property"):
        case "exact_minimum":
            if request.keys() != keys or optimum is not None:
                raise ValueError("unexpected exact-minimum options")
            return None
        case "max_error_turns":
            if request.keys() != keys | {"tolerance", "raw_units_per_turn"}:
                raise ValueError("field accuracy requires tolerance and calibration")
            tolerance, step = rational(request["tolerance"]), rational(request["raw_units_per_turn"])
            if tolerance < 0 or step <= 0:
                raise ValueError("invalid tolerance or calibration")
            return tolerance * step
        case _:
            raise ValueError("unknown verification property")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("field", type=Path)
    parser.add_argument("--budget", type=rational, help="allowed absolute excess weighted energy")
    parser.add_argument("--witness", type=Path, help="JSON list of exact rational flux coefficients")
    parser.add_argument("--proof", type=Path, help="save the generated Lean source to a new file")
    parser.add_argument("--request", type=Path, help="independent, versioned request pinning the problem digest")
    parser.add_argument("--request-sha256", help="expected digest from a separately trusted request")
    parser.add_argument("--optimum", type=Path, help="exact rational minimizer witness for a field budget")
    args = parser.parse_args(argv)
    if (args.request and (args.budget is not None or args.witness)) or (
        (args.optimum or args.request_sha256) and not args.request
    ):
        parser.error("use the versioned request independently of the legacy energy options")
    # Hash the same bytes we parse and certify, including the candidate array header.
    raw = args.spec.read_bytes()
    spec = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(spec, dict):
        raise ValueError("expected a JSON problem object")
    is_checkpoint = args.field.is_dir()
    if is_checkpoint and not args.request:
        parser.error("checkpoint verification requires an independent request")
    receipt = {"spec_sha256": hashlib.sha256(raw).hexdigest()}
    if is_checkpoint:
        array, generation = checkpoint_field(args.field)
        receipt["checkpoint_sha256"] = generation
        canonical = io.BytesIO()
        np.save(canonical, array, allow_pickle=False)
        field_bytes = canonical.getvalue()
    else:
        field_bytes = args.field.read_bytes()
        array = np.load(io.BytesIO(field_bytes), allow_pickle=False)
    receipt["field_sha256"] = hashlib.sha256(field_bytes).hexdigest()
    optimum = None
    field_limit = None
    if args.optimum:
        raw_optimum = args.optimum.read_bytes()
        optimum = json.loads(raw_optimum, object_pairs_hook=unique_keys)
        receipt["optimum_sha256"] = hashlib.sha256(raw_optimum).hexdigest()
    if args.request:
        request = args.request.read_bytes()
        digest = hashlib.sha256(request).hexdigest()
        if args.request_sha256 is not None and args.request_sha256 != digest:
            raise ValueError("verification request digest differs")
        field_limit = request_options(request, raw, optimum)
        receipt["request_sha256"] = digest
        receipt["property"] = json.loads(request)["property"]
        receipt["field_budget_raw"] = None if field_limit is None else str(field_limit)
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
        proof = certificate(spec, array, args.budget, witness, field_limit, optimum).encode()
        script.write_bytes(proof)
        receipt["proof_sha256"] = hashlib.sha256(proof).hexdigest()
        if args.proof:
            with args.proof.open("xb") as out:
                out.write(proof)
        run = subprocess.run(
            ["lake", "env", "lean", "-DwarningAsError=true", str(script)], cwd=PROJECT, capture_output=True, text=True
        )
    receipt.update(
        certified=run.returncode == 0,
        verdict="certified" if run.returncode == 0 else "inconclusive",
        energy_budget=None if args.budget is None else str(args.budget),
    )
    if run.returncode:
        receipt["kernel_diagnostic"] = (run.stdout + run.stderr).strip()
    print(json.dumps(receipt, indent=2))
    return int(run.returncode != 0)


if __name__ == "__main__":
    raise SystemExit(main())
