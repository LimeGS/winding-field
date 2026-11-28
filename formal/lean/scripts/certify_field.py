"""Kernel-check a saved small field against independently declared rational observations."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from itertools import product
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from certificate_chunks import frozen_rows, owner_problems
from certificate_inputs import grid_rows, node, rational, sha256, unique_keys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parents[1] / "src"))


def scaled(values):
    denominator = math.lcm(*(v.denominator for v in values))
    return [int(v * denominator) for v in values], denominator


def lean_list(values):
    return "[" + ", ".join(map(str, values)) + "]"


def field_literal(values):
    numbers, denominator = scaled(values)
    return f"⟨fun i => ({lean_list(numbers)} : List Int)[i]?.getD 0, {denominator}, by decide⟩"


def checkpoint_field(root, destination, expected_digest=None):
    """Read the same decoded numbers as BlockStore while holding its writer lease."""
    from field_store import BlockStore

    manifest_path = root / "CHECKPOINT.json"
    raw = manifest_path.read_bytes()
    if expected_digest is not None and hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError("checkpoint digest differs from the published field metadata")
    manifest = json.loads(raw, object_pairs_hook=unique_keys)
    shape, chunk = manifest["shape"], manifest["chunk"]
    with BlockStore(root, shape, chunk, manifest["identity"], resume=True) as store:
        if manifest_path.read_bytes() != raw:
            raise ValueError("checkpoint changed before its lease was acquired")
        # Missing chunks otherwise decode as synthetic zero in the numerical reader.
        expected = math.prod((extent + chunk - 1) // chunk for extent in shape)
        if len(manifest["chunks"]) != expected:
            raise ValueError("checkpoint does not contain every owned chunk")
        field = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float64, shape=tuple(shape))
        for lo in product(*(range(0, extent, chunk) for extent in shape)):
            hi = tuple(min(a + chunk, n) for a, n in zip(lo, shape, strict=True))
            core = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
            field[core] = store.read(lo, hi)
        field.flush()
    return raw


def published_geometry(spec, metadata):
    """Bind the numerical request to the frame actually published by the CLI."""
    geometry = metadata["geometry"]
    declared = spec.get("geometry")
    if not isinstance(declared, dict) or set(declared) != {"frame", "origin_xyz", "spacing_xyz", "voxel_um"}:
        raise ValueError("CLI field verification needs a declared frame, origin, spacing and voxel size")
    if geometry["shape_zyx"] != spec["shape_zyx"] or declared["frame"] != geometry["frame"]:
        raise ValueError("published CLI field shape or frame differs from request")
    for key in ("origin_xyz", "spacing_xyz"):
        values = [rational(v) for v in declared[key]]
        if len(values) != 3 or values != geometry[key]:
            raise ValueError(f"published CLI field {key} differs from request")
        if "grid" in spec:
            grid_values = [rational(v) for v in spec["grid"].get(key, [0, 0, 0])]
            if values != grid_values:
                raise ValueError(f"published CLI field {key} differs from the observation grid")
    if rational(declared["voxel_um"]) != geometry["voxel_um"]:
        raise ValueError("published CLI field voxel size differs from request")
    if metadata.get("missing_tiles"):
        raise ValueError("cannot certify a global CLI field with missing tiles")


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
    for index, value in zip(free, values, strict=True):
        out[index] = value
    return out


def certificate(
    spec, array, budget, witness, field_limit=None, optimum=None, legacy=False, residual=False, *, allow_empty=False
):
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
    if not allow_empty and not any(c and w for c, _, w in rows) and len(anchors) != size:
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
    module = "ResidualAccuracy" if residual else "DualBound"
    header = f"""import WindingPilot.{module}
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
    if legacy and (anchors or any(sum(c.values()) for c, _, _ in rows)):
        raise ValueError("legacy requires a translation-invariant objective and the median gauge")
    if field_limit is not None:
        if budget is not None or witness is not None or field_limit < 0:
            raise ValueError("field accuracy needs its own nonnegative budget")
        if residual:
            if not isinstance(optimum, dict) or set(optimum) - {"radius", "reference"} or "radius" not in optimum:
                raise ValueError("residual accuracy needs positive radii and optionally an exact reference")
            radii = optimum["radius"]
            if not isinstance(radii, list) or len(radii) != n:
                raise ValueError("provide a radius for every flat ZYX node")
            radii = [rational(value) for value in radii]
            optimum = optimum.get("reference")
        if optimum is None:
            if n > 256:
                raise ValueError("provide an exact minimizing witness for volumes above 256 nodes")
            values = minimizing_witness(n, anchors, rows)
            if legacy:
                median = sorted(values)[(n - 1) // 2]
                values = [value - median for value in values]
        elif isinstance(optimum, list) and len(optimum) == n:
            values = [rational(value) for value in optimum]
        else:
            raise ValueError("provide one exact minimizing value per node")
        reference = field_literal(values)
        claim = (
            f"checkLegacy_sound {nz} {ny} {nx} p x y limit (by decide)"
            if legacy
            else f"checkFieldBudget_sound {nz} {ny} {nx} p x y limit (by decide)"
        )
        extra = ""
        if residual:
            extra = f"def radius : QField := {field_literal(radii)}\n"
            claim = f"WindingPilot.ResidualAccuracy.sound {nz} {ny} {nx} p x radius y limit (by decide)"
        return (
            header
            + f"""def y : QField := {reference}
def limit : Budget := ⟨{field_limit.numerator}, {field_limit.denominator}, by decide⟩
{extra}example := {claim}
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


def robust_certificate(spec, array, limit, witness):
    """Append free group centers and certify the exact joint robust loss."""
    dims = spec["shape_zyx"]
    if (
        not isinstance(dims, list)
        or len(dims) != 3
        or any(type(d) is not int or d <= 0 for d in dims)
        or array.shape != tuple(dims)
        or array.dtype.kind != "f"
        or array.dtype.itemsize not in (4, 8)
        or not np.isfinite(array).all()
    ):
        raise ValueError("candidate must be a matching finite FP32/FP64 field")
    if set(spec) - {"shape_zyx", "anchors", "observations", "sources"}:
        raise ValueError("unrecognized robust problem keys")
    if not isinstance(witness, dict) or set(witness) != {"reference", "reference_centers", "candidate_centers"}:
        raise ValueError("provide a rational reference field and both sets of group centers")
    size = array.size
    anchors = {}
    for i, value in spec["anchors"]:
        i = node(i, size)
        if i in anchors:
            raise ValueError("duplicate hard anchor")
        anchors[i] = rational(value)

    entries = []
    groups = {}
    for row in spec["observations"]:
        keys = set(row)
        if keys - {"delta", "group"} != {"terms", "target", "weight", "loss"}:
            raise ValueError("a robust observation requires terms, target, weight and loss")
        loss = row["loss"]
        if loss not in ("square", "huber", "lower_hinge") or ("delta" in row) != (loss == "huber"):
            raise ValueError("unsupported loss or threshold")
        delta = rational(row["delta"]) if loss == "huber" else Fraction(0)
        weight = rational(row["weight"])
        if weight < 0 or (loss == "huber" and delta <= 0):
            raise ValueError("invalid weight or Huber threshold")
        coeffs = {}
        for i, coefficient in row["terms"]:
            i = node(i, size)
            coeffs[i] = coeffs.get(i, 0) + rational(coefficient)
        if "group" in row:
            group = row["group"]
            if loss == "lower_hinge" or type(group) is not int or group < 0:
                raise ValueError("invalid group for robust observation")
            if weight:
                center = groups.setdefault(group, size + len(groups))
                coeffs[center] = Fraction(-1)
        if weight:
            entries.append(
                (sorted((i, c) for i, c in coeffs.items() if c), rational(row["target"]), weight, loss, delta)
            )
    if not entries:
        raise ValueError("robust problem requires a positive-weight objective")
    scale = math.lcm(*(q.denominator for terms, t, _, _, d in entries for q in (t, d, *(c for _, c in terms))))
    weights, weight_scale = scaled([w for _, _, w, _, _ in entries])
    rows = {}
    serialized = []
    for (terms, target, _, loss, delta), weight in zip(entries, weights, strict=True):
        key = (tuple((i, int(c * scale)) for i, c in terms), int(target * scale), weight)
        model = {
            "square": "Loss.square",
            "lower_hinge": "Loss.lowerHinge",
            "huber": f"Loss.huber {int(delta * scale)}",
        }[loss]
        if rows.setdefault(key, model) != model:
            raise ValueError("identical robust rows must use the same loss")
        serialized.append(key)
    row_values = []
    for terms, target, weight in serialized:
        support = lean_list(f"({i}, {c})" for i, c in terms)
        row_values.append(f"(⟨{weight}, coeff {support}, {target}⟩, {rows[(terms, target, weight)]})")

    def centers(key):
        values = witness[key]
        if not isinstance(values, dict) or set(values) != {str(g) for g in groups}:
            raise ValueError("centers must match all positive-weight groups")
        return [rational(values[str(g)]) for g in groups]

    if not isinstance(witness["reference"], list) or len(witness["reference"]) != size:
        raise ValueError("reference must provide an exact value for every node")
    reference = [rational(v) for v in witness["reference"]] + centers("reference_centers")
    candidate = [Fraction.from_float(float(v)) for v in array.flat] + centers("candidate_centers")
    n = size + len(groups)
    fixed = field_literal([anchors.get(i, Fraction(0)) for i in range(n)])
    scaled_limit = limit * scale**2 * weight_scale
    nz, ny, nx = dims
    return f"""import WindingPilot.Robust
open WindingPilot.Optimality WindingPilot.Robust
open WindingPilot.Energy (Row)
open WindingPilot.DualBound (Budget)
set_option maxRecDepth 100000
def coeff (terms : List (Nat × Int)) (i : Nat) : Int :=
  ((terms.find? fun t => t.1 == i).map Prod.snd).getD 0
def rows : List (Row × Loss) := {lean_list(row_values)}
def p : Problem := ⟨List.range {n}, rows.map Prod.fst,
  fun i => !({lean_list(anchors)} : List Nat).contains i, {fixed}⟩
def loss (r : Row) : Loss :=
  ((rows.find? fun e => r.weight == e.1.weight && r.target == e.1.target &&
    (List.range {n}).all fun i => r.coeff i == e.1.coeff i).map Prod.snd).getD Loss.square
def x : QField := {field_literal(candidate)}
def y : QField := {field_literal(reference)}
def limit : Budget := ⟨{scaled_limit.numerator}, {scaled_limit.denominator}, by decide⟩
example := checkGap_sound {nz} {ny} {nx} {len(groups)} p loss x y limit (by decide)
"""


def arrival_certificate(spec, array, limit):
    """Construct an exact finite ray witness from independently declared stencils."""
    if set(spec) - {"shape_zyx", "seeds", "rays", "offsets", "sources"}:
        raise ValueError("unrecognized arrival problem keys")
    dims = spec["shape_zyx"]
    if (
        not isinstance(dims, list)
        or len(dims) != 3
        or any(type(d) is not int or d <= 0 for d in dims)
        or array.shape != tuple(dims)
        or array.dtype.kind != "f"
        or array.dtype.itemsize not in (4, 8)
        or np.isinf(array).any()
    ):
        raise ValueError("candidate must be a matching FP32/FP64 arrival field with NaN for unknown nodes")
    size = array.size
    seeds = {node(index, size) for index in spec["seeds"]}
    if not seeds or len(seeds) != len(spec["seeds"]):
        raise ValueError("arrival seeds must be nonempty and unique")
    rays = [[] for _ in range(size)]
    for entry in spec["rays"]:
        if set(entry) != {"node", "cost", "slots"}:
            raise ValueError("an arrival ray requires node, cost and slots")
        cost = rational(entry["cost"])
        slots = [(node(index, size), rational(weight)) for index, weight in entry["slots"]]
        if cost <= 0 or not slots or any(weight <= 0 for _, weight in slots):
            raise ValueError("arrival ray requires positive cost and weights")
        rays[node(entry["node"], size)].append((cost, slots))

    values = [Fraction(0) if i in seeds else None for i in range(size)]
    ranks = [0] * size
    # A finite minimizing tree that admits ranked shared choices needs at most
    # size levels. Lean independently checks closure and every lower inequality.
    for depth in range(1, size):
        updated = values.copy()
        for i, options in enumerate(rays):
            if i in seeds:
                continue
            arrivals = [
                cost + sum((weight * values[j] for j, weight in slots), Fraction(0))
                for cost, slots in options
                if all(values[j] is not None for j, _ in slots)
            ]
            if arrivals:
                best = min(arrivals)
                if values[i] is None or best < values[i]:
                    updated[i] = best
                    ranks[i] = depth
        if updated == values:
            break
        values = updated
    known = [i for i, value in enumerate(values) if value is not None]
    offsets = [rational(v) for v in spec.get("offsets", [0] * size)]
    if len(offsets) != size:
        raise ValueError("provide one common-chart offset per node")
    if known != np.flatnonzero(np.isfinite(array.ravel())).tolist():
        raise ValueError("candidate finite mask differs from the arrival witness")
    observed = [
        Fraction.from_float(float(v)) + offset if np.isfinite(v) else Fraction(0)
        for v, offset in zip(array.flat, offsets, strict=True)
    ]
    ray_rows = []
    for options in rays:
        serialized = []
        for cost, slots in options:
            terms, den = scaled([cost, *(w for _, w in slots)])
            coefficients = lean_list(f"({i}, {w})" for (i, _), w in zip(slots, terms[1:], strict=True))
            serialized.append(f"⟨{den}, {terms[0]}, {coefficients}⟩")
        ray_rows.append(lean_list(serialized))
    return f"""import WindingPilot.Arrival
open WindingPilot.Arrival
open WindingPilot.Optimality (QField)
open WindingPilot.DualBound (Budget)
set_option maxRecDepth 100000
def d : Domain := ⟨{size}, fun i => ({lean_list(sorted(seeds))} : List Nat).contains i,
  fun i => ({lean_list(ray_rows)} : List (List Ray))[i]?.getD []⟩
def known (i : Nat) := ({lean_list(known)} : List Nat).contains i
def rank (i : Nat) := ({lean_list(ranks)} : List Nat)[i]?.getD 0
def reference : QField := {field_literal([v if v is not None else Fraction(0) for v in values])}
def candidate : QField := {field_literal(observed)}
def limit : Budget := ⟨{limit.numerator}, {limit.denominator}, by decide⟩
example := sound d known rank reference candidate limit (by decide)
"""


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
        case "robust_energy_gap":
            if request.keys() != keys | {"energy_budget"} or optimum is None:
                raise ValueError("robust accuracy requires an energy budget and a joint witness")
            tolerance = rational(request["energy_budget"])
            if tolerance < 0:
                raise ValueError("invalid robust energy budget")
            return tolerance
        case "arrival_max_error":
            if request.keys() != keys | {"tolerance"} or optimum is not None:
                raise ValueError("arrival accuracy requires a tolerance in arrival units")
            tolerance = rational(request["tolerance"])
            if tolerance < 0:
                raise ValueError("invalid arrival tolerance")
            return tolerance
        case "max_error_turns" | "legacy_max_error_turns" | "residual_max_error_turns":
            if request.keys() != keys | {"tolerance", "raw_units_per_turn"}:
                raise ValueError("field accuracy requires tolerance and calibration")
            if request["property"] == "residual_max_error_turns" and optimum is None:
                raise ValueError("residual accuracy requires a radius witness")
            tolerance, step = rational(request["tolerance"]), rational(request["raw_units_per_turn"])
            if tolerance < 0 or step <= 0:
                raise ValueError("invalid tolerance or calibration")
            return tolerance * step
        case _:
            raise ValueError("unknown verification property")


def publish_certificate(path, field_path, files, attachments=()):
    """Publish a complete bundle once, without replacing an earlier certificate."""
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        candidate = Path(staging) / "certificate.zip"
        with candidate.open("wb") as stream:
            with ZipFile(stream, "w", compression=ZIP_DEFLATED) as bundle:
                bundle.write(field_path, "field.npy")
                for name, source in attachments:
                    bundle.write(source, name)
                for name, payload in files.items():
                    bundle.writestr(name, payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(candidate, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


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
    parser.add_argument(
        "--publish", type=Path, help="atomically publish the verified field, proof and receipt as a ZIP"
    )
    parser.add_argument("--block-nodes", type=int, help="maximum owned nodes in each exact quadratic proof")
    args = parser.parse_args(argv)
    if args.block_nodes is not None and (args.block_nodes < 1 or args.proof or not args.request):
        parser.error("--block-nodes requires a positive size and independent request and cannot write a single proof")
    if args.publish and not args.request_sha256:
        parser.error("publishing requires an independently pinned request digest")
    if (args.request and (args.budget is not None or args.witness)) or (
        (args.optimum or args.request_sha256) and not args.request
    ):
        parser.error("use the versioned request independently of the legacy energy options")
    if args.field.is_dir() and not args.request:
        parser.error("checkpoint verification requires an independent request")
    with tempfile.TemporaryDirectory() as tmp:
        return verify(args, Path(tmp))


def verify(args, work):
    """Stage the exact snapshot used for the digest, Lean input and publication."""
    # Hash the same bytes we parse and certify, including the candidate array header.
    raw = args.spec.read_bytes()
    spec = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(spec, dict):
        raise ValueError("expected a JSON problem object")
    receipt = {"spec_sha256": hashlib.sha256(raw).hexdigest()}
    field_path = work / "field.npy"
    checkpoint = None
    metadata = None
    raw_metadata = None
    if args.field.is_dir():
        source = args.field
        expected = None
        if (source / "FIELD.json").is_file():
            raw_metadata = (source / "FIELD.json").read_bytes()
            metadata = json.loads(raw_metadata, object_pairs_hook=unique_keys, parse_float=Fraction)
            published_geometry(spec, metadata)
            spec = {k: v for k, v in spec.items() if k != "geometry"}
            source = source / "field"
            expected = metadata["checkpoint_sha256"]
            if not isinstance(expected, str):
                raise ValueError("published CLI field requires a checkpoint digest")
            receipt["field_metadata_sha256"] = hashlib.sha256(raw_metadata).hexdigest()
        checkpoint = checkpoint_field(source, field_path, expected)
        receipt["checkpoint_sha256"] = hashlib.sha256(checkpoint).hexdigest()
    else:
        shutil.copyfile(args.field, field_path)
    array = np.load(field_path, mmap_mode="r", allow_pickle=False)
    if not isinstance(array, np.ndarray):
        raise ValueError("candidate must be a single NPY array")
    receipt["field_sha256"] = sha256(field_path)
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
        if metadata is not None:
            calibration = json.loads(request).get("raw_units_per_turn")
            if calibration is not None and rational(calibration) != metadata["geometry"]["sheet_step"]:
                raise ValueError("published CLI field calibration differs from request")
        receipt["request_sha256"] = digest
        receipt["property"] = json.loads(request)["property"]
        key = "requested_energy_budget" if receipt["property"] == "robust_energy_gap" else "field_budget_raw"
        receipt[key] = None if field_limit is None else str(field_limit)
    legacy = receipt.get("property") == "legacy_max_error_turns"
    if legacy and "grid" not in spec:
        raise ValueError("legacy verification requires the declared nodal grid")
    if "grid" in spec:
        if not args.request or receipt["property"] == "arrival_max_error":
            raise ValueError("nodal grid observations require a quadratic or robust request")
        observations, derived_anchors = grid_rows(
            spec, args.spec.parent, robust=receipt["property"] == "robust_energy_gap", legacy=legacy
        )
        spec = {k: v for k, v in spec.items() if k != "grid"}
        spec["observations"] = observations + spec.get("observations", [])
        spec["anchors"] = spec.get("anchors", []) + derived_anchors
    for source in spec.get("sources", []):
        if sha256(args.spec.parent / source["path"]) != source["sha256"]:
            raise ValueError(f"evidence hash mismatch: {source['path']}")
    witness = None
    if args.witness:
        w = args.witness.read_bytes()
        witness = json.loads(w)
        receipt["witness_sha256"] = hashlib.sha256(w).hexdigest()
    attachments = []
    proof = None
    automatically_partition = (
        array.size > 64
        and receipt.get("property") == "exact_minimum"
        and not args.proof
        and not any("group" in row for row in spec.get("observations", ()))
    )
    if args.block_nodes is not None or "rows_file" in spec or automatically_partition:
        if args.proof is not None:
            raise ValueError("row stream certificates produce an owner inventory instead of a single proof")
        if receipt.get("property") != "exact_minimum":
            raise ValueError("owner proofs currently require an exact-minimum request")
        if set(spec) - {"shape_zyx", "anchors", "observations", "rows_file", "sources"}:
            raise ValueError("unrecognized owner problem keys")
        dims = spec["shape_zyx"]
        if (
            not isinstance(dims, list)
            or len(dims) != 3
            or any(type(n) is not int or n <= 0 for n in dims)
            or list(array.shape) != dims
        ):
            raise ValueError("owner proofs require the complete declared ZYX volume")
        block_nodes = args.block_nodes or 64
        row_file = frozen_rows(spec["rows_file"], args.spec.parent, work) if "rows_file" in spec else None
        proofs = work / "owners"
        proofs.mkdir()
        inventory = work / "owners.jsonl"
        count = 0
        with inventory.open("w") as listing:
            for lo, hi, local, candidate in owner_problems(spec, array, work, block_nodes, source=row_file):
                script = proofs / f"{lo:016d}.lean"
                script.write_text(certificate(local, candidate, None, None, allow_empty=True))
                run = subprocess.run(
                    ["lake", "env", "lean", "-DwarningAsError=true", str(script)],
                    cwd=PROJECT,
                    capture_output=True,
                    text=True,
                )
                if run.returncode:
                    receipt["failed_owner"] = [lo, hi]
                    break
                listing.write(json.dumps({"lo": lo, "hi": hi, "sha256": sha256(script)}) + "\n")
                count += 1
        receipt.update(owner_count=count, block_nodes=block_nodes, proof_sha256=sha256(inventory))
        attachments = [("owners.jsonl", inventory), *((f"owners/{p.name}", p) for p in sorted(proofs.iterdir()))]
    else:
        script = work / "Field.lean"
        if receipt.get("property") == "arrival_max_error":
            proof = arrival_certificate(spec, array, field_limit).encode()
        elif receipt.get("property") == "robust_energy_gap":
            proof = robust_certificate(spec, array, field_limit, optimum).encode()
        else:
            proof = certificate(
                spec,
                array,
                args.budget,
                witness,
                field_limit,
                optimum,
                legacy=legacy,
                residual=receipt.get("property") == "residual_max_error_turns",
            ).encode()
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
    if args.publish and receipt["certified"]:
        files = {
            "request.json": request,
            "problem.json": raw,
            "receipt.json": json.dumps(receipt, indent=2).encode(),
        }
        if proof is not None:
            files["certificate.lean"] = proof
        if args.optimum:
            files["witness.json"] = raw_optimum
        if checkpoint is not None:
            files["checkpoint.json"] = checkpoint
        if raw_metadata is not None:
            files["field-metadata.json"] = raw_metadata
        publish_certificate(args.publish, field_path, files, attachments)
    print(json.dumps(receipt, indent=2))
    return int(run.returncode != 0)


if __name__ == "__main__":
    raise SystemExit(main())
