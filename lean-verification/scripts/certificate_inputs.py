"""Independent input decoding for persisted field certificates."""

import hashlib
import io
import math
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np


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


def ieee_rational(value):
    """Decode a NumPy FP32/FP64 scalar from its bits, even with denormal flushing enabled."""
    if isinstance(value, np.float32):
        bits, fraction_bits, exponent_bits = int(value.view(np.uint32)), 23, 8
    elif isinstance(value, np.float64):
        bits, fraction_bits, exponent_bits = int(value.view(np.uint64)), 52, 11
    else:
        raise ValueError("expected a binary32 or binary64 scalar")
    exponent_mask = (1 << exponent_bits) - 1
    exponent = (bits >> fraction_bits) & exponent_mask
    if exponent == exponent_mask:
        raise ValueError("cannot decode a nonfinite IEEE value as a rational")
    significand = bits & ((1 << fraction_bits) - 1)
    if exponent:
        significand |= 1 << fraction_bits
    if bits >> (fraction_bits + exponent_bits):
        significand = -significand
    shift = max(exponent, 1) - (exponent_mask // 2) - fraction_bits
    return Fraction(significand << shift) if shift >= 0 else Fraction(significand, 1 << -shift)


def require_ieee_arithmetic():
    """The checkpoint codec and native AFV endpoint checks use host floating-point operations."""
    tiny32 = np.array([1], dtype=np.uint32).view(np.float32)
    tiny64 = np.array([1], dtype=np.uint64).view(np.float64)
    ulp = 2**-52
    with np.errstate(under="ignore"):
        gradual32 = int(tiny32.astype(np.float64).view(np.uint64)[0]) == (1023 - 149) << 52
        gradual64 = int((tiny64 + tiny64).view(np.uint64)[0]) == 2
        midpoints = np.array([1.0, 1.0 + ulp, -1.0, -1.0 - ulp]) + np.array([ulp, ulp, -ulp, -ulp]) / 2
    nearest_even = np.array_equal(midpoints, [1.0, 1.0 + 2 * ulp, -1.0, -1.0 - 2 * ulp])
    if not (gradual32 and gradual64 and nearest_even):
        raise ValueError("checkpoint and AFV decoding require gradual underflow and round-to-nearest-even")


def node(index, count):
    if type(index) is not int or not 0 <= index < count:
        raise ValueError("node outside the declared flat ZYX grid")
    return index


def load_grid_operand(directory, operand, *, intensity=False):
    if not isinstance(operand, dict) or set(operand) != {"path", "sha256"}:
        raise ValueError("grid operand must declare path and digest")
    raw = (directory / operand["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != operand["sha256"]:
        raise ValueError(f"grid operand digest differs: {operand['path']}")
    array = np.load(io.BytesIO(raw), allow_pickle=False)
    if not isinstance(array, np.ndarray) or not (
        (array.dtype.kind == "f" and array.dtype.itemsize in (4, 8)) or (intensity and array.dtype.kind in "iu")
    ):
        raise ValueError("grid operand must be an FP32/FP64 NPY or an integer CT NPY")
    if not np.isfinite(array).all():
        raise ValueError("grid operand contains nonfinite values")
    return array


def afv_observations(directory, source, observations):
    """Bind declared knot pairs to the immutable AFV and account for every fibre ID."""
    from common import iter_fibre_records

    require_ieee_arithmetic()
    if set(source) != {"path", "sha256", "scale_xyz", "offset_xyz", "excluded_ids"}:
        raise ValueError("AFV input requires its identity, coordinate transform and excluded IDs")
    scale = [rational(v) for v in source["scale_xyz"]]
    offset = [rational(v) for v in source["offset_xyz"]]
    if len(scale) != 3 or len(offset) != 3 or any(v <= 0 for v in scale):
        raise ValueError("invalid AFV XYZ transform")
    excluded = source["excluded_ids"]
    if not isinstance(excluded, list) or any(type(i) is not int for i in excluded):
        raise ValueError("AFV excluded IDs must be a list of integers")
    skipped = set(excluded)
    if len(skipped) != len(excluded):
        raise ValueError("duplicate AFV excluded ID")
    by_fibre = {}
    for obs in observations:
        fid = obs.get("fibre_id")
        if type(fid) is not int or fid in skipped or "to_index" not in obs:
            raise ValueError("each selected AFV observation needs its fibre ID and a native knot")
        if set(obs) - {"fibre_id", "from_index", "to_index", "target", "weight", "loss", "delta", "group"}:
            raise ValueError("invalid AFV knot observation")
        by_fibre.setdefault(fid, []).append(obs)
    declared = set(by_fibre) | skipped
    finished = []
    with tempfile.TemporaryDirectory() as tmp:
        afv = Path(tmp) / "source.afv"
        shutil.copyfile(directory / source["path"], afv)
        if sha256(afv) != source["sha256"]:
            raise ValueError("AFV input digest differs")
        for record in iter_fibre_records(afv):
            fid, points = record["fibre_id"], record["points_xyz"]
            if fid not in declared:
                raise ValueError(f"AFV fibre {fid} has neither rows nor an explicit exclusion")
            declared.remove(fid)
            for obs in by_fibre.get(fid, []):
                row = {k: v for k, v in obs.items() if k not in {"fibre_id", "from_index", "to_index"}}
                for end in ("from", "to"):
                    key = end + "_index"
                    if key in obs:
                        native = points[node(obs[key], len(points))]
                        row[end + "_xyz"] = [
                            str(ieee_rational(value) * a + b) for value, a, b in zip(native, scale, offset, strict=True)
                        ]
                finished.append(row)
    if declared:
        raise ValueError("AFV declaration references unknown fibre IDs")
    return finished


def grid_rows(spec, directory, robust=False, legacy=False):
    """Translate declared nodal observations independently of production stencils."""
    grid = spec["grid"]
    if not isinstance(grid, dict) or set(grid) - {
        "spacing_xyz",
        "origin_xyz",
        "target",
        "weights",
        "fibres",
        "afv",
        "ct",
    }:
        raise ValueError("invalid grid observation schema")
    shape = tuple(spec["shape_zyx"])
    if len(shape) != 3 or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError("invalid grid dimensions")
    spacing = [rational(v) for v in grid["spacing_xyz"]]
    origin = [rational(v) for v in grid.get("origin_xyz", [0, 0, 0])]
    if len(origin) != 3 or len(spacing) != 3 or any(h <= 0 for h in spacing):
        raise ValueError("invalid grid origin or spacing")
    targets = load_grid_operand(directory, grid["target"])
    weights = load_grid_operand(directory, grid["weights"])
    # Finite, strictly positive IEEE values have a positive signed bit pattern.
    signed_bits = np.dtype(f"i{weights.itemsize}").newbyteorder(weights.dtype.byteorder)
    if targets.shape != (*shape, 3) or weights.shape != shape or (weights.view(signed_bits) <= 0).any():
        raise ValueError("grid operand shape or weight differs from the declared domain")
    observations = []
    for zyx in np.ndindex(shape):
        i = int(np.ravel_multi_index(zyx, shape))
        for axis, length in enumerate(shape):
            if zyx[axis] + 1 == length:
                continue
            other = tuple(v + (k == axis) for k, v in enumerate(zyx))
            j = int(np.ravel_multi_index(other, shape))
            xyz = 2 - axis
            t = (ieee_rational(targets[zyx][xyz]) + ieee_rational(targets[other][xyz])) * spacing[xyz] / 2
            w = (ieee_rational(weights[zyx]) + ieee_rational(weights[other])) / 2
            row = {"terms": [[i, -1], [j, 1]], "target": str(-t if legacy else t), "weight": str(w)}
            if robust:
                row["loss"] = "square"
            observations.append(row)

    def stencil(point):
        if len(point) != 3:
            raise ValueError("fibre endpoint must declare XYZ")
        options = []
        for value, lower, pitch, extent in zip(point, origin, spacing, reversed(shape), strict=True):
            index = (rational(value) - lower) / pitch
            if not 0 <= index <= extent - 1:
                raise ValueError("fibre endpoint outside the declared domain")
            base = math.floor(index)
            fraction = index - base
            options.append([(base, 1 - fraction), (base + 1, fraction)] if fraction else [(base, Fraction(1))])
        return [
            (int(np.ravel_multi_index((z, y, x), shape)), wx * wy * wz)
            for x, wx in options[0]
            for y, wy in options[1]
            for z, wz in options[2]
        ]

    fibres = grid.get("fibres", [])
    if "afv" in grid:
        fibres = afv_observations(directory, grid["afv"], fibres)
    for entry in fibres:
        if set(entry) - {"from_xyz", "to_xyz", "target", "weight", "group", "loss", "delta"}:
            raise ValueError("invalid fibre observation")
        terms = []
        if "from_xyz" in entry:
            terms.extend((i, str(-w)) for i, w in stencil(entry["from_xyz"]))
        terms.extend((i, str(w)) for i, w in stencil(entry["to_xyz"]))
        row = {k: v for k, v in entry.items() if k not in {"from_xyz", "to_xyz"}}
        row["terms"] = terms
        if robust:
            row.setdefault("loss", "square")
        observations.append(row)
    anchors = []
    if "ct" in grid:
        ct = grid["ct"]
        base = {"volume", "black", "exterior_faces", "anchor"}
        native = {"origin_xyz", "spacing_xyz"}
        if set(ct) not in (base, base | native):
            raise ValueError("CT anchors require hash-bound intensities and explicit exterior faces")
        if legacy:
            raise ValueError("legacy uses its median gauge and does not support CT hard anchors")
        intensities = load_grid_operand(directory, ct["volume"], intensity=True)
        if intensities.ndim != 3:
            raise ValueError("CT must be a ZYX volume")
        if native <= ct.keys():
            ct_origin = [rational(v) for v in ct["origin_xyz"]]
            ct_spacing = [rational(v) for v in ct["spacing_xyz"]]
            if len(ct_origin) != 3 or len(ct_spacing) != 3 or any(h <= 0 for h in ct_spacing):
                raise ValueError("invalid native CT origin or spacing")
            ct_axes = []
            for n, m, start, step, ref, pitch in zip(
                reversed(shape), reversed(intensities.shape), origin, spacing, ct_origin, ct_spacing, strict=True
            ):
                coordinates = [(start + i * step - ref) / pitch for i in range(n)]
                if any(not 0 <= index <= m - 1 for index in coordinates):
                    raise ValueError("native CT does not cover the declared field nodes")
                ct_axes.append([math.floor(index + Fraction(1, 2)) for index in coordinates])
        elif intensities.shape == shape:
            ct_axes = [range(n) for n in reversed(shape)]
        else:
            raise ValueError("CT shape differs from declared nodal grid")
        faces = {axis + end: (2 - i, j) for i, axis in enumerate("xyz") for j, end in enumerate(("_min", "_max"))}
        exterior = ct["exterior_faces"]
        if not isinstance(exterior, list) or not exterior or any(face not in faces for face in exterior):
            raise ValueError("invalid CT exterior face declaration")
        black, fixed = rational(ct["black"]), str(rational(ct["anchor"]))
        for flat, point in enumerate(np.ndindex(shape)):
            if any(
                point[axis] == (shape[axis] - 1 if last else 0) for axis, last in (faces[face] for face in exterior)
            ):
                native_point = tuple(indices[i] for indices, i in zip(reversed(ct_axes), point, strict=True))
                value = intensities[native_point]
                intensity = int(value) if intensities.dtype.kind in "iu" else ieee_rational(value)
                if intensity == black:
                    anchors.append([flat, fixed])
    return observations, anchors
