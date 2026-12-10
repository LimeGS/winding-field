"""Configured observations sampled on an explicit physical grid.

The historical module name is retained; no dataset is selected implicitly.
"""

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common import arclength, decode_lasagna_normals, load_fibers
from dataset_config import artifact_path, native_to_world, observation_recipe, open_source, validate_afv
from field_accuracy import _require_gradual_underflow
from patch_check import sha256
from physical_grid import _node_indices, _read_crop, _sample_axes, _source_crop, grid_shape, sample_volume


def _orient_axes(normals, axes_zyx, cp, *, unsigned=False):
    z, y, x = axes_zyx
    cx = np.interp(z, cp[:, 2], cp[:, 0])[:, None, None]
    cy = np.interp(z, cp[:, 2], cp[:, 1])[:, None, None]
    dot = normals[..., 0] * (x[None, None, :] - cx) + normals[..., 1] * (y[None, :, None] - cy)
    # On the radial tie-plane, equivalent antipodal equatorial encodings still need one sign.
    reverse = dot < 0
    if unsigned:
        negative = (normals[..., 0] < 0) | ((normals[..., 0] == 0) & (normals[..., 1] < 0))
        reverse |= (dot == 0) & (normals[..., 2] == 0) & negative
    return np.where(reverse[..., None], -normals, normals)


def orient_radial(normals, origin_xyz, spacing_xyz, umbilicus):
    cp = umbilicus[np.argsort(umbilicus[:, 2])]
    axes = [origin_xyz[2 - i] + np.arange(n) * spacing_xyz[2 - i] for i, n in enumerate(normals.shape[:3])]
    return _orient_axes(normals, axes, cp)


@dataclass
class _ComponentGrid:
    source: dict
    volume: object
    origin: np.ndarray
    spacing: np.ndarray
    indices: list
    lower: list
    upper: list

    def world_bounds(self, at):
        return [o + x * h for x, o, h in zip(at, self.origin, self.spacing)]


def _staggered_directors(dataset, origin, spacing, shape, cp, receipts):
    """Pair native samples only at shared knots or across a verified constant partner stencil."""
    dest = [origin[i] + np.arange(n) * spacing[i] for i, n in zip((2, 1, 0), shape)]
    grids = []
    for name in ("nx", "ny"):
        source = dataset["sources"][name]
        volume = open_source(source)
        start, h = (np.asarray(source[key], float)[::-1] for key in ("origin_xyz", "spacing_xyz"))
        indices = [_node_indices(x, o, delta) for x, o, delta in zip(dest, start, h)]
        if any(x[0] < 0 or x[-1] > size - 1 for x, size in zip(indices, volume.shape)):
            raise ValueError("requested grid extends outside source support")
        grids.append(
            _ComponentGrid(
                source,
                volume,
                start,
                h,
                indices,
                [np.floor(x).astype(np.intp) for x in indices],
                [np.ceil(x).astype(np.intp) for x in indices],
            )
        )
    crops = []
    origins = []
    partner_bounds = []
    for grid, partner in zip(grids, reversed(grids)):
        # Read the halo needed to check native cells surrounding the partner's corners.
        left = [
            np.floor(_node_indices(x, o, h)).astype(np.intp)
            for x, o, h in zip(partner.world_bounds(partner.lower), grid.origin, grid.spacing)
        ]
        right = [
            np.ceil(_node_indices(x, o, h)).astype(np.intp)
            for x, o, h in zip(partner.world_bounds(partner.upper), grid.origin, grid.spacing)
        ]
        partner_bounds.append((left, right))
        lo = np.maximum(0, [min(x[0], y[0]) for x, y in zip(grid.lower, left)])
        hi = np.minimum(grid.volume.shape, [max(x[-1], y[-1]) + 1 for x, y in zip(grid.upper, right)])
        crop = _read_crop(grid.volume, lo, hi, grid.spacing[::-1], receipts)
        receipts[-1].update(
            url=grid.source["path"], frame=grid.source["frame"], source_origin_xyz=grid.source["origin_xyz"]
        )
        crops.append(crop)
        origins.append(lo)

    def at(axes, node):
        return np.array([a[i] for a, i in zip(axes, node)])

    def region(k, low, high):
        return crops[k][tuple(slice(i, j + 1) for i, j in zip(low - origins[k], high - origins[k]))]

    result = np.empty((*shape, 3), np.float32)
    for node in np.ndindex(*shape):
        lower = [at(grid.lower, node) for grid in grids]
        upper = [at(grid.upper, node) for grid in grids]
        matched = all(
            np.array_equal(grids[0].world_bounds(bound[0]), grids[1].world_bounds(bound[1])) for bound in (lower, upper)
        )
        for k, grid in enumerate(grids):
            other = 1 - k
            left, right = (at(axes, node) for axes in partner_bounds[other])
            if np.any(left < origins[other]) or np.any(right >= origins[other] + crops[other].shape):
                continue
            ancillary = region(other, left, right)
            if not matched and not np.all(ancillary == ancillary.flat[0]):
                continue
            primary = region(k, lower[k], upper[k])
            paired = ancillary if matched else np.broadcast_to(ancillary.flat[0], primary.shape)
            raw = (primary, paired) if k == 0 else (paired, primary)
            normals = decode_lasagna_normals(*raw)
            if not np.isfinite(normals).all():
                raise ValueError("nonfinite sampled hemisphere normal")
            if np.all(normals == normals[0, 0, 0]):
                world = [x[i : i + 1] for x, i in zip(dest, node)]
                result[node] = _orient_axes(normals[:1, :1, :1], world, cp, unsigned=True)[0, 0, 0]
            else:
                native = [
                    o + np.arange(i, j + 1) * delta
                    for o, delta, i, j in zip(grid.origin, grid.spacing, lower[k], upper[k])
                ]
                aligned = _orient_axes(normals, native, cp, unsigned=True)
                weights = [
                    np.array([1 - t, t]) if hi > lo else np.ones(1)
                    for t, lo, hi in zip(at(grid.indices, node) - lower[k], lower[k], upper[k])
                ]
                result[node] = np.einsum("i,j,k,ijkm->m", *weights, aligned)
            break
        else:
            raise ValueError(
                "ambiguous staggered hemisphere components at requested point; supply co-registered nx/ny grids"
            )
    return result


def _hemisphere_normals(dataset, origin, spacing, shape, cp, receipts):
    """Decode and orient joint samples before interpolating physical directors."""
    components = [dataset["sources"][key] for key in ("nx", "ny")]
    if any(source["frame"] != dataset["frame"] for source in components):
        raise ValueError("source and dataset frames differ")
    cp = cp[np.argsort(cp[:, 2])]
    start0, start1 = (np.asarray(s["origin_xyz"]) for s in components)
    h0, h1 = (np.asarray(s["spacing_xyz"]) for s in components)
    offset = _node_indices(start0, start1, h1)
    if not np.array_equal(h0, h1) or not np.array_equal(offset, np.rint(offset)):
        result = _staggered_directors(dataset, origin, spacing, shape, cp, receipts)
        norms = np.linalg.norm(result, axis=-1, keepdims=True)
        np.divide(result, norms, out=result, where=norms > 0)
        return result

    sources = []
    axes = [origin[2 - i] + np.arange(n) * spacing[2 - i] for i, n in enumerate(shape)]
    lower, upper = [], []
    for source in components:
        src_h, src_origin = (np.asarray(source[k])[::-1] for k in ("spacing_xyz", "origin_xyz"))
        crop, indices, lo = _source_crop(
            open_source(source), origin, spacing, shape, src_h[::-1], src_origin[::-1], receipts
        )
        receipts[-1].update(url=source["path"], frame=source["frame"], source_origin_xyz=source["origin_xyz"])
        if crop.dtype.kind == "f" and crop.dtype.itemsize not in (4, 8):
            crop = crop.astype(np.float32)
        sources.append((crop, src_h, src_origin, lo))
        lower.append([o + (a + np.floor(i)) * h for o, a, i, h in zip(src_origin, lo, indices, src_h)])
        upper.append([o + (a + np.ceil(i)) * h for o, a, i, h in zip(src_origin, lo, indices, src_h)])
    choices = []
    for dest, left0, left1, right0, right1 in zip(axes, *lower, *upper):
        left = np.maximum(left0, left1)
        right = np.minimum(right0, right1)
        if np.array_equal(left, right):
            choices.append([(left, np.ones_like(left))])
        else:
            t = np.divide(dest - left, right - left, out=np.zeros_like(left), where=right > left)
            choices.append([(left, 1 - t), (right, t)])
    result = np.zeros((*shape, 3), np.float32)
    for corner in itertools.product(*choices):
        world_axes = [entry[0] for entry in corner]
        wz, wy, wx = [entry[1] for entry in corner]
        local_axes = [
            tuple(
                np.clip(_node_indices(p, o, h) - a, 0, size - 1)
                for p, o, h, a, size in zip(world_axes, start, scale, low, crop.shape)
            )
            for crop, scale, start, low in sources
        ]
        # Decode one plane at a time, avoiding a full native-volume vector or tensor field.
        for z in np.flatnonzero(wz):
            channels = [
                _sample_axes(source[0], (ind[0][z : z + 1], *ind[1:]), 1) for source, ind in zip(sources, local_axes)
            ]
            if any(not np.isfinite(channel).all() for channel in channels):
                raise ValueError("nonfinite sampled hemisphere normal")
            normals = decode_lasagna_normals(*channels)
            physical = (world_axes[0][z : z + 1], *world_axes[1:])
            oriented = _orient_axes(normals, physical, cp, unsigned=True)[0]
            result[z] += oriented * (wz[z] * wy[:, None] * wx)[..., None]
    norms = np.linalg.norm(result, axis=-1, keepdims=True)
    if not np.isfinite(norms).all():
        raise ValueError("nonfinite sampled hemisphere normal")
    # A cancelling radial orientation supplies no gradient direction.
    np.divide(result, norms, out=result, where=norms > 0)
    return result


def contiguous_inside(points, lo, hi):
    keep = np.isfinite(points).all(1) & (points >= lo).all(1) & (points < hi).all(1)
    borders = np.diff(np.r_[False, keep, False].astype(np.int8))
    return [points[a:b] for a, b in zip(np.flatnonzero(borders == 1), np.flatnonzero(borders == -1)) if b - a >= 2]


def sample_source(dataset, name, origin, spacing, shape, *, order=1, receipts=None, start_zyx=(0, 0, 0)):
    source = dataset["sources"][name]
    if source["frame"] != dataset["frame"]:
        raise ValueError("source and dataset frames differ")
    result = sample_volume(
        open_source(source, require_stored_chunks=name == "ct"),
        origin,
        spacing,
        shape,
        source["spacing_xyz"],
        source["origin_xyz"],
        order=order,
        receipts=receipts,
        dtype=None if name == "ct" and order == 0 else np.float32,
        start_zyx=start_zyx,
    )
    if receipts is not None:
        receipts[-1].update(url=source["path"], frame=source["frame"], source_origin_xyz=source["origin_xyz"])
        if name == "ct" and Path(source["path"]).suffix != ".npy":
            receipts[-1]["missing_chunks"] = source.get("missing_chunks", "error")
    return result


def black_value(dataset):
    value = dataset.get("context", {}).get("black_value", 0)
    if type(value) not in (int, float) or (type(value) is float and not np.isfinite(value)):
        raise ValueError("black_value must be a finite numeric CT value")
    return value


def black_mask(values, background):
    """Match the declared numeric code without rounding either side to fit."""
    _require_gradual_underflow()
    if isinstance(background, np.generic):
        background = background.item()
    if values.dtype.kind in "biu":
        integer = int(background)
        limits = (0, 1) if values.dtype.kind == "b" else (np.iinfo(values.dtype).min, np.iinfo(values.dtype).max)
        if integer != background or not limits[0] <= integer <= limits[1]:
            return np.zeros(values.shape, bool)
        return values == values.dtype.type(integer)

    # NumPy can cast a scalar to the array dtype before comparing; e.g. an
    # FP32 zero would then match a tiny, nonzero FP64 background declaration.
    try:
        with np.errstate(over="ignore", under="ignore"):
            code = values.dtype.type(background)
    except OverflowError:
        return np.zeros(values.shape, bool)
    if not np.isfinite(code) or code.as_integer_ratio() != background.as_integer_ratio():
        return np.zeros(values.shape, bool)
    return values == code


def exterior_faces(dataset):
    """Return only caller-declared exterior faces; a crop boundary is not evidence."""
    context = dataset.get("context", {})
    names = context.get("exterior_faces", [])
    known = {
        f"{axis}_{side}": (2 - i, 0 if side == "min" else -1) for i, axis in enumerate("xyz") for side in ("min", "max")
    }
    if (
        not isinstance(names, list)
        or any(not isinstance(n, str) or n not in known for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("invalid declared exterior faces")
    if names and (not isinstance(context.get("exterior_authority"), str) or not context["exterior_authority"].strip()):
        raise ValueError("exterior faces require explicit provenance in exterior_authority")
    return [known[name] for name in names]


def load_paris_box(
    lo_xyz, hi_xyz, spacing, afv_path=None, *, dataset, fiber_limit=None, pair_limit=None, shape_zyx=None
):
    afv_identity = validate_afv(dataset, afv_path) if afv_path is not None else None
    split_path = artifact_path(dataset, "split") if afv_path is not None else None
    train = None
    if split_path is not None:
        from evaluation_split import validate_fibre_split

        split = json.loads(split_path.read_text())
        validate_fibre_split(split, afv_identity["sha256"])
        train = {r["fibre_id"] for r in split["fibres"] if r["split"] == "train"}
    controls = dataset.get("constraints", {})
    fiber_limit = controls.get("fiber_limit", 400) if fiber_limit is None else fiber_limit
    pair_limit = controls.get("pair_limit", 2000) if pair_limit is None else pair_limit
    if type(fiber_limit) is not int or fiber_limit < 1 or type(pair_limit) is not int or pair_limit < 1:
        raise ValueError("positive integer fibre and pair limits required")

    lo, hi = np.asarray(lo_xyz, float), np.asarray(hi_xyz, float)
    h = np.broadcast_to(np.asarray(spacing, float), (3,)).copy()
    shape = grid_shape(lo, hi, h, shape_zyx)
    receipts = []

    def grab(name, order=1):
        return sample_source(dataset, name, lo, h, shape, order=order, receipts=receipts)

    prediction = dataset["prediction"]
    centerline_sha = None
    cp = None
    if "centerline" in dataset.get("orientation", {}):
        centerline = dataset["orientation"]["centerline"]
        centerline_sha = sha256(centerline["path"])
        if centerline.get("sha256", centerline_sha) != centerline_sha or centerline["frame"] != dataset["frame"]:
            raise ValueError("centerline identity or frame mismatch")
        cp = json.loads(Path(centerline["path"]).read_text())["control_points"]
        cp = np.array([[p["x"], p["y"], p["z"]] for p in cp], dtype=float)
        if cp.ndim != 2 or cp.shape[1] != 3 or len(cp) < 2 or not np.isfinite(cp).all():
            raise ValueError("centerline must contain at least two finite XYZ points")
    winding_meta = None
    if prediction["normal_encoding"] == "hemisphere_xy":
        if centerline_sha is None:
            raise ValueError("hemisphere normals require a radial orientation prior")
        normals = _hemisphere_normals(dataset, lo, h, shape, cp, receipts)
        density = grab("density") * prediction["density_scale"]
    elif prediction["normal_encoding"] == "signed_xyz":
        nx, ny = grab("nx"), grab("ny")
        density = grab("density") * prediction["density_scale"]
        normals = np.stack([nx, ny, grab("nz")], axis=-1)
        del nx, ny
        norm = np.linalg.norm(normals, axis=-1, keepdims=True)
        if (norm <= 0).any():
            raise ValueError("signed normals require nonzero observations")
        normals /= norm
        if centerline_sha is not None:
            normals = orient_radial(normals, lo, h, cp)
    elif prediction["normal_encoding"] == "winding_phase":
        from winding_surface_observations import assemble_winding_observations

        target, weight, winding_meta = assemble_winding_observations(
            dataset, lo, h, shape, centerline_cp=cp, receipts=receipts
        )
    else:
        raise ValueError("unsupported normal encoding")
    if winding_meta is None:
        if (density < 0).any():
            raise ValueError("density must be nonnegative")
        if prediction["normal_encoding"] == "hemisphere_xy" and ((density > 0) & ~normals.any(axis=-1)).any():
            raise ValueError("positive density has an undefined orientation after hemisphere directors cancel")
        target = normals.astype(np.float32) * density[..., None]
        del normals, density
        det = grab("surface", order=0) > prediction["surface_threshold"]
        weight = np.where(det, prediction["material_weight"], prediction["background_weight"]).astype(np.float32)
    pairs = []
    used_fibres = set()
    if afv_path:
        transform = dataset["afv"]
        scale, offset = np.asarray(transform["scale_xyz"]), np.asarray(transform["offset_xyz"])
        bb = dict(
            zip(
                ("x0", "x1", "y0", "y1", "z0", "z1"),
                np.stack([(lo - offset) / scale, (hi - offset) / scale], 1).ravel().tolist(),
            )
        )
        fibers = load_fibers(str(afv_path), bb, clip=False)
        if train is not None:
            fibers = [(fid, p) for fid, p in fibers if fid in train]
        rng = np.random.default_rng(0)
        for fid, P in fibers[:fiber_limit]:
            for run in contiguous_inside(native_to_world(P, transform), lo, hi):
                s = arclength(run, dataset["voxel_um"] / 1000)
                for _ in range(8):
                    i, j = rng.integers(0, len(run), 2)
                    indices = np.rint((run[[i, j]] - lo) / h).astype(int)[:, ::-1]
                    if (indices < 0).any() or (indices >= np.asarray(shape)).any() or abs(s[j] - s[i]) < 0.3:
                        continue
                    a, b = np.ravel_multi_index(indices.T, shape)
                    if a != b and len(pairs) < pair_limit:
                        pairs.append((int(a), int(b)))
                        used_fibres.add(int(fid))
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    meta = dict(
        frame=dataset["frame"],
        voxel_um=dataset["voxel_um"],
        origin_xyz=lo.tolist(),
        spacing_xyz=h.tolist(),
        shape_zyx=list(shape),
        source_receipts=receipts,
        normal_encoding=prediction["normal_encoding"],
        prediction_parameters=dict(prediction),
        observation_config=observation_recipe(dataset),
        normal_orientation=dataset["orientation"]["mode"],
        density_units="raw_field_per_declared_world_unit",
        source_sha256=sha256(__file__),
        umbi_sha256=centerline_sha,
        dataset_config_sha256=dataset["config_sha256"],
        native_to_world={k: dataset["afv"][k] for k in ("scale_xyz", "offset_xyz")},
        afv_sha256=afv_identity["sha256"] if afv_identity is not None else None,
        afv_identity=afv_identity,
        constraint_pairs=len(pairs),
        constraint_fibre_ids=sorted(used_fibres),
        fibre_split_sha256=sha256(split_path) if split_path is not None else None,
        split_assignment_sha256=split["manifest_sha256"] if split_path is not None else None,
        fibre_limit=fiber_limit,
        pair_limit=pair_limit,
    )
    if winding_meta is not None:
        meta["winding_observations"] = winding_meta
    return target, weight, pairs, meta


def sample_surface_probability(dataset, origin, spacing, shape):
    """Sample surface probability in [0, 1] from surface source or synchronized winding tiles."""
    from winding_surface_observations import sample_surface_probability as _sample_prob

    return _sample_prob(dataset, origin, spacing, shape)


def save_field(path, field, metadata, info, step=1, *, pilot_candidate=False):
    """Publish without invalidating a solver's declared float32/float64 precision.

    Legacy receipts without dtype retain float32 output only for lossless casts;
    a lossy export requires a newly verified receipt, never an inherited PASS.
    """
    path = Path(path)
    if path.exists() or Path(str(path) + ".json").exists():
        raise FileExistsError(path)
    comparison = (
        pilot_candidate
        and info.get("local_solves_converged") is True
        and info.get("kind") == "assembled_field_against_global_free_equations"
    )
    if (not info["converged"] and not comparison) or not np.isfinite(field).all() or not np.isfinite(step) or step <= 0:
        raise ValueError("cannot publish unconverged/nonfinite/uncalibrated field")
    field = np.asarray(field)
    dtype = info.get("dtype", "float32")
    if dtype not in ("float32", "float64") or field.dtype.kind not in "biuf":
        raise ValueError("cannot publish unsupported field precision")
    if "dtype" in info and field.dtype != np.dtype(dtype):
        raise ValueError("field dtype differs from solver receipt precision")
    with np.errstate(over="ignore", invalid="ignore"):
        stored = field.astype(dtype, copy=False)
        lossless = np.isfinite(stored).all() and np.array_equal(stored.astype(field.dtype), field)
    if not lossless:
        raise ValueError("lossy precision export cannot inherit solver convergence")
    metadata = {**metadata, "step": float(step), "solver": info}
    if comparison and not info["converged"]:
        if info.get("reason") == "anchor_precision":
            metadata["field_status"] = "provisional_anchor_precision"
        elif info.get("field_accuracy_converged") is False:
            metadata["field_status"] = "provisional_field_accuracy_above_tolerance"
        else:
            metadata["field_status"] = "provisional_global_residual_above_tolerance"
    json.dumps(metadata, allow_nan=False)  # reject bad receipts before publishing array bytes
    np.save(path, stored)
    metadata["field_sha256"] = sha256(path)
    Path(str(path) + ".json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return metadata
