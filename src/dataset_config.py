"""Explicit dataset geometry and read-only sources; no scroll or host defaults."""

import json
import math
import sqlite3
from contextlib import closing
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from patch_check import sha256


def xyz(value, name, positive=False):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all() or (positive and (result <= 0).any()):
        raise ValueError(f"{name} must contain three finite {'positive ' if positive else ''}XYZ values")
    return result


def positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def exact_positive(value, name):
    represented = positive(value, name)
    if Fraction(represented) != Fraction(value):
        raise ValueError(f"{name} must be exactly representable in float64 for a field bound")
    return represented


def field_accuracy_options(settings, sheet_step):
    """Map a requested winding-coordinate bound to the solver's calibrated raw field units."""
    if "field_atol_turns" not in settings:
        return {}
    turns = exact_positive(settings["field_atol_turns"], "field_atol_turns")
    step = exact_positive(sheet_step, "sheet_step")
    raw = positive(turns * step, "field_atol in raw field units")
    if Fraction(raw) > Fraction(turns) * Fraction(step):
        raw = math.nextafter(raw, 0.0)
    return {"field_atol": positive(raw, "field_atol in raw field units")}


def field_bound_turns(bound, sheet_step):
    """Convert an upper bound without rounding the result below its exact ratio."""
    if bound is None or not math.isfinite(bound):
        return None
    bound, step = float(bound), float(sheet_step)
    turns = bound / step
    if not math.isfinite(turns):
        return None
    if Fraction(turns) * Fraction(step) < Fraction(bound):
        turns = math.nextafter(turns, math.inf)
    return turns if math.isfinite(turns) else None


def record_field_accuracy(info, settings, sheet_step):
    if "field_atol_turns" in settings:
        info["field_atol_turns"] = settings["field_atol_turns"]
        bound = info.get("field_error_bound")
        turns = field_bound_turns(bound, sheet_step)
        info["field_error_bound_turns"] = turns
        if info.get("converged"):
            raw = field_accuracy_options(settings, sheet_step)["field_atol"]
            if info.get("field_atol") != raw or turns is None or not 0 <= bound <= raw:
                raise ValueError("converged solver receipt lacks the requested finite field error bound")


def frame(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("an explicit nonempty coordinate frame is required")
    return value


def native_to_world(points, transform):
    points = np.asarray(points, dtype=float)
    scale = xyz(transform["scale_xyz"], "native scale", positive=True)
    offset = xyz(transform["offset_xyz"], "native offset")
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("native coordinates must be finite Nx3 XYZ points")
    return points * scale + offset


def _path(entry, base):
    value = entry["path"]
    if not isinstance(value, str) or not value:
        raise ValueError("source path must be a nonempty string")
    if not urlsplit(value).scheme:
        entry["path"] = str((base / value).resolve())
    if "sha256" in entry:
        digest = entry["sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("source sha256 must be a lowercase hexadecimal digest")


def _keys(value, allowed, name):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"unknown or invalid {name} fields")


def load_dataset(path):
    """Validate without loading volumes; relative paths belong to the JSON file."""
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    try:
        allowed = {
            "schema",
            "frame",
            "voxel_um",
            "grid",
            "sheet_step",
            "calibration",
            "afv",
            "sources",
            "prediction",
            "orientation",
            "solver",
            "constraints",
            "artifacts",
            "cache",
            "context",
        }
        if not isinstance(data, dict) or data.get("schema") != "winding-dataset-v1" or set(data) - allowed:
            raise ValueError("unsupported dataset schema or unknown configuration fields")
        sections = {
            "grid": {"origin_xyz", "spacing_xyz", "shape_zyx"},
            "afv": {"path", "sha256", "native_frame", "native_voxel_um", "scale_xyz", "offset_xyz"},
            "prediction": {
                "normal_encoding",
                "density_scale",
                "surface_threshold",
                "surface_scale",
                "material_weight",
                "background_weight",
            },
            "orientation": {"mode", "centerline"},
            "sources": {"ct", "surface", "nx", "ny", "nz", "density", "phase", "embedding", "winding_tiles"},
            "artifacts": {
                "split",
                "reference_field",
                "reference_metadata",
                "evaluation_case",
                "annotations",
                "certificate_plan",
                "legacy_certificate_plan",
                "sealed_certificate_plan",
                "whole_certificate_plan",
                "pilot_certificate_plan",
            },
            "context": {
                "calibration_ids",
                "split_seed",
                "black_value",
                "halo",
                "sweeps",
                "air_sheets_per_mm",
                "arrival_max_nodes_per_axis",
                "arrival_tolerance",
                "profile_step_mm",
                "label_z_range",
                "exterior_faces",
                "exterior_authority",
                "surface",
                "holdout",
            },
        }
        for name, keys in sections.items():
            if name in data:
                _keys(data[name], keys, name)
        if "arrival_tolerance" in data.get("context", {}):
            positive(data["context"]["arrival_tolerance"], "arrival_tolerance")
        for source in data.get("sources", {}).values():
            _keys(source, {"path", "sha256", "frame", "origin_xyz", "spacing_xyz", "missing_chunks"}, "source")
            if source.get("missing_chunks", "error") not in ("error", "fill_value"):
                raise ValueError("source missing_chunks must be error or fill_value")
        for entry in data.get("artifacts", {}).values():
            _keys(entry, {"path", "sha256", "frame"}, "artifact")
        if "centerline" in data.get("orientation", {}):
            _keys(data["orientation"]["centerline"], {"path", "sha256", "frame"}, "centerline")
        if "surface" in data.get("context", {}):
            _keys(
                data["context"]["surface"],
                {"seed_margin", "ct_padding_samples", "pitch_world", "depth_offsets_world", "mesh_step", "ct_window"},
                "surface settings",
            )
        if "holdout" in data.get("context", {}):
            _keys(
                data["context"]["holdout"],
                {
                    "buffer_world",
                    "margin_world",
                    "alignment_xyz",
                    "max_groups",
                    "max_group_voxels",
                    "max_total_voxels",
                    "development_boxes",
                    "development_z_context",
                },
                "holdout settings",
            )
        winding_constraint_keys = {
            "phase_pair_weight",
            "max_phase_span_turns",
            "embedding_pair_weight",
            "embedding_min_cosine",
            "afv_cut_min_cosine",
            "afv_cut_phase_turns",
        }
        setting_keys = {
            "solver": {"device", "rtol", "maxiter", "field_atol_turns"},
            "constraints": {
                "pair_weight",
                "pitch_mm",
                "trace_target",
                "fiber_limit",
                "pair_limit",
                *winding_constraint_keys,
            },
        }
        for group, keys in setting_keys.items():
            settings = data.get(group, {})
            if not isinstance(settings, dict) or set(settings) - keys:
                raise ValueError(f"unknown {group} settings")
            for key in (
                "rtol",
                "field_atol_turns",
                "pitch_mm",
                "trace_target",
                "max_phase_span_turns",
                "afv_cut_phase_turns",
            ):
                if key in settings:
                    positive(settings[key], key)
            if "max_phase_span_turns" in settings and settings["max_phase_span_turns"] > 6.0:
                raise ValueError("max_phase_span_turns must be <= 6.0")
            if "embedding_min_cosine" in settings and (
                type(settings["embedding_min_cosine"]) not in (int, float)
                or not np.isfinite(settings["embedding_min_cosine"])
                or not -1.0 < settings["embedding_min_cosine"] <= 1.0
            ):
                raise ValueError("embedding_min_cosine must lie in (-1, 1]")
            if "afv_cut_min_cosine" in settings and (
                type(settings["afv_cut_min_cosine"]) not in (int, float)
                or not np.isfinite(settings["afv_cut_min_cosine"])
                or not -1.0 <= settings["afv_cut_min_cosine"] <= 1.0
            ):
                raise ValueError("afv_cut_min_cosine must lie in [-1, 1]")
            for key in ("maxiter", "fiber_limit", "pair_limit"):
                if key in settings and (type(settings[key]) is not int or settings[key] < 1):
                    raise ValueError(f"{key} must be a positive integer")
            for key in ("pair_weight", "phase_pair_weight", "embedding_pair_weight"):
                if key in settings and (
                    type(settings[key]) not in (int, float) or not np.isfinite(settings[key]) or settings[key] < 0
                ):
                    raise ValueError(f"{key} must be finite and nonnegative")
            if "device" in settings and (not isinstance(settings["device"], str) or not settings["device"]):
                raise ValueError("device must be a nonempty string")
        declared_frame = frame(data["frame"])
        unit = positive(data["voxel_um"], "voxel_um")
        positive(data["sheet_step"], "sheet_step")
        if not isinstance(data["calibration"], str) or not data["calibration"].strip():
            raise ValueError("declare calibration provenance")
        grid = data["grid"]
        xyz(grid["origin_xyz"], "grid origin")
        xyz(grid["spacing_xyz"], "grid spacing", positive=True)
        shape = grid["shape_zyx"]
        if not isinstance(shape, list) or len(shape) != 3 or any(type(n) is not int or n < 2 for n in shape):
            raise ValueError("grid shape must contain three integer dimensions >=2 in ZYX order")
        afv = data["afv"]
        frame(afv["native_frame"])
        scale = xyz(afv["scale_xyz"], "AFV scale", positive=True)
        xyz(afv["offset_xyz"], "AFV offset")
        native_um = np.broadcast_to(np.asarray(afv["native_voxel_um"], dtype=float), (3,))
        if (
            not np.isfinite(native_um).all()
            or (native_um <= 0).any()
            or not np.allclose(native_um, scale * unit, rtol=1e-12, atol=0)
        ):
            raise ValueError("native voxel units disagree with native-to-world scale")
        _path(afv, path.parent)
        if not data.get("cache"):
            prediction = data["prediction"]
            encoding = prediction["normal_encoding"]
            if encoding not in ("hemisphere_xy", "signed_xyz", "winding_phase"):
                raise ValueError("unsupported normal encoding")
            positive(prediction["density_scale"], "density_scale")
            positive(prediction["material_weight"], "material_weight")
            positive(prediction["background_weight"], "background_weight")
            if "surface_scale" in prediction:
                positive(prediction["surface_scale"], "surface_scale")
            if not np.isfinite(prediction["surface_threshold"]):
                raise ValueError("surface threshold must be finite")
            if encoding != "winding_phase" and (set(data.get("constraints", {})) & winding_constraint_keys):
                raise ValueError("winding-model constraint settings require prediction.normal_encoding='winding_phase'")
            orientation = data["orientation"]
            if encoding == "winding_phase":
                has_tiles = "winding_tiles" in data["sources"]
                has_volume = {"surface", "nx", "ny", "nz", "phase"} <= data["sources"].keys()
                if "ct" not in data["sources"] or (not has_tiles and not has_volume):
                    raise ValueError("missing required observation source")
                if orientation["mode"] not in ("tile_sync", "radial", "provided"):
                    raise ValueError("unsupported orientation for winding_phase")
                if orientation["mode"] == "radial" or "centerline" in orientation:
                    centerline = orientation["centerline"]
                    if frame(centerline["frame"]) != declared_frame:
                        raise ValueError("centerline/world frames differ")
                    _path(centerline, path.parent)
            else:
                required = {"ct", "surface", "nx", "ny", "density"} | ({"nz"} if encoding == "signed_xyz" else set())
                if required - data["sources"].keys():
                    raise ValueError("missing required observation source")
                if orientation["mode"] == "radial":
                    centerline = orientation["centerline"]
                    if frame(centerline["frame"]) != declared_frame:
                        raise ValueError("centerline/world frames differ")
                    _path(centerline, path.parent)
                elif orientation["mode"] != "provided" or encoding != "signed_xyz":
                    raise ValueError("unsigned normals require an explicit radial orientation prior")
        else:
            cache = data["cache"]
            if set(cache) != {"target", "weights", "fixed", "metadata"} or any(
                "sha256" not in v for v in cache.values()
            ):
                raise ValueError("cache requires target/weights/fixed/metadata with SHA-256 identities")
            if "orientation" in data:
                orientation = data["orientation"]
                if orientation["mode"] == "radial" or (
                    orientation["mode"] == "tile_sync" and "centerline" in orientation
                ):
                    centerline = orientation["centerline"]
                    if frame(centerline["frame"]) != declared_frame:
                        raise ValueError("centerline/world frames differ")
                    _path(centerline, path.parent)
                elif orientation["mode"] not in ("provided", "tile_sync"):
                    raise ValueError("unsupported orientation")
        for source_name, source in data.get("sources", {}).items():
            if frame(source["frame"]) != declared_frame:
                raise ValueError("source/world frames differ")
            if source_name == "winding_tiles":
                if "origin_xyz" in source:
                    xyz(source["origin_xyz"], "source origin")
                if "spacing_xyz" in source:
                    xyz(source["spacing_xyz"], "source spacing", positive=True)
            else:
                xyz(source["origin_xyz"], "source origin")
                xyz(source["spacing_xyz"], "source spacing", positive=True)
            _path(source, path.parent)
        for group in ("artifacts", "cache"):
            for artifact in data.get(group, {}).values():
                _path(artifact, path.parent)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"incomplete or invalid dataset configuration: {exc}") from exc
    data["config_path"] = str(path)
    data["config_sha256"] = sha256(path)
    return data


def validate_afv(dataset, path=None):
    """Compare declared geometry with every available AFV metadata field."""
    declared = dataset["afv"]
    path = Path(path or declared["path"])
    actual = sha256(path)
    if declared.get("sha256", actual) != actual:
        raise ValueError("AFV hash mismatch")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"fibers", "blocks"} <= tables:
            raise ValueError("AFV is missing fibre/block tables")
        metadata = (
            {k: json.loads(v) for k, v in db.execute("SELECT key,value FROM metadata")} if "metadata" in tables else {}
        )
    if "complete" in metadata and metadata["complete"] is not True:
        raise ValueError("AFV is not marked complete")
    root = metadata.get("root", {})
    expected = dict(
        vc_open_data_coordinate_space=declared["native_frame"], coordinate_order="XYZ", coordinate_units="voxel"
    )
    for key, value in expected.items():
        if key in root and root[key] != value:
            raise ValueError(f"AFV coordinate metadata mismatch: {key}")
    if "voxel_size_mm" in root:
        units = np.broadcast_to(np.asarray(root["voxel_size_mm"], float), (3,))
        wanted = np.broadcast_to(np.asarray(declared["native_voxel_um"], float), (3,)) / 1000
        if not np.isfinite(units).all() or not np.allclose(units, wanted, rtol=1e-12, atol=0):
            raise ValueError("AFV native voxel units disagree with configuration")
    return dict(
        sha256=actual,
        native_frame=declared["native_frame"],
        metadata_fields_checked=sorted(set(root) & {*expected, "voxel_size_mm"}),
        unrecorded_coordinates_authority="caller-declared configuration",
    )


def mode_constraints(dataset, allowed, mode):
    controls = dataset.get("constraints", {})
    unsupported = set(controls) - set(allowed)
    if unsupported:
        raise ValueError(f"unsupported constraint settings for {mode}: {', '.join(sorted(unsupported))}")
    return controls


def observation_recipe(dataset):
    """Copy applicable declarations so a cache cannot silently override a request."""
    recipe = {name: deepcopy(dataset[name]) for name in ("prediction", "orientation") if name in dataset}
    sources = {name: source for name, source in dataset.get("sources", {}).items() if name != "ct"}
    if sources:
        recipe["sources"] = deepcopy(sources)
    return recipe


def artifact_path(dataset, name):
    """Resolve an already-normalized artifact and enforce its declared identity."""
    entry = dataset.get("artifacts", {}).get(name)
    if entry is None:
        return None
    path = Path(entry["path"])
    if entry.get("sha256") is not None and sha256(path) != entry["sha256"]:
        raise ValueError(f"artifact hash mismatch: {name}")
    if entry.get("frame", dataset["frame"]) != dataset["frame"]:
        raise ValueError(f"artifact frame mismatch: {name}")
    return path


def _zarr_chunk_policy(volume, policy):
    """Check missing payloads at the read, including on earlier Zarr 3 clients."""
    if policy == "error":
        from zarr.codecs import ShardingCodec

        # read_missing_chunks guards a missing storage key, but a present shard can
        # omit an inner chunk and return fill. Check the codec pipeline: Array.shards
        # also overlooks sharding combined with another codec.
        codecs = getattr(getattr(volume, "metadata", None), "codecs", ())
        if any(isinstance(codec, ShardingCodec) for codec in codecs):
            raise ValueError(
                "strict observation reads cannot verify inner chunks of sharded Zarr arrays; use an unsharded source"
            )
    if hasattr(getattr(volume, "config", None), "read_missing_chunks"):
        return volume.with_config({"read_missing_chunks": policy == "fill_value"})
    if policy == "fill_value":
        return volume  # This is the Zarr 3 default before per-array chunk policy.
    import zarr
    from zarr.storage import WrapperStore

    class StoredChunks(WrapperStore):
        @staticmethod
        def checked(key, payload):
            if payload is None and key.rsplit("/", 1)[-1] not in {
                ".zarray",
                ".zattrs",
                ".zgroup",
                ".zmetadata",
                "zarr.json",
            }:
                raise ValueError(f"missing Zarr observation chunk: {key}")
            return payload

        async def get(self, key, prototype, byte_range=None):
            return self.checked(key, await super().get(key, prototype, byte_range))

        async def get_partial_values(self, prototype, key_ranges):
            key_ranges = list(key_ranges)
            values = await super().get_partial_values(prototype, key_ranges)
            return [self.checked(key, value) for (key, _), value in zip(key_ranges, values, strict=True)]

    return zarr.open_array(store=StoredChunks(volume.store), path=volume.path, mode="r")


def open_source(source, *, require_stored_chunks=False):
    """Read a local NPY or declared Zarr array; validate supplied file identity."""
    path = source["path"]
    if source.get("sha256") is not None and sha256(path) != source["sha256"]:
        raise ValueError(f"source hash mismatch: {path}")
    if Path(path).suffix == ".npy":
        volume = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        import zarr

        volume = zarr.open(path, mode="r")
        policy = source.get("missing_chunks", "error" if require_stored_chunks else "fill_value")
        if policy not in ("error", "fill_value"):
            raise ValueError("source missing_chunks must be error or fill_value")
        if not isinstance(volume, np.ndarray) and (policy == "error" or "missing_chunks" in source):
            # Apply the source's policy only to this read handle.
            volume = _zarr_chunk_policy(volume, policy)
    if len(volume.shape) != 3 or np.dtype(volume.dtype).kind not in "biuf":
        raise ValueError("source must be a numeric ZYX volume")
    return volume
