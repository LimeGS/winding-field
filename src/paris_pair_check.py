"""Offline pair receipts in declared frames; no fitting, GPU, network or clamping.

Usage: python paris_pair_check.py --field phi.npy --metadata phi.npy.json \
    --relwind relwind.json --output receipt.json [--csv pairs.csv]
Instead of --relwind, --pairs-json accepts an identifiable record list or
{"frame": "declared/world", "records": [...]}. Outputs must not already exist.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from dataset_config import frame as validate_frame
from patch_check import sample_field, sha256

IDENTITY = ("pair_id", "collection_id", "point_a_id", "point_b_id")


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) and not isinstance(value, bool) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _xyz(value):
    try:
        result = np.asarray(value, dtype=float)
        if result.shape == (3,):
            return result
    except (TypeError, ValueError):
        pass
    return np.full(3, np.nan)


def load_pair_records(path, zlo=None, zhi=None, *, min_dw=1, max_dw=None, context_margin=200, expected_frame=None):
    """Return (records, collection XYZ arrays, exclusions) from relative_windings.

    Optional explicit Z bounds are half-open; context_margin is in source world
    units. Positive winding differences are uncapped unless max_dw is supplied.
    IDs use SHA-256 of the collection and sorted endpoint IDs, not coordinates.
    Invalid labels are point exclusions; they never become winding zero.
    """
    if (
        (zlo is not None and _number(zlo) is None)
        or (zhi is not None and _number(zhi) is None)
        or (zlo is not None and zhi is not None and zlo >= zhi)
    ):
        raise ValueError("expected finite ordered optional Z bounds")
    if (
        _number(min_dw) is None
        or min_dw <= 0
        or _number(context_margin) is None
        or context_margin < 0
        or (max_dw is not None and (_number(max_dw) is None or max_dw < min_dw))
    ):
        raise ValueError("invalid winding range or context margin")
    data = json.loads(Path(path).read_text())
    declared_frame = validate_frame(data["frame"]) if "frame" in data else None
    if expected_frame is not None and declared_frame is not None and declared_frame != expected_frame:
        raise ValueError("pair manifest frame differs")
    records, colls, exclusions = [], {}, []
    for cid, collection in sorted(data["collections"].items()):
        points = []
        for pid, point in sorted(collection["points"].items()):
            xyz, wind = _xyz(point.get("p")), _number(point.get("wind_a"))
            if not np.isfinite(xyz).all():
                exclusions.append({"collection_id": cid, "point_id": pid, "reason": "invalid_coordinate"})
                continue
            points.append((pid, xyz, wind))
            if wind is None:
                reason = "missing_wind_label" if "wind_a" not in point else "nonfinite_wind_label"
                exclusions.append({"collection_id": cid, "point_id": pid, "reason": reason})
        if len(points) < 2:
            continue
        P = np.array([p for _, p, _ in points])
        if not (
            (zlo is None or (P[:, 2] >= zlo - context_margin).any())
            and (zhi is None or (P[:, 2] < zhi + context_margin).any())
        ):
            continue
        colls[cid] = P
        labelled = [p for p in points if p[2] is not None]
        for (aid, a, wa), (bid, b, wb) in itertools.combinations(labelled, 2):
            identity = json.dumps([cid, aid, bid], ensure_ascii=True, separators=(",", ":"))
            pair_id = hashlib.sha256(identity.encode()).hexdigest()
            dw = abs(wa - wb)
            reason = (
                "outside_z_range"
                if not ((zlo is None or min(a[2], b[2]) >= zlo) and (zhi is None or max(a[2], b[2]) < zhi))
                else "winding_difference_outside_declared_range"
                if dw < min_dw or (max_dw is not None and dw > max_dw)
                else None
            )
            if reason:
                exclusions.append(
                    {"pair_id": pair_id, "collection_id": cid, "point_a_id": aid, "point_b_id": bid, "reason": reason}
                )
                continue
            records.append(
                {
                    "pair_id": pair_id,
                    "collection_id": cid,
                    "point_a_id": aid,
                    "point_b_id": bid,
                    "a_xyz": a.tolist(),
                    "b_xyz": b.tolist(),
                    "wind_a": wa,
                    "wind_b": wb,
                    "dw": dw,
                }
            )
            if declared_frame is not None:
                records[-1]["frame"] = declared_frame
    return records, colls, exclusions


def load_support(metadata, path, shape, *, expected_file_sha256=None):
    """Verify every declared file/array digest before using a candidate support mask."""
    expected_file = [v for v in (expected_file_sha256, metadata.get("support_sha256")) if v is not None]
    expected_array = metadata.get("support_array_sha256")
    if path is None:
        if metadata.get("support") is not None or expected_file or expected_array is not None:
            raise ValueError("candidate requires an explicit support mask")
        return None
    support = np.load(path, mmap_mode="r", allow_pickle=False)
    if support.shape != tuple(shape) or support.dtype != np.bool_:
        raise ValueError("support must be a matching boolean array")
    if not expected_file and expected_array is None:
        raise ValueError("support needs a declared hash in metadata or --support-sha256")
    if expected_file and set(expected_file) != {sha256(path)}:
        raise ValueError("candidate support file hash mismatch")
    if expected_array is not None and hashlib.sha256(np.ascontiguousarray(support)).hexdigest() != expected_array:
        raise ValueError("candidate support array hash mismatch")
    return support


def support_path(metadata, sidecar, explicit=None):
    if explicit is not None:
        return explicit
    declared = metadata.get("support")
    if declared is None:
        return None
    if not isinstance(declared, str) or not declared:
        raise ValueError("support must name a mask file")
    return Path(sidecar).parent / declared


def score_pairs(field, metadata, records, margin=0, *, support=None):
    """Return JSON-safe rows and summaries; unavailable exact/errors remain None.

    Calibration/metadata errors abort the evaluation. Per-pair missing labels,
    coordinates or finite samples are retained as unavailable, never clipped.
    """
    field = np.asarray(field)
    step = _number(metadata.get("step"))
    if step is None or step <= 0:
        raise ValueError("calibration step must be positive and finite")
    frame = validate_frame(metadata.get("frame"))
    if (
        field.ndim != 3
        or not all(field.shape)
        or field.dtype.kind not in "fiu"
        or list(field.shape) != metadata.get("shape_zyx")
    ):
        raise ValueError("field shape/dtype does not match shape_zyx")
    if _number(margin) is None or margin < 0:
        raise ValueError("margin must be finite and nonnegative")
    if support is None and any(
        metadata.get(key) is not None for key in ("support", "support_sha256", "support_array_sha256")
    ):
        raise ValueError("candidate requires an explicit support mask")
    origin, spacing = _xyz(metadata.get("origin_xyz")), _xyz(metadata.get("spacing_xyz"))
    sample_field(field, np.empty((0, 3)), origin, spacing, margin, support=support)
    rows, seen = [], set()
    for record in records:
        if any(not isinstance(record.get(key), str) or not record[key] for key in IDENTITY):
            raise ValueError("every pair needs nonempty string identity fields")
        if record["pair_id"] in seen:
            raise ValueError(f"duplicate pair_id: {record['pair_id']}")
        seen.add(record["pair_id"])
        if record.get("frame", frame) != frame:
            raise ValueError("pair/field frames differ")
        xyz = np.array([_xyz(record.get("a_xyz")), _xyz(record.get("b_xyz"))])
        values = sample_field(field, xyz, origin, spacing, margin, support=support)
        coverage = {}
        for i, endpoint in enumerate(("a", "b")):
            grid = (xyz[i] - origin) / spacing
            if not np.isfinite(xyz[i]).all():
                status = "invalid_coordinate"
            elif (grid < 0).any() or (grid > np.array(field.shape[::-1]) - 1).any():
                status = "outside_domain"
            elif (grid < margin).any() or (grid > np.array(field.shape[::-1]) - 1 - margin).any():
                status = "inside_excluded_margin"
            else:
                status = "covered" if np.isfinite(values[i]) else "nonfinite_sample"
            coverage[endpoint] = status
        wa, wb, dw = [_number(record.get(key)) for key in ("wind_a", "wind_b", "dw")]
        row = {key: record[key] for key in IDENTITY}
        if "region_cluster_id" in record:
            row["region_cluster_id"] = record["region_cluster_id"]
        row.update(
            a_xyz=[_number(v) for v in xyz[0]],
            b_xyz=[_number(v) for v in xyz[1]],
            wind_a=wa,
            wind_b=wb,
            dw=dw,
            frame=frame,
            coverage=coverage,
            covered=all(v == "covered" for v in coverage.values()),
            status="unavailable",
            phi_a=_number(values[0]),
            phi_b=_number(values[1]),
            step=step,
            prediction_continuous=None,
            prediction_rounded=None,
            error_integer=None,
            error_continuous=None,
            signed_prediction=None,
            signed_exact=None,
            ordering_correct=None,
            exact=None,
            rounding_margin=None,
        )
        if (
            wa is None
            or wb is None
            or dw is None
            or dw < 0
            or not math.isclose(dw, abs(wb - wa), rel_tol=0, abs_tol=1e-9)
        ):
            row["status"] = "invalid_annotation"
        elif row["covered"]:
            signed = (float(values[1]) - float(values[0])) / step
            continuous = abs(signed)
            if not math.isfinite(continuous):
                row["status"] = "nonfinite_prediction"
            else:
                predicted = round(continuous)
                row.update(
                    prediction_continuous=continuous,
                    signed_prediction=signed,
                    signed_exact=round(signed) == wb - wa,
                    ordering_correct=bool(np.sign(signed) == np.sign(wb - wa)) if wa != wb else None,
                    prediction_rounded=predicted,
                    error_integer=predicted - dw,
                    error_continuous=continuous - dw,
                    exact=predicted == dw,
                    rounding_margin=abs(continuous - (math.floor(continuous) + 0.5)),
                    status="scored_exact"
                    if predicted == dw
                    else "scored_undercount"
                    if predicted < dw
                    else "scored_overcount",
                )
        rows.append(row)
    return rows, summarize_rows(rows)


def summarize_rows(rows):
    """All-eligible micro and per-collection summaries; no independent-pair CI."""
    rows = list(rows)
    if len({row["pair_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate pair_id in receipts")

    def reduce(items):
        scored = [r for r in items if r["exact"] is not None]
        correct = sum(r["exact"] is True for r in scored)
        errors = np.array([r["error_continuous"] for r in scored], dtype=float)
        if not np.isfinite(errors).all():
            raise ValueError("scored receipts require finite continuous errors")
        absolute = np.abs(errors)
        stats = {key: None for key in ("mean_signed", "mae", "abs_p50", "abs_p90", "abs_p95", "max_abs")}
        if len(errors):
            stats.update(
                mean_signed=float(errors.mean()),
                mae=float(absolute.mean()),
                max_abs=float(absolute.max()),
                **{f"abs_p{q}": float(np.percentile(absolute, q)) for q in (50, 90, 95)},
            )
        return {
            "status": "EVALUATED" if scored else "NOT_EVALUATED",
            "eligible": len(items),
            "covered": sum(r["covered"] for r in items),
            "scored": len(scored),
            "correct": correct,
            "incorrect": len(scored) - correct,
            "signed_exact": sum(r.get("signed_exact") is True for r in scored),
            "signed_scored": sum(r.get("signed_exact") is not None for r in scored),
            "ordering_correct": sum(r.get("ordering_correct") is True for r in scored),
            "ordering_scored": sum(r.get("ordering_correct") is not None for r in scored),
            "unavailable": len(items) - len(scored),
            "micro_accuracy_all_eligible": correct / len(items) if items else None,
            "micro_accuracy_scored": correct / len(scored) if scored else None,
            "coverage_fraction": sum(r["covered"] for r in items) / len(items) if items else None,
            "continuous_errors": stats,
            "statuses": dict(sorted(Counter(r["status"] for r in items).items())),
        }

    result = reduce(rows)
    collections = defaultdict(list)
    for row in rows:
        collections[row["collection_id"]].append(row)
    result["per_collection"] = {key: reduce(values) for key, values in sorted(collections.items())}
    macro = [c["micro_accuracy_all_eligible"] for c in result["per_collection"].values()]
    result["collection_macro_accuracy_all_eligible"] = float(np.mean(macro)) if macro else None
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--support", type=Path, help="explicit candidate support mask")
    parser.add_argument("--support-sha256", help="expected support file SHA-256")
    parser.add_argument("--metadata-sha256", help="expected SHA-256 of the metadata file")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--relwind", type=Path)
    source.add_argument("--pairs-json", type=Path)
    parser.add_argument("--zlo", type=float)
    parser.add_argument("--zhi", type=float)
    parser.add_argument("--min-dw", type=float, default=1)
    parser.add_argument("--max-dw", type=float)
    parser.add_argument("--margin", type=float, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args(argv)
    outputs = [args.output] + ([args.csv] if args.csv else [])
    if len({p.resolve() for p in outputs}) != len(outputs):
        raise ValueError("JSON and CSV outputs must differ")
    for path in outputs:
        if path.exists():
            raise FileExistsError(path)
    metadata_hash = sha256(args.metadata)
    if args.metadata_sha256 and args.metadata_sha256 != metadata_hash:
        raise ValueError("metadata file SHA-256 mismatch")
    meta = json.loads(args.metadata.read_text())
    field_hash = sha256(args.field)
    if meta.get("field_sha256") is not None and meta["field_sha256"] != field_hash:
        raise ValueError("field SHA-256 differs from metadata")
    if args.relwind:
        records, _, exclusions = load_pair_records(
            args.relwind, args.zlo, args.zhi, min_dw=args.min_dw, max_dw=args.max_dw, expected_frame=meta["frame"]
        )
    else:
        data = json.loads(args.pairs_json.read_text())
        if isinstance(data, dict):
            if data.get("frame") != meta["frame"]:
                raise ValueError("pair manifest frame differs")
            records = data["records"]
        else:
            records = data
        exclusions = []
    field = np.load(args.field, mmap_mode="r", allow_pickle=False)
    mask_path = support_path(meta, args.metadata, args.support)
    mask = load_support(meta, mask_path, field.shape, expected_file_sha256=args.support_sha256)
    rows, summary = score_pairs(field, meta, records, args.margin, support=mask)
    receipt = {
        "schema_version": 1,
        "frame": meta["frame"],
        "field": str(args.field),
        "field_sha256": field_hash,
        "metadata": meta,
        "metadata_sha256": metadata_hash,
        "support_sha256": sha256(mask_path) if mask_path is not None else None,
        "pairs_source": str(args.relwind or args.pairs_json),
        "pairs_source_sha256": sha256(args.relwind or args.pairs_json),
        "evaluator_sha256": sha256(__file__),
        "sampler_sha256": sha256(Path(__file__).with_name("patch_check.py")),
        "selection": {"zlo": args.zlo, "zhi": args.zhi, "dw": [args.min_dw, args.max_dw]}
        if args.relwind
        else "explicit_records",
        "margin_grid_voxels": args.margin,
        "rounding": "Python round: ties to even",
        "exclusions": exclusions,
        "rows": rows,
        "summary": summary,
    }
    text = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    with args.output.open("x") as handle:
        handle.write(text)
    if args.csv:
        with args.csv.open("x", newline="") as handle:
            keys = list(dict.fromkeys(key for row in rows for key in row)) or list(IDENTITY)
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        key: json.dumps(value, allow_nan=False) if isinstance(value, (dict, list)) else value
                        for key, value in row.items()
                    }
                )
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
