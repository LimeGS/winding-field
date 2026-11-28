"""Prepare and score the Paris4 native-CT trace case without fitting to its annotated paths.

Use prepare with the crop directory to derive classical CLI observations and fitting
streamlines. Use freeze with a directory of external annotation JSONs, or use the
previously frozen selection. Use score with compare_schwarz_tiles.py's output.
The native L2 CT is 9.6 um/voxel. Trace paths are XYZ L0, 2.4 um/voxel. Source
manifests and the collection's documented coordinate transform bind these frames.
"""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def select(directory, origin_xyz, native_shape):
    """Include every archived trace intersecting this pre-existing CT crop."""
    traces = []
    population = sorted(directory.glob("*.json"))
    collection = hashlib.sha256()
    for path in population:
        j = read(path)
        collection.update(f"{path.name} {sha(path)}\n".encode())

        points = np.array(j["line_points"], dtype=float) / 4 - origin_xyz
        control = np.asarray([p["position"] for p in j["control_points"]], float) / 4 - origin_xyz

        def inside(p):
            return ((p >= 0) & (p <= np.array(native_shape)[::-1] - 1)).all(axis=1)

        here = points[inside(points)]
        if len(here) > 1:
            frame = j.get("vc_open_data_coordinate_space")
            manifest = [r.get("segment_to_next", {}).get("fiber_manifest") for r in j["control_points"]]
            manifests = {m for m in manifest if m}
            if (
                frame not in (None, "PHercParis4/20260411134726@L0")
                or not manifests
                or not all("PHercParis4-20260411134726" in m for m in manifests)
            ):
                raise ValueError("trace does not identify the matching Paris4 CT scan")
            traces.append(
                dict(
                    id=path.name,
                    source_sha256=sha(path),
                    indices_in_source_trace=np.flatnonzero(inside(points)).tolist(),
                    points_in_ct_xyz=here.tolist(),
                    operator_controls_in_ct_xyz=control[inside(control)].tolist(),
                )
            )
    return traces, len(population), collection.hexdigest()


def normals(ct, xyz):
    """Local structure-tensor principal direction inferred from native CT, independently of W."""
    grads = [gaussian_filter(ct.astype(np.float32), sigma=1, order=np.eye(3, dtype=int)[axis]) for axis in (2, 1, 0)]
    coords = xyz[:, ::-1].T
    st = np.empty((len(xyz), 3, 3))
    for i in range(3):
        for j in range(i + 1):
            value = gaussian_filter(grads[i] * grads[j], sigma=2)
            st[:, i, j] = st[:, j, i] = map_coordinates(value, coords, order=1)
    evals, vecs = np.linalg.eigh(st)
    return vecs[:, :, -1], (evals[:, -1] - evals[:, -2]) / np.maximum(evals[:, -1], 1e-20)


def all_scores(run, traces, stride):
    from winding_field import field

    with field.open_field(run) as f:
        shape = f.shape
        W, mask = f.read([0, 0, 0], shape)

    def sample(xyz):
        coords = (xyz / stride)[:, ::-1].T
        params = dict(order=1, mode="constant", prefilter=False)
        values = map_coordinates(W, coords, cval=np.nan, **params)
        valid = map_coordinates(mask.astype(float), coords, cval=0.0, **params) >= 1.0 - 1e-12
        return np.where(valid, values, np.nan)

    offsets = np.linspace(-12.0, 12.0, 97)
    curves = []
    crossing_ids = {}
    all_d = []
    all_e = []
    for name, xyz, controls, nrm, coherence in traces:
        # Freeze midpoint by archived vertex order; exclude it from evaluation.
        a = len(xyz) // 2
        anchor = sample(xyz[[a]])[0]
        chosen = np.flatnonzero(np.arange(len(xyz)) != a)
        value = sample(xyz[chosen])
        drift = np.abs(value - anchor)
        d = []
        for k in chosen:
            if not np.isfinite(value[np.searchsorted(chosen, k)]) or not np.isfinite(anchor) or coherence[k] < 0.2:
                continue
            # Measure displacement to a supported level crossing along the independently estimated CT normal.
            v = sample(xyz[k] + offsets[:, None] * nrm[k]) - anchor
            active = np.isfinite(v[:-1]) & np.isfinite(v[1:]) & (v[:-1] * v[1:] <= 0) & (v[1:] != v[:-1])
            idx = np.flatnonzero(active)
            if len(idx):
                roots = offsets[idx] - v[idx] * (offsets[idx + 1] - offsets[idx]) / (v[idx + 1] - v[idx])
                distance = float(min(abs(roots)))
                d.append(distance)
                crossing_ids[(name, int(k))] = distance
        accepted = drift[np.isfinite(drift)]
        curves.append(
            dict(
                id=name,
                vertices_in_crop=len(xyz),
                manual_control_points_in_crop=controls,
                anchor_index_in_crop=a,
                anchor_available=bool(np.isfinite(anchor)),
                eligible=len(chosen),
                covered=len(accepted),
                crossings=len(d),
                p95_drift_turns=float(np.percentile(accepted, 95)) if len(accepted) else None,
                p95_normal_distance_L2_vox=float(np.percentile(d, 95)) if d else None,
            )
        )
        all_d += d
        all_e.extend(accepted.tolist())
    n = sum(r["eligible"] for r in curves)
    return crossing_ids, dict(
        fibres=curves,
        eligible=n,
        covered=len(all_e),
        coverage=len(all_e) / n,
        p95_same_fibre_drift_turns=float(np.percentile(all_e, 95)) if all_e else None,
        crossing_count=len(all_d),
        crossing_coverage=len(all_d) / n,
        median_distance_L2_vox=float(np.median(all_d)) if all_d else None,
        p95_distance_L2_vox=float(np.percentile(all_d, 95)) if all_d else None,
    )


def ct_input(folder):
    receipt = read(folder / "RESULT.json")
    array = np.load(folder / "ct.npy", mmap_mode="r", allow_pickle=False)
    array_sha = hashlib.sha256(array.tobytes()).hexdigest()
    source = receipt["source"]
    if (
        "/PHercParis4/volumes/20260411134726-" not in source
        or not source.endswith("/2")
        or receipt["voxel_um"] != 9.6
        or array.dtype != np.uint8
        or list(array.shape) != receipt["shape_zyx"]
        or receipt["input_sha256"] != array_sha
    ):
        raise ValueError("CT identity, acquisition, resolution, shape, type or array SHA-256 differs")
    return receipt, array


def prepare(folder, output):
    import torch
    from winding_field import fibres, predict

    ct_meta, ct = ct_input(folder)
    pitch = ct_meta["voxel_um"]
    origin = (np.asarray(ct_meta["origin_zyx"])[::-1] * pitch).tolist()
    identity = dict(
        source=ct_meta["source"],
        origin_xyz=origin,
        spacing_xyz=[pitch] * 3,
        shape=list(ct.shape),
        level=2,
        metadata_sha256=sha(folder / "RESULT.json"),
        ct_npy_sha256=sha(folder / "ct.npy"),
        ct_array_sha256=ct_meta["input_sha256"],
    )
    # This adapter reads the archived Cartesian crop. The CLI computes its own threshold,
    # calibration, observations and fitting curves without seeing external trace annotations.
    volume = SimpleNamespace(
        shape=ct.shape,
        spacing_xyz=[pitch] * 3,
        origin_xyz=origin,
        identity=identity,
        dtype=ct.dtype,
        remote=False,
        sample=lambda indices: np.asarray(ct[np.ix_(*indices)]),
    )
    settings = dict(prediction="classical", stride=3, chunk=64, device="cpu", seed_stride=8)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    if predict.prepare(volume, output, settings)["status"] != "PREPARED":
        raise RuntimeError("incomplete CT preparation")
    if fibres.trace(output, settings)["status"] != "FIBRES_READY":
        raise RuntimeError("incomplete fitting traces")


def freeze(folder, archive, output):
    meta, ct = ct_input(folder)
    origin = np.asarray(meta["origin_zyx"])[::-1]
    traces, count, fingerprint = select(archive, origin, ct.shape)
    frozen = dict(
        schema="paris4-held-out-fibres-v1",
        source=meta["source"],
        ct_array_sha256=meta["input_sha256"],
        receipt_sha256=sha(folder / "RESULT.json"),
        origin_zyx=meta["origin_zyx"],
        shape_zyx=list(ct.shape),
        trace_frame="PHercParis4/20260411134726@L0",
        transform="XYZ L0/4 minus L2 crop origin XYZ",
        archive_files=count,
        sorted_filename_sha256_manifest_digest=fingerprint,
        traces=traces,
    )
    with output.open("x") as stream:
        json.dump(frozen, stream, allow_nan=False, separators=(",", ":"))


def score(folder, selection, comparison, output):
    case, ct = ct_input(folder)
    origin = np.array(case["origin_zyx"])[::-1]
    frozen = read(selection)
    if (
        frozen["schema"] != "paris4-held-out-fibres-v1"
        or frozen["ct_array_sha256"] != case["input_sha256"]
        or frozen["receipt_sha256"] != sha(folder / "RESULT.json")
        or frozen["source"] != case["source"]
        or frozen["origin_zyx"] != case["origin_zyx"]
        or frozen["shape_zyx"] != list(ct.shape)
    ):
        raise ValueError("trace selection and native CT receipt differ")
    traces = [
        (r["id"], np.array(r["points_in_ct_xyz"]), len(r["operator_controls_in_ct_xyz"])) for r in frozen["traces"]
    ]
    if not traces:
        raise ValueError("no overlapping archived traces")
    xyz = np.concatenate([x[1] for x in traces])
    nrm, coherence = normals(ct, xyz)
    parts = []
    i = 0
    for name, points, controls in traces:
        parts.append((name, points, controls, nrm[i : i + len(points)], coherence[i : i + len(points)]))
        i += len(points)
    result = read(comparison / "comparison.json")
    if (
        result["source"]["source"] != case["source"]
        or result["source"]["ct_array_sha256"] != case["input_sha256"]
        or result["source"]["origin_xyz"] != (origin * case["voxel_um"]).tolist()
    ):
        raise ValueError("compared candidates and CT/frame differ")
    stride = result["spacing_um"] / case["voxel_um"]
    summary = dict(
        archive_files=frozen["archive_files"],
        archive_sha256=frozen["sorted_filename_sha256_manifest_digest"],
        selection_sha256=sha(selection),
        source=case["source"],
        voxel_um=case["voxel_um"],
        ct_array_sha256=case["input_sha256"],
        input_receipt_sha256=sha(folder / "RESULT.json"),
        comparison_sha256=sha(comparison / "comparison.json"),
        script_sha256=sha(Path(__file__)),
        domain_zyx=ct.shape,
        origin_zyx=case["origin_zyx"],
        eligible_fibres=len(traces),
        recovered_manual_points=sum(x[2] for x in traces),
        vertices=sum(len(x[1]) for x in traces),
        protocol=dict(
            selection="all archived vertices within the inclusive CT node bounds; each fibre's geometric middle vertex by archived order anchors its own level and is excluded from scoring",
            geometry="nearest supported crossing at the anchor level within +/-12 native L2 voxels along the independent CT tensor normal; supported centre and coherence >=0.2; quarter-voxel samples",
            acquisition="operator control points with assisted interpolation; no between-sheet identities or labelled adjacent gaps",
        ),
    )
    common = None
    rows = {}
    for name in result["comparison"]:
        crossings, scores = all_scores(comparison / ("tiles-merged" if name == "tiles" else name), parts, stride)
        rows[name] = (crossings, scores)
        keys = set(crossings)
        common = keys if common is None else keys & common
    common = sorted(common)
    summary["scores"] = {}
    for name, (distances, scores) in rows.items():
        pooled = [distances[i] for i in common]
        scores.update(
            common_crossings=len(common),
            common_crossing_coverage=len(common) / scores["eligible"],
            common_median_distance_L2_vox=float(np.median(pooled)) if pooled else None,
            common_p95_distance_L2_vox=float(np.percentile(pooled, 95)) if pooled else None,
        )
        summary["scores"][name] = scores
    summary["common_crossing_indices"] = common
    with output.open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    for name, row in summary["scores"].items():
        print(name, {k: v for k, v in row.items() if k != "fibres"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_subparsers(dest="mode", required=True)
    for mode in ("prepare", "freeze", "score"):
        sub = modes.add_parser(mode)
        sub.add_argument("--ct-dir", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True, help="new path")
        if mode == "freeze":
            sub.add_argument("--traces", type=Path, required=True)
        if mode == "score":
            sub.add_argument("--selection", type=Path, required=True)
            sub.add_argument("--comparison", type=Path, required=True)
    args = ap.parse_args()
    if args.mode == "prepare":
        prepare(args.ct_dir, args.output)
    elif args.mode == "freeze":
        freeze(args.ct_dir, args.traces, args.output)
    else:
        score(args.ct_dir, args.selection, args.comparison, args.output)
