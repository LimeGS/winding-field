"""Winding-surface model observation ingestion, Z2 sign synchronization, and constraints."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter, map_coordinates

from constraint_templates import StencilConstraints
from dataset_config import _zarr_chunk_policy, frame, open_source, positive, xyz
from field_constraints import QuadraticConstraints, pair_constraints
from patch_check import sha256
from physical_grid import constraint_stencils, grid_shape, sample_volume

WINDING_MODEL_CONSTRAINTS = frozenset(
    {
        "phase_pair_weight",
        "max_phase_span_turns",
        "embedding_pair_weight",
        "embedding_min_cosine",
        "afv_cut_min_cosine",
        "afv_cut_phase_turns",
    }
)


@dataclass
class WindingTile:
    """In-memory oriented winding-surface crop in world XYZ / ZYX array coordinates."""

    tile_id: str
    origin_xyz: NDArray[np.float64]
    spacing_xyz: NDArray[np.float64]
    shape_zyx: tuple[int, int, int]
    surface_prob: NDArray[np.float32]
    normal_xyz: NDArray[np.float32]
    phase: NDArray[np.float64]
    embedding: NDArray[np.float32] | None
    feather: NDArray[np.float32]
    grad_phi_xyz: NDArray[np.float64]
    sha256: str | None = None

    @property
    def high_xyz(self) -> NDArray[np.float64]:
        return self.origin_xyz + (np.asarray(self.shape_zyx[::-1], dtype=np.float64) - 1.0) * self.spacing_xyz


def _strict_json(text: str, label: str) -> dict[str, Any]:
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate {label} field: {key}")
            result[key] = value
        return result

    def no_nonfinite(token: str) -> Any:
        raise ValueError(f"nonfinite constant in {label}: {token}")

    data = json.loads(text, object_pairs_hook=no_duplicates, parse_constant=no_nonfinite)
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a JSON object")
    return data


def _check_sha256_hex(digest: Any, label: str) -> str:
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"{label} must be a lowercase 64-hex SHA-256 digest")
    return digest


def _check_shape_zyx(raw: Any, label: str) -> tuple[int, int, int]:
    if not isinstance(raw, list) or len(raw) != 3 or any(type(v) is not int or v < 2 for v in raw):
        raise ValueError(f"{label} must contain three integer dimensions >= 2 in ZYX order")
    return int(raw[0]), int(raw[1]), int(raw[2])


def tile_feather_weights(shape_zyx: Sequence[int]) -> NDArray[np.float32]:
    """Separable interior border ramp in (0, 1] for smooth overlap blending."""
    shape = tuple(int(v) for v in shape_zyx)
    if len(shape) != 3 or any(v < 2 for v in shape):
        raise ValueError("tile shape must contain three integer dimensions >= 2")
    factors = []
    for n in shape:
        ramp = min(16.0, max(1.0, float(n) / 4.0))
        coord = np.arange(n, dtype=np.float64)
        edge = np.minimum(coord + 0.5, float(n) - 0.5 - coord)
        factors.append(np.clip(edge / ramp, 1e-3, 1.0))
    return (factors[0][:, None, None] * factors[1][None, :, None] * factors[2][None, None, :]).astype(np.float32)


def orient_tile_normals_to_phase(
    normal_xyz: ArrayLike,
    phase: ArrayLike,
    surface_prob: ArrayLike,
    spacing_xyz: Sequence[float],
) -> tuple[NDArray[np.float32], NDArray[np.float64]]:
    """Flip per-voxel unsigned/noisy unit normals inside a crop to align with +grad(phase)."""
    n_raw = np.asarray(normal_xyz, dtype=np.float64)
    phi = np.asarray(phase, dtype=np.float64)
    prob = np.asarray(surface_prob, dtype=np.float64)
    h = xyz(spacing_xyz, "tile spacing", positive=True)
    if phi.ndim != 3 or any(v < 2 for v in phi.shape):
        raise ValueError("phase must be a 3D ZYX array with dimensions >= 2")
    if prob.shape != phi.shape or n_raw.shape != (*phi.shape, 3):
        raise ValueError("tile normal/phase/surface_prob shapes disagree")
    if not (np.isfinite(n_raw).all() and np.isfinite(phi).all() and np.isfinite(prob).all()):
        raise ValueError("tile arrays must be finite")
    if (prob < -1e-6).any() or (prob > 1.0 + 1e-6).any():
        raise ValueError("surface_prob values must lie in [0, 1]")

    hz, hy, hx = float(h[2]), float(h[1]), float(h[0])
    gz, gy, gx = np.gradient(phi, hz, hy, hx)
    grad_phi_xyz = np.stack((gx, gy, gz), axis=-1)
    smooth_grad = gaussian_filter(grad_phi_xyz, sigma=(1.0, 1.0, 1.0, 0.0), mode="nearest")

    norms = np.linalg.norm(n_raw, axis=-1, keepdims=True)
    unit_n = np.divide(n_raw, np.maximum(norms, 1e-12), out=np.zeros_like(n_raw), where=norms > 1e-8)

    dot = np.sum(unit_n * smooth_grad, axis=-1)
    fallback_score = float(np.sum(np.maximum(prob, 1e-3) * dot))
    fallback_sign = 1.0 if fallback_score >= 0.0 else -1.0
    sign = np.where(np.abs(dot) > 1e-6, np.where(dot >= 0.0, 1.0, -1.0), fallback_sign)
    aligned = (unit_n * sign[..., None]).astype(np.float32)
    return aligned, grad_phi_xyz


def _canonical_channel_last(
    array: NDArray[Any], shape_zyx: tuple[int, int, int], expected_c: int | None, name: str
) -> NDArray[Any]:
    if array.ndim != 4:
        raise ValueError(f"{name} must be a 4D array")
    if array.shape[:3] == shape_zyx:
        out = array
    elif array.shape[1:] == shape_zyx:
        out = np.moveaxis(array, 0, -1)
    else:
        raise ValueError(f"{name} shape {array.shape} does not match tile ZYX shape {shape_zyx}")
    if expected_c is not None and out.shape[-1] != expected_c:
        raise ValueError(f"{name} must have {expected_c} channels, got {out.shape[-1]}")
    if expected_c is None and out.shape[-1] < 2:
        raise ValueError(f"{name} embedding dimension must be >= 2")
    return out


def load_winding_tiles_manifest(source: dict[str, Any], *, expected_frame: str | None = None) -> dict[str, Any]:
    """Load and SHA-verify a winding-tiles-v1 manifest and every tile archive."""
    manifest_path = Path(source["path"]).resolve()
    actual = sha256(manifest_path)
    if source.get("sha256") is not None and actual != source["sha256"]:
        raise ValueError(f"winding_tiles manifest hash mismatch: {manifest_path}")
    manifest = _strict_json(manifest_path.read_text(), "winding_tiles manifest")
    allowed = {"schema", "frame", "voxel_um", "spacing_xyz", "tiles", "model", "checkpoint_sha256", "ct_sha256"}
    if manifest.get("schema") != "winding-tiles-v1" or set(manifest) - allowed:
        raise ValueError("unsupported winding_tiles manifest schema or unknown keys")
    declared_frame = frame(manifest["frame"])
    if expected_frame is not None and declared_frame != expected_frame:
        raise ValueError("winding_tiles manifest frame differs from dataset frame")
    source_frame = source.get("frame")
    if source_frame is not None and frame(source_frame) != declared_frame:
        raise ValueError("winding_tiles source frame differs from manifest frame")
    voxel_um = positive(manifest["voxel_um"], "manifest voxel_um")
    default_spacing = xyz(manifest["spacing_xyz"], "manifest spacing_xyz", positive=True)
    if "spacing_xyz" in source and not np.allclose(
        xyz(source["spacing_xyz"], "source spacing", positive=True), default_spacing, rtol=1e-12, atol=0.0
    ):
        raise ValueError("winding_tiles source spacing disagrees with manifest spacing")
    raw_tiles = manifest.get("tiles")
    if not isinstance(raw_tiles, list) or not raw_tiles:
        raise ValueError("winding_tiles manifest must contain a nonempty list of tiles")

    seen_ids: set[str] = set()
    normalized_tiles: list[dict[str, Any]] = []
    tile_allowed = {"id", "path", "sha256", "origin_xyz", "shape_zyx", "spacing_xyz"}
    tile_required = {"id", "path", "sha256", "origin_xyz", "shape_zyx"}
    for entry in raw_tiles:
        if not isinstance(entry, dict) or tile_required - entry.keys() or set(entry) - tile_allowed:
            raise ValueError("invalid winding tile entry")
        tid = entry["id"]
        if not isinstance(tid, str) or not tid.strip() or tid in seen_ids:
            raise ValueError("tile id must be a unique nonempty string")
        seen_ids.add(tid)
        digest = _check_sha256_hex(entry["sha256"], f"tile {tid} sha256")
        tile_path = (manifest_path.parent / str(entry["path"])).resolve()
        if sha256(tile_path) != digest:
            raise ValueError(f"tile hash mismatch: {tid}")
        tile_origin = xyz(entry["origin_xyz"], f"tile {tid} origin_xyz")
        tile_shape = _check_shape_zyx(entry["shape_zyx"], f"tile {tid} shape_zyx")
        tile_spacing = (
            xyz(entry["spacing_xyz"], f"tile {tid} spacing_xyz", positive=True)
            if "spacing_xyz" in entry
            else default_spacing.copy()
        )
        normalized_tiles.append(
            dict(
                id=tid,
                path=str(tile_path),
                sha256=digest,
                origin_xyz=tile_origin.tolist(),
                spacing_xyz=tile_spacing.tolist(),
                shape_zyx=list(tile_shape),
            )
        )
    return dict(
        schema="winding-tiles-v1",
        frame=declared_frame,
        voxel_um=voxel_um,
        spacing_xyz=default_spacing.tolist(),
        manifest_path=str(manifest_path),
        manifest_sha256=actual,
        tiles=normalized_tiles,
        model=manifest.get("model"),
        checkpoint_sha256=manifest.get("checkpoint_sha256"),
    )


def load_tile_arrays(entry: dict[str, Any]) -> WindingTile:
    """Read and validate one tile NPZ archive and align normals to +grad(phase)."""
    path = Path(entry["path"])
    if entry.get("sha256") is not None and sha256(path) != entry["sha256"]:
        raise ValueError(f"tile hash mismatch: {entry.get('id', path)}")
    shape = _check_shape_zyx(list(entry["shape_zyx"]), "tile shape_zyx")
    spacing = xyz(entry["spacing_xyz"], "tile spacing_xyz", positive=True)
    origin = xyz(entry["origin_xyz"], "tile origin_xyz")
    with np.load(path, allow_pickle=False) as data:
        files = set(data.files)
        prob_key = "surface_prob" if "surface_prob" in files else ("band_p" if "band_p" in files else None)
        norm_key = "normal_xyz" if "normal_xyz" in files else ("normal" if "normal" in files else None)
        if prob_key is None or norm_key is None or "phase" not in files:
            raise ValueError(f"tile {entry.get('id', path)} missing surface_prob, normal_xyz, or phase")
        prob = np.asarray(data[prob_key], dtype=np.float32)
        if prob.ndim == 4 and prob.shape[0] == 1:
            prob = prob[0]
        if prob.shape != shape:
            raise ValueError(f"tile {entry.get('id', path)} surface_prob shape mismatch")
        phase = np.asarray(data["phase"], dtype=np.float64)
        if phase.ndim == 4 and phase.shape[0] == 1:
            phase = phase[0]
        if phase.shape != shape:
            raise ValueError(f"tile {entry.get('id', path)} phase shape mismatch")
        raw_normals = _canonical_channel_last(np.asarray(data[norm_key], dtype=np.float64), shape, 3, "normal_xyz")
        emb: NDArray[np.float32] | None = None
        if "embedding" in files:
            raw_emb = _canonical_channel_last(np.asarray(data["embedding"], dtype=np.float32), shape, None, "embedding")
            if not np.isfinite(raw_emb).all():
                raise ValueError("tile embedding must be finite")
            enorm = np.linalg.norm(raw_emb.astype(np.float64), axis=-1, keepdims=True)
            emb = np.divide(
                raw_emb.astype(np.float64),
                np.maximum(enorm, 1e-12),
                out=np.zeros_like(raw_emb, dtype=np.float64),
                where=enorm > 1e-6,
            ).astype(np.float32)
    prob = np.clip(prob, 0.0, 1.0)
    aligned_n, grad_phi = orient_tile_normals_to_phase(raw_normals, phase, prob, spacing)
    return WindingTile(
        tile_id=str(entry["id"]),
        origin_xyz=origin,
        spacing_xyz=spacing,
        shape_zyx=shape,
        surface_prob=prob,
        normal_xyz=aligned_n,
        phase=phase,
        embedding=emb,
        feather=tile_feather_weights(shape),
        grad_phi_xyz=grad_phi,
        sha256=entry.get("sha256"),
    )


def _open_4d_source(source: dict[str, Any], *, require_stored_chunks: bool = False) -> Any:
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
            volume = _zarr_chunk_policy(volume, policy)
    if len(volume.shape) != 4 or np.dtype(volume.dtype).kind not in "biuf":
        raise ValueError("4D embedding source must be a numeric 4D volume")
    return volume


def _sample_tile_overlap(
    tile: WindingTile, ov_lo: NDArray[np.float64], ov_h: NDArray[np.float64], ov_shape: tuple[int, int, int]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    prob = sample_volume(
        tile.surface_prob, ov_lo, ov_h, ov_shape, tile.spacing_xyz, tile.origin_xyz, order=1, dtype=np.float64
    )
    phase = sample_volume(
        tile.phase, ov_lo, ov_h, ov_shape, tile.spacing_xyz, tile.origin_xyz, order=1, dtype=np.float64
    )
    feather = sample_volume(
        tile.feather, ov_lo, ov_h, ov_shape, tile.spacing_xyz, tile.origin_xyz, order=1, dtype=np.float64
    )
    normal = np.stack(
        [
            sample_volume(
                tile.normal_xyz[..., ax],
                ov_lo,
                ov_h,
                ov_shape,
                tile.spacing_xyz,
                tile.origin_xyz,
                order=1,
                dtype=np.float64,
            )
            for ax in range(3)
        ],
        axis=-1,
    )
    n_norm = np.linalg.norm(normal, axis=-1, keepdims=True)
    np.divide(normal, np.maximum(n_norm, 1e-12), out=normal, where=n_norm > 1e-8)
    return prob, normal, phase, feather


def compute_overlap_coupling(tile_i: WindingTile, tile_j: WindingTile) -> float:
    """Compute signed Z2 affinity J_ij on the intersection of two overlapping tiles."""
    ov_lo = np.maximum(tile_i.origin_xyz, tile_j.origin_xyz)
    ov_hi = np.minimum(tile_i.high_xyz, tile_j.high_xyz)
    if (ov_hi <= ov_lo).any():
        return 0.0
    ov_h = np.maximum(tile_i.spacing_xyz, tile_j.spacing_xyz)
    n_xyz = np.floor((ov_hi - ov_lo) / ov_h + 1e-9).astype(int) + 1
    for axis in range(3):
        while n_xyz[axis] >= 2 and ov_lo[axis] + (n_xyz[axis] - 1) * ov_h[axis] > ov_hi[axis]:
            n_xyz[axis] -= 1
    if (n_xyz < 2).any():
        return 0.0
    ov_shape = (int(n_xyz[2]), int(n_xyz[1]), int(n_xyz[0]))
    p_i, n_i, phi_i, w_i = _sample_tile_overlap(tile_i, ov_lo, ov_h, ov_shape)
    p_j, n_j, phi_j, w_j = _sample_tile_overlap(tile_j, ov_lo, ov_h, ov_shape)

    mass = w_i * w_j * p_i * p_j
    total_mass = float(np.sum(mass))
    if total_mass <= 1e-6:
        return 0.0
    a_norm = float(np.sum(mass * np.sum(n_i * n_j, axis=-1)) / total_mass)

    wt = mass / total_mass
    mu_i = float(np.sum(wt * phi_i))
    mu_j = float(np.sum(wt * phi_j))
    di = phi_i - mu_i
    dj = phi_j - mu_j
    var_i = float(np.sum(wt * di * di))
    var_j = float(np.sum(wt * dj * dj))
    if var_i > 1e-4 and var_j > 1e-4:
        r_phi = float(np.sum(wt * di * dj) / math.sqrt(var_i * var_j))
        agreement = 0.5 * a_norm + 0.5 * r_phi
    else:
        agreement = a_norm
    return total_mass * agreement


def _solve_component_z2(couplings: dict[tuple[int, int], float], nodes: list[int]) -> NDArray[np.int8]:
    idx_map = {node: pos for pos, node in enumerate(nodes)}
    k = len(nodes)
    if k == 1:
        return np.ones(1, dtype=np.int8)

    # 1. Deterministic Maximum Spanning Tree baseline ordered by (-|J_ij|, i, j).
    edges = sorted(
        ((i, j, j_val) for (i, j), j_val in couplings.items() if i in idx_map and j in idx_map and j_val != 0.0),
        key=lambda item: (-abs(item[2]), item[0], item[1]),
    )
    adj: list[list[tuple[int, float]]] = [[] for _ in range(k)]
    for i, j, j_val in edges:
        a, b = idx_map[i], idx_map[j]
        adj[a].append((b, j_val))
        adj[b].append((a, j_val))

    parent = list(range(k))

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    tree_adj: list[list[tuple[int, int]]] = [[] for _ in range(k)]
    for i, j, j_val in edges:
        a, b = idx_map[i], idx_map[j]
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            rel = 1 if j_val >= 0.0 else -1
            tree_adj[a].append((b, rel))
            tree_adj[b].append((a, rel))

    sigma_mst = np.zeros(k, dtype=np.int8)
    sigma_mst[0] = 1
    stack = [0]
    while stack:
        u = stack.pop()
        for v, rel in tree_adj[u]:
            if sigma_mst[v] == 0:
                sigma_mst[v] = np.int8(sigma_mst[u] * rel)
                stack.append(v)

    # 2. Spectral rounding candidate.
    mat = np.zeros((k, k), dtype=np.float64)
    for i, j, j_val in edges:
        a, b = idx_map[i], idx_map[j]
        mat[a, b] = j_val
        mat[b, a] = j_val
    deg = np.sum(np.abs(mat), axis=1)
    inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    norm_mat = mat * (inv_sqrt[:, None] * inv_sqrt[None, :])
    if k <= 256:
        _, evecs = eigh(norm_mat)
        vec = evecs[:, -1]
    else:
        vec = sigma_mst.astype(np.float64) / math.sqrt(k)
        shifted = norm_mat + np.eye(k, dtype=np.float64)
        for _ in range(64):
            vec = shifted @ vec
            norm = float(np.linalg.norm(vec))
            if norm <= 1e-15:
                break
            vec /= norm
    sigma_spec = np.where(vec >= 0.0, 1, -1).astype(np.int8)

    def energy(sig: NDArray[np.int8]) -> float:
        s = sig.astype(np.float64)
        return float(0.5 * (s @ mat @ s))

    best = sigma_mst if energy(sigma_mst) >= energy(sigma_spec) else sigma_spec

    # 3. Deterministic 1-flip local polish.
    while True:
        fields = mat @ best.astype(np.float64)
        gains = -2.0 * best.astype(np.float64) * fields
        best_pos = int(np.argmax(gains))
        if gains[best_pos] <= 1e-12:
            break
        best[best_pos] = np.int8(-best[best_pos])
    if best[0] < 0:
        best = -best
    return best


def _tile_radial_flux(tile: WindingTile, cp: NDArray[np.float64]) -> float:
    z_axis = tile.origin_xyz[2] + np.arange(tile.shape_zyx[0], dtype=np.float64) * tile.spacing_xyz[2]
    y_axis = tile.origin_xyz[1] + np.arange(tile.shape_zyx[1], dtype=np.float64) * tile.spacing_xyz[1]
    x_axis = tile.origin_xyz[0] + np.arange(tile.shape_zyx[2], dtype=np.float64) * tile.spacing_xyz[0]
    cx = np.interp(z_axis, cp[:, 2], cp[:, 0])[:, None, None]
    cy = np.interp(z_axis, cp[:, 2], cp[:, 1])[:, None, None]
    dx = x_axis[None, None, :] - cx
    dy = y_axis[None, :, None] - cy
    r_xy = np.hypot(dx, dy)
    ux = np.divide(dx, np.maximum(r_xy, 1e-12), out=np.zeros_like(r_xy), where=r_xy > 1e-8)
    uy = np.divide(dy, np.maximum(r_xy, 1e-12), out=np.zeros_like(r_xy), where=r_xy > 1e-8)
    n = tile.normal_xyz.astype(np.float64)
    weight = tile.feather.astype(np.float64) * tile.surface_prob.astype(np.float64)
    return float(np.sum(weight * (n[..., 0] * ux + n[..., 1] * uy)))


def synchronize_tile_signs(
    tiles: Sequence[WindingTile],
    *,
    centerline_cp: NDArray[np.float64] | None = None,
    mode: str = "tile_sync",
    pairwise_couplings: dict[tuple[int, int], float] | None = None,
) -> tuple[NDArray[np.int8], dict[str, Any]]:
    """Solve per-tile Z2 sign flips across overlapping tiles and record frustration audit."""
    m = len(tiles)
    if m == 0:
        raise ValueError("at least one winding tile is required for sign synchronization")
    if mode == "provided":
        signs = np.ones(m, dtype=np.int8)
        couplings = (
            dict(pairwise_couplings)
            if pairwise_couplings is not None
            else {
                (i, j): val
                for i in range(m)
                for j in range(i + 1, m)
                if (val := compute_overlap_coupling(tiles[i], tiles[j])) != 0.0
            }
        )
        total_w = float(sum(abs(v) for v in couplings.values()))
        frustrated = sum(1 for (i, j), v in couplings.items() if v * int(signs[i]) * int(signs[j]) < 0.0)
        satisfied_w = float(sum(abs(v) for (i, j), v in couplings.items() if v * int(signs[i]) * int(signs[j]) >= 0.0))
        return signs, dict(
            tile_count=m,
            overlap_edges=len(couplings),
            connected_components=1 if m == 1 else len({0}),
            total_affinity_weight=total_w,
            satisfied_affinity_weight=satisfied_w,
            frustrated_edges=int(frustrated),
            frustrated_edge_fraction=float(frustrated / len(couplings)) if couplings else 0.0,
            frustrated_weight_fraction=float((total_w - satisfied_w) / total_w) if total_w > 0.0 else 0.0,
            global_gauge_authority="provided",
            tile_signs={tiles[idx].tile_id: int(signs[idx]) for idx in range(m)},
        )

    couplings = (
        {
            (int(min(i, j)), int(max(i, j))): float(val)
            for (i, j), val in pairwise_couplings.items()
            if i != j and float(val) != 0.0
        }
        if pairwise_couplings is not None
        else {
            (i, j): val
            for i in range(m)
            for j in range(i + 1, m)
            if (val := compute_overlap_coupling(tiles[i], tiles[j])) != 0.0
        }
    )

    neighbors: list[list[int]] = [[] for _ in range(m)]
    for i, j in couplings:
        neighbors[i].append(j)
        neighbors[j].append(i)

    visited = [False] * m
    components: list[list[int]] = []
    for root in range(m):
        if visited[root]:
            continue
        comp = []
        queue = [root]
        visited[root] = True
        while queue:
            u = queue.pop(0)
            comp.append(u)
            for v in sorted(neighbors[u]):
                if not visited[v]:
                    visited[v] = True
                    queue.append(v)
        components.append(sorted(comp))

    cp_sorted = centerline_cp[np.argsort(centerline_cp[:, 2])] if centerline_cp is not None else None
    signs = np.ones(m, dtype=np.int8)
    for comp in components:
        comp_signs = _solve_component_z2(couplings, comp)
        if cp_sorted is not None:
            flux = sum(int(s) * _tile_radial_flux(tiles[node], cp_sorted) for node, s in zip(comp, comp_signs))
            if flux < 0.0:
                comp_signs = -comp_signs
        for node, s in zip(comp, comp_signs):
            signs[node] = s

    total_w = float(sum(abs(v) for v in couplings.values()))
    frustrated_edges = 0
    satisfied_w = 0.0
    for (i, j), val in couplings.items():
        if val * float(signs[i]) * float(signs[j]) >= 0.0:
            satisfied_w += abs(val)
        else:
            frustrated_edges += 1
    authority = "centerline_majority_radial_flux" if cp_sorted is not None else "component_first_tile"
    audit = dict(
        tile_count=m,
        overlap_edges=len(couplings),
        connected_components=len(components),
        total_affinity_weight=total_w,
        satisfied_affinity_weight=satisfied_w,
        frustrated_edges=int(frustrated_edges),
        frustrated_edge_fraction=float(frustrated_edges / len(couplings)) if couplings else 0.0,
        frustrated_weight_fraction=float((total_w - satisfied_w) / total_w) if total_w > 0.0 else 0.0,
        global_gauge_authority=authority,
        tile_signs={tiles[idx].tile_id: int(signs[idx]) for idx in range(m)},
    )
    return signs, audit


def _subbox_intersection(
    tile_lo: NDArray[np.float64],
    tile_hi: NDArray[np.float64],
    grid_lo: NDArray[np.float64],
    grid_h: NDArray[np.float64],
    grid_shape_zyx: tuple[int, int, int],
) -> tuple[slice, ...] | None:
    slices = []
    for zyx_axis in range(3):
        xyz_axis = 2 - zyx_axis
        n = grid_shape_zyx[zyx_axis]
        lo_idx = max(0, int(math.ceil((tile_lo[xyz_axis] - grid_lo[xyz_axis]) / grid_h[xyz_axis] - 1e-12)))
        while lo_idx < n and grid_lo[xyz_axis] + lo_idx * grid_h[xyz_axis] < tile_lo[xyz_axis]:
            lo_idx += 1
        hi_idx = min(n - 1, int(math.floor((tile_hi[xyz_axis] - grid_lo[xyz_axis]) / grid_h[xyz_axis] + 1e-12)))
        while hi_idx >= 0 and grid_lo[xyz_axis] + hi_idx * grid_h[xyz_axis] > tile_hi[xyz_axis]:
            hi_idx -= 1
        if lo_idx > hi_idx:
            return None
        slices.append(slice(lo_idx, hi_idx + 1))
    return tuple(slices)


def load_centerline_points(dataset: dict[str, Any]) -> NDArray[np.float64] | None:
    """Validate and return configured centerline XYZ control points if declared."""
    orientation = dataset.get("orientation", {})
    if "centerline" not in orientation:
        return None
    centerline = orientation["centerline"]
    centerline_sha = sha256(centerline["path"])
    if centerline.get("sha256", centerline_sha) != centerline_sha or centerline["frame"] != dataset["frame"]:
        raise ValueError("centerline identity or frame mismatch")
    cp = json.loads(Path(centerline["path"]).read_text())["control_points"]
    points = np.array([[p["x"], p["y"], p["z"]] for p in cp], dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("centerline must contain at least two finite XYZ points")
    return points


def tiles_from_volume_sources(
    dataset: dict[str, Any],
    origin_xyz: ArrayLike,
    spacing_xyz: ArrayLike,
    shape_zyx: Sequence[int],
    *,
    receipts: list[dict[str, Any]] | None = None,
) -> tuple[list[WindingTile], dict[str, Any]]:
    """Build a single physical tile from stitched volume sources (surface, nx, ny, nz, phase, [embedding])."""
    sources = dataset["sources"]
    lo = xyz(origin_xyz, "origin_xyz")
    h = xyz(spacing_xyz, "spacing_xyz", positive=True)
    shape = _check_shape_zyx(list(shape_zyx), "shape_zyx")
    hi = lo + (np.asarray(shape[::-1], dtype=np.float64) - 1.0) * h

    phase_src = sources["phase"]
    p_origin = xyz(phase_src["origin_xyz"], "phase origin_xyz")
    p_spacing = xyz(phase_src["spacing_xyz"], "phase spacing_xyz", positive=True)
    phase_vol = open_source(phase_src)

    # Read covering native indices on the phase grid with a 2-voxel halo when available.
    lo_idx = np.maximum(0, np.floor((lo - p_origin) / p_spacing).astype(int)[::-1] - 2)
    hi_idx = np.minimum(
        np.asarray(phase_vol.shape, dtype=int), np.ceil((hi - p_origin) / p_spacing).astype(int)[::-1] + 3
    )
    dims = [int(v) for v in (hi_idx - lo_idx)]
    if len(dims) != 3 or any(v < 2 for v in dims):
        raise ValueError("requested grid extends outside phase volume support")
    crop_shape: tuple[int, int, int] = (dims[0], dims[1], dims[2])
    crop_origin = p_origin + lo_idx[::-1].astype(np.float64) * p_spacing

    def grab_on_tile(name: str, dtype: Any = np.float64) -> NDArray[Any]:
        src = sources[name]
        if src["frame"] != dataset["frame"]:
            raise ValueError("source and dataset frames differ")
        vol = open_source(src)
        return sample_volume(
            vol,
            crop_origin,
            p_spacing,
            crop_shape,
            src["spacing_xyz"],
            src["origin_xyz"],
            order=1,
            receipts=receipts,
            dtype=dtype,
        )

    surface_scale = float(dataset["prediction"].get("surface_scale", 1.0))
    prob = np.clip(grab_on_tile("surface", np.float64) * surface_scale, 0.0, 1.0).astype(np.float32)
    phase = grab_on_tile("phase", np.float64)
    normals = np.stack(
        [grab_on_tile("nx", np.float64), grab_on_tile("ny", np.float64), grab_on_tile("nz", np.float64)], axis=-1
    )

    emb: NDArray[np.float32] | None = None
    if "embedding" in sources:
        emb_src = sources["embedding"]
        if emb_src["frame"] != dataset["frame"]:
            raise ValueError("embedding source and dataset frames differ")
        emb_vol = _open_4d_source(emb_src)
        if (
            emb_vol.shape[:3] == tuple(phase_vol.shape)
            and tuple(emb_src["origin_xyz"]) == tuple(phase_src["origin_xyz"])
            and tuple(emb_src["spacing_xyz"]) == tuple(phase_src["spacing_xyz"])
        ):
            sl = tuple(slice(int(a), int(b)) for a, b in zip(lo_idx, hi_idx))
            raw_emb = np.asarray(emb_vol[sl + (slice(None),)], dtype=np.float32)
        elif (
            emb_vol.shape[1:] == tuple(phase_vol.shape)
            and tuple(emb_src["origin_xyz"]) == tuple(phase_src["origin_xyz"])
            and tuple(emb_src["spacing_xyz"]) == tuple(phase_src["spacing_xyz"])
        ):
            sl = tuple(slice(int(a), int(b)) for a, b in zip(lo_idx, hi_idx))
            raw_emb = np.moveaxis(np.asarray(emb_vol[(slice(None),) + sl], dtype=np.float32), 0, -1)
        else:
            channel_first = len(emb_vol.shape) == 4 and emb_vol.shape[0] < emb_vol.shape[-1]
            dim = emb_vol.shape[0] if channel_first else emb_vol.shape[-1]
            channels = []
            for ch in range(dim):
                sub = emb_vol[ch] if channel_first else emb_vol[..., ch]
                channels.append(
                    sample_volume(
                        sub,
                        crop_origin,
                        p_spacing,
                        crop_shape,
                        emb_src["spacing_xyz"],
                        emb_src["origin_xyz"],
                        order=1,
                        receipts=None,
                        dtype=np.float32,
                    )
                )
            raw_emb = np.stack(channels, axis=-1)
        if not np.isfinite(raw_emb).all():
            raise ValueError("embedding volume contains nonfinite values")
        enorm = np.linalg.norm(raw_emb.astype(np.float64), axis=-1, keepdims=True)
        emb = np.divide(
            raw_emb.astype(np.float64),
            np.maximum(enorm, 1e-12),
            out=np.zeros_like(raw_emb, dtype=np.float64),
            where=enorm > 1e-6,
        ).astype(np.float32)

    aligned_n, grad_phi = orient_tile_normals_to_phase(normals, phase, prob, p_spacing)
    tile = WindingTile(
        tile_id="volume",
        origin_xyz=crop_origin,
        spacing_xyz=p_spacing,
        shape_zyx=crop_shape,
        surface_prob=prob,
        normal_xyz=aligned_n,
        phase=phase,
        embedding=emb,
        feather=np.ones(crop_shape, dtype=np.float32),
        grad_phi_xyz=grad_phi,
        sha256=phase_src.get("sha256"),
    )
    meta = dict(
        mode="volume_sources",
        tile_count=1,
        source_spacing_xyz=p_spacing.tolist(),
        has_embedding=emb is not None,
    )
    return [tile], meta


def load_synchronized_tiles(
    dataset: dict[str, Any],
    origin_xyz: ArrayLike,
    spacing_xyz: ArrayLike,
    shape_zyx: Sequence[int],
    *,
    centerline_cp: NDArray[np.float64] | None = None,
    receipts: list[dict[str, Any]] | None = None,
) -> tuple[list[WindingTile], NDArray[np.int8], dict[str, Any]]:
    """Load winding tiles (or volume fallback) covering [origin, high] and synchronize Z2 signs."""
    if centerline_cp is None:
        centerline_cp = load_centerline_points(dataset)
    sources = dataset["sources"]
    mode = dataset["orientation"]["mode"]
    if "winding_tiles" in sources:
        manifest = load_winding_tiles_manifest(sources["winding_tiles"], expected_frame=dataset["frame"])
        tiles = [load_tile_arrays(entry) for entry in manifest["tiles"]]
        src_spacing = list(manifest["spacing_xyz"])
        manifest_meta: dict[str, Any] = dict(
            mode="winding_tiles",
            manifest_path=manifest["manifest_path"],
            manifest_sha256=manifest["manifest_sha256"],
            source_spacing_xyz=src_spacing,
            tile_hashes={t["id"]: t["sha256"] for t in manifest["tiles"]},
        )
        if receipts is not None:
            receipts.append(dict(kind="winding_tiles", **manifest_meta))
    else:
        tiles, vol_meta = tiles_from_volume_sources(dataset, origin_xyz, spacing_xyz, shape_zyx, receipts=receipts)
        manifest_meta = vol_meta
    signs, sync_audit = synchronize_tile_signs(tiles, centerline_cp=centerline_cp, mode=mode)
    return (
        tiles,
        signs,
        dict(manifest=manifest_meta, sync=sync_audit, source_spacing_xyz=manifest_meta["source_spacing_xyz"]),
    )


def _assemble_blended_fields(
    tiles: Sequence[WindingTile],
    signs: ArrayLike,
    origin_xyz: ArrayLike,
    spacing_xyz: ArrayLike,
    shape_zyx: Sequence[int],
    *,
    sheet_step: float,
    density_scale: float = 1.0,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float64], dict[str, Any]]:
    lo = xyz(origin_xyz, "origin_xyz")
    h = xyz(spacing_xyz, "spacing_xyz", positive=True)
    shape = _check_shape_zyx(list(shape_zyx), "shape_zyx")
    sign_vec = np.asarray(signs, dtype=np.int8)
    if sign_vec.shape != (len(tiles),):
        raise ValueError("tile signs array length differs from tile count")

    sum_wg = np.zeros((*shape, 3), dtype=np.float64)
    sum_wp = np.zeros(shape, dtype=np.float64)
    sum_w = np.zeros(shape, dtype=np.float64)
    contributing_tiles: list[str] = []

    for tile, sigma in zip(tiles, sign_vec):
        sub_slices = _subbox_intersection(tile.origin_xyz, tile.high_xyz, lo, h, shape)
        if sub_slices is None:
            continue
        sub_lo = lo + np.array([sl.start for sl in sub_slices[::-1]], dtype=np.float64) * h
        sub_shape = tuple(sl.stop - sl.start for sl in sub_slices)

        s = float(sigma)
        g_phi = (s * float(sheet_step) * float(density_scale)) * tile.grad_phi_xyz
        aligned_n = s * tile.normal_xyz.astype(np.float64)
        eta = np.clip(tile.surface_prob.astype(np.float64), 0.0, 1.0)
        proj = np.maximum(np.sum(g_phi * aligned_n, axis=-1), 0.0)
        g_tile = (1.0 - eta)[..., None] * g_phi + (eta * proj)[..., None] * aligned_n

        w_tile = tile.feather.astype(np.float64)
        wg_tile = w_tile[..., None] * g_tile
        wp_tile = w_tile * eta

        ratio_zyx = h[::-1] / tile.spacing_xyz[::-1]
        if (ratio_zyx > 1.05).any():
            blur = tuple(float(0.45 * r) if r > 1.05 else 0.0 for r in ratio_zyx)
            wg_tile = np.stack(
                [gaussian_filter(wg_tile[..., ax], sigma=blur, mode="nearest") for ax in range(3)], axis=-1
            )
            wp_tile = gaussian_filter(wp_tile, sigma=blur, mode="nearest")
            w_tile = gaussian_filter(w_tile, sigma=blur, mode="nearest")

        sw = sample_volume(w_tile, sub_lo, h, sub_shape, tile.spacing_xyz, tile.origin_xyz, order=1, dtype=np.float64)
        swp = sample_volume(wp_tile, sub_lo, h, sub_shape, tile.spacing_xyz, tile.origin_xyz, order=1, dtype=np.float64)
        swg = np.stack(
            [
                sample_volume(
                    wg_tile[..., ax], sub_lo, h, sub_shape, tile.spacing_xyz, tile.origin_xyz, order=1, dtype=np.float64
                )
                for ax in range(3)
            ],
            axis=-1,
        )
        sum_w[sub_slices] += np.maximum(sw, 0.0)
        sum_wp[sub_slices] += np.maximum(swp, 0.0)
        sum_wg[sub_slices] += swg
        contributing_tiles.append(tile.tile_id)

    if (sum_w <= 1e-12).any():
        raise ValueError("winding tiles do not cover every node of the requested physical grid")
    target = (sum_wg / sum_w[..., None]).astype(np.float32)
    prob = np.clip(sum_wp / sum_w, 0.0, 1.0).astype(np.float32)
    return target, prob, sum_w, dict(contributing_tiles=contributing_tiles)


def assemble_winding_observations(
    dataset: dict[str, Any],
    origin_xyz: ArrayLike,
    spacing_xyz: ArrayLike,
    shape_zyx: Sequence[int],
    *,
    centerline_cp: NDArray[np.float64] | None = None,
    receipts: list[dict[str, Any]] | None = None,
    preloaded: tuple[list[WindingTile], NDArray[np.int8], dict[str, Any]] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], dict[str, Any]]:
    """Assemble anti-aliased oriented vector target and nodal confidence weights."""
    if preloaded is None:
        tiles, signs, load_meta = load_synchronized_tiles(
            dataset, origin_xyz, spacing_xyz, shape_zyx, centerline_cp=centerline_cp, receipts=receipts
        )
    else:
        tiles, signs, load_meta = preloaded
    prediction = dataset["prediction"]
    target, prob, _, blend_meta = _assemble_blended_fields(
        tiles,
        signs,
        origin_xyz,
        spacing_xyz,
        shape_zyx,
        sheet_step=float(dataset["sheet_step"]),
        density_scale=float(prediction["density_scale"]),
    )
    thresh = float(prediction["surface_threshold"])
    mat_w = float(prediction["material_weight"])
    bg_w = float(prediction["background_weight"])
    weights = np.where(prob > thresh, bg_w + (mat_w - bg_w) * np.clip(prob, 0.0, 1.0), bg_w).astype(np.float32)
    info = dict(
        load_meta,
        contributing_tiles=blend_meta["contributing_tiles"],
        surface_prob_mean=float(prob.mean()),
        material_fraction=float((prob > thresh).mean()),
    )
    return target, weights, info


def sample_surface_probability(
    dataset: dict[str, Any],
    origin_xyz: ArrayLike,
    spacing_xyz: ArrayLike,
    shape_zyx: Sequence[int],
    *,
    preloaded: tuple[list[WindingTile], NDArray[np.int8], dict[str, Any]] | None = None,
) -> NDArray[np.float32]:
    """Sample surface probabilities in [0, 1] from surface source or synchronized winding tiles."""
    if "surface" in dataset.get("sources", {}):
        from paris_data import sample_source

        scale = float(dataset["prediction"].get("surface_scale", 1.0))
        p = sample_source(dataset, "surface", origin_xyz, spacing_xyz, shape_zyx) * scale
        if (p < 0).any() or (p > 1).any():
            raise ValueError("surface_scale must yield probabilities in [0,1]")
        return p.astype(np.float32)
    if preloaded is None:
        tiles, signs, _ = load_synchronized_tiles(dataset, origin_xyz, spacing_xyz, shape_zyx)
    else:
        tiles, signs, _ = preloaded
    _, prob, _, _ = _assemble_blended_fields(
        tiles, signs, origin_xyz, spacing_xyz, shape_zyx, sheet_step=float(dataset["sheet_step"]), density_scale=1.0
    )
    return prob


def _sample_tile_field(
    field: NDArray[Any], points_xyz: NDArray[np.float64], tile: WindingTile
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    coords = (points_xyz - tile.origin_xyz) / tile.spacing_xyz
    last = np.asarray(tile.shape_zyx[::-1], dtype=np.float64) - 1.0
    inside = np.isfinite(points_xyz).all(axis=-1) & (coords >= 0.0).all(axis=-1) & (coords <= last).all(axis=-1)
    out = np.full(len(points_xyz), np.nan, dtype=np.float64)
    if inside.any():
        out[inside] = map_coordinates(
            field.astype(np.float64, copy=False),
            coords[inside, ::-1].T,
            order=1,
            prefilter=False,
            mode="nearest",
        )
    return out, inside


def _sample_tile_embedding(
    points_xyz: NDArray[np.float64], tile: WindingTile
) -> tuple[NDArray[np.float64] | None, NDArray[np.bool_]]:
    if tile.embedding is None:
        return None, np.ones(len(points_xyz), dtype=bool)
    coords = (points_xyz - tile.origin_xyz) / tile.spacing_xyz
    last = np.asarray(tile.shape_zyx[::-1], dtype=np.float64) - 1.0
    inside = np.isfinite(points_xyz).all(axis=-1) & (coords >= 0.0).all(axis=-1) & (coords <= last).all(axis=-1)
    dim = tile.embedding.shape[-1]
    out = np.zeros((len(points_xyz), dim), dtype=np.float64)
    if inside.any():
        zyx = coords[inside, ::-1].T
        for ch in range(dim):
            out[inside, ch] = map_coordinates(
                tile.embedding[..., ch].astype(np.float64, copy=False), zyx, order=1, prefilter=False, mode="nearest"
            )
        norm = np.linalg.norm(out[inside], axis=-1, keepdims=True)
        out[inside] = np.divide(
            out[inside],
            np.maximum(norm, 1e-12),
            out=np.zeros_like(out[inside]),
            where=norm > 1e-6,
        )
    return out, inside


def _filter_resolvable_pairs(
    a_xyz: NDArray[np.float64],
    b_xyz: NDArray[np.float64],
    origin: NDArray[np.float64],
    spacing: NDArray[np.float64],
    shape: tuple[int, int, int],
) -> NDArray[np.bool_]:
    if not len(a_xyz):
        return np.zeros(0, dtype=bool)
    min_sep = 0.25 * float(np.min(spacing))
    keep = np.linalg.norm(b_xyz - a_xyz, axis=1) >= min_sep
    if not keep.any():
        return keep
    nodes_a, wa, va = constraint_stencils(a_xyz[keep], origin, spacing, shape)
    nodes_b, wb, vb = constraint_stencils(b_xyz[keep], origin, spacing, shape)
    valid = va & vb
    resolvable = valid.copy()
    for idx in np.flatnonzero(valid):
        # Match StencilConstraints._coalesce_slots sensitivity on tiny sub-grid pairs.
        merged: dict[int, float] = {}
        for node, w in zip(nodes_a[idx], wa[idx]):
            if w != 0.0:
                merged[int(node)] = merged.get(int(node), 0.0) + float(w)
        for node, w in zip(nodes_b[idx], wb[idx]):
            if w != 0.0:
                merged[int(node)] = merged.get(int(node), 0.0) - float(w)
        if not any(abs(v) > 1e-15 for v in merged.values()):
            resolvable[idx] = False
    out = np.zeros(len(a_xyz), dtype=bool)
    out[keep] = resolvable
    return out


def _subsample_pairs_spatially(sel_conf: NDArray[np.float64], limit: int) -> NDArray[np.intp]:
    if len(sel_conf) <= limit:
        return np.arange(len(sel_conf), dtype=np.intp)
    pool = min(len(sel_conf), 2 * limit)
    cutoff = float(np.partition(sel_conf, len(sel_conf) - pool)[len(sel_conf) - pool])
    eligible = np.flatnonzero(sel_conf >= cutoff)
    if len(eligible) <= limit:
        return eligible.astype(np.intp, copy=False)
    picks = np.linspace(0, len(eligible) - 1, limit, dtype=np.intp)
    return eligible[picks]


def compile_winding_model_constraints(
    tiles: Sequence[WindingTile],
    signs: ArrayLike,
    origin_xyz: ArrayLike,
    spacing_xyz: ArrayLike,
    shape_zyx: Sequence[int],
    *,
    sheet_step: float,
    phase_pair_weight: float = 0.0,
    max_phase_span_turns: float = 5.5,
    min_phase_span_turns: float = 0.45,
    embedding_pair_weight: float = 0.0,
    embedding_min_cosine: float = 0.85,
    surface_min_prob: float = 0.5,
    max_pairs_per_tile: int = 2048,
) -> tuple[StencilConstraints | None, QuadraticConstraints | None, dict[str, Any]]:
    """Compile short-range Delta-phase wrap pairs and intra-sheet embedding pairs."""
    if not np.isfinite(sheet_step) or sheet_step <= 0.0:
        raise ValueError("sheet_step must be positive and finite")
    if not np.isfinite(phase_pair_weight) or phase_pair_weight < 0.0:
        raise ValueError("phase_pair_weight must be nonnegative")
    if not np.isfinite(embedding_pair_weight) or embedding_pair_weight < 0.0:
        raise ValueError("embedding_pair_weight must be nonnegative")
    if not np.isfinite(max_phase_span_turns) or not 0.0 < max_phase_span_turns <= 6.0:
        raise ValueError("max_phase_span_turns must lie in (0, 6.0]")

    origin = xyz(origin_xyz, "origin_xyz")
    spacing = xyz(spacing_xyz, "spacing_xyz", positive=True)
    shape = _check_shape_zyx(list(shape_zyx), "shape_zyx")
    grid_hi = origin + (np.asarray(shape[::-1], dtype=np.float64) - 1.0) * spacing
    sign_vec = np.asarray(signs, dtype=np.int8)
    if sign_vec.shape != (len(tiles),):
        raise ValueError("tile signs array length differs from tile count")

    if phase_pair_weight == 0.0 and embedding_pair_weight == 0.0:
        return None, None, dict(phase_pairs=0, embedding_pairs=0, tiles_contributing=0)

    a_list: list[NDArray[np.float64]] = []
    b_list: list[NDArray[np.float64]] = []
    w_list: list[NDArray[np.float64]] = []
    t_list: list[NDArray[np.float64]] = []
    phase_count = 0
    embedding_count = 0
    tiles_contributing = 0

    for tile, sigma in zip(tiles, sign_vec):
        tile_hi = tile.high_xyz
        if (tile_hi < origin).any() or (tile.origin_xyz > grid_hi).any():
            continue

        stride_zyx = np.maximum(1, np.floor(np.asarray(tile.shape_zyx, dtype=np.float64) / 10.0).astype(int))
        gz, gy, gx = np.meshgrid(
            np.arange(0, tile.shape_zyx[0], stride_zyx[0]),
            np.arange(0, tile.shape_zyx[1], stride_zyx[1]),
            np.arange(0, tile.shape_zyx[2], stride_zyx[2]),
            indexing="ij",
        )
        idx_zyx = np.stack((gz.ravel(), gy.ravel(), gx.ravel()), axis=1)
        probs = tile.surface_prob[idx_zyx[:, 0], idx_zyx[:, 1], idx_zyx[:, 2]]
        pts = tile.origin_xyz + idx_zyx[:, ::-1].astype(np.float64) * tile.spacing_xyz
        in_grid = (pts >= origin).all(axis=1) & (pts <= grid_hi).all(axis=1) & (probs >= surface_min_prob)
        if not in_grid.any():
            continue
        idx_zyx = idx_zyx[in_grid]
        pts = pts[in_grid]
        probs_a = probs[in_grid]
        phases_a = tile.phase[idx_zyx[:, 0], idx_zyx[:, 1], idx_zyx[:, 2]]
        norms_a = tile.normal_xyz[idx_zyx[:, 0], idx_zyx[:, 1], idx_zyx[:, 2]].astype(np.float64)
        emb_a = (
            tile.embedding[idx_zyx[:, 0], idx_zyx[:, 1], idx_zyx[:, 2]].astype(np.float64)
            if tile.embedding is not None
            else None
        )

        tile_added = False
        tile_step = float(np.min(tile.spacing_xyz))

        if phase_pair_weight > 0.0:
            radii = (
                np.array([-24, -16, -12, -8, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 8, 12, 16, 24], dtype=np.float64)
                * tile_step
            )
            cand_a = np.repeat(pts, len(radii), axis=0)
            cand_b = cand_a + np.repeat(norms_a, len(radii), axis=0) * np.tile(radii, len(pts))[:, None]
            cand_phi_a = np.repeat(phases_a, len(radii))
            cand_pa = np.repeat(probs_a, len(radii))
            cand_emb_a = np.repeat(emb_a, len(radii), axis=0) if emb_a is not None else None

            cand_pb, in_tile = _sample_tile_field(tile.surface_prob, cand_b, tile)
            cand_phi_b, _ = _sample_tile_field(tile.phase, cand_b, tile)
            in_dest = (cand_b >= origin).all(axis=1) & (cand_b <= grid_hi).all(axis=1)
            ok = in_tile & in_dest & np.isfinite(cand_pb) & np.isfinite(cand_phi_b) & (cand_pb >= surface_min_prob)
            delta_phi = cand_phi_a - cand_phi_b
            ok &= (np.abs(delta_phi) >= min_phase_span_turns) & (np.abs(delta_phi) <= max_phase_span_turns)
            if ok.any() and tile.embedding is not None and cand_emb_a is not None:
                cand_emb_b, _ = _sample_tile_embedding(cand_b, tile)
                if cand_emb_b is not None:
                    cos_sim = np.sum(cand_emb_a * cand_emb_b, axis=1)
                    ok &= cos_sim <= 0.35

            sel_a = cand_a[ok]
            sel_b = cand_b[ok]
            sel_delta = delta_phi[ok]
            sel_conf = (cand_pa * cand_pb)[ok]

            # Supplement ray probes with anchor-to-anchor pairs across wide gaps if rays missed.
            if len(sel_a) < max_pairs_per_tile and len(pts) >= 2:
                m_pts = min(len(pts), 64)
                sub = np.linspace(0, len(pts) - 1, m_pts, dtype=int)
                pa_pts = pts[sub]
                diff_phi = phases_a[sub][:, None] - phases_a[sub][None, :]
                abs_diff = np.abs(diff_phi)
                dist = np.linalg.norm(pa_pts[:, None, :] - pa_pts[None, :, :], axis=-1)
                max_gap = 0.65 * float(np.linalg.norm(tile_hi - tile.origin_xyz))
                pair_ok = (
                    (abs_diff >= min_phase_span_turns)
                    & (abs_diff <= max_phase_span_turns)
                    & (dist > 0.5 * float(np.min(spacing)))
                    & (dist <= max_gap)
                )
                if emb_a is not None:
                    pair_ok &= (emb_a[sub] @ emb_a[sub].T) <= 0.35
                ii, jj = np.nonzero(np.triu(pair_ok, k=1))
                if len(ii):
                    sel_a = np.concatenate([sel_a, pa_pts[ii]], axis=0)
                    sel_b = np.concatenate([sel_b, pa_pts[jj]], axis=0)
                    sel_delta = np.concatenate([sel_delta, diff_phi[ii, jj]], axis=0)
                    sel_conf = np.concatenate([sel_conf, probs_a[sub][ii] * probs_a[sub][jj]], axis=0)

            res = _filter_resolvable_pairs(sel_a, sel_b, origin, spacing, shape)
            if res.any():
                sel_a, sel_b, sel_delta, sel_conf = sel_a[res], sel_b[res], sel_delta[res], sel_conf[res]
                if len(sel_a) > max_pairs_per_tile:
                    keep_idx = _subsample_pairs_spatially(sel_conf, max_pairs_per_tile)
                    sel_a, sel_b, sel_delta = sel_a[keep_idx], sel_b[keep_idx], sel_delta[keep_idx]
                targets = (float(sigma) * float(sheet_step)) * sel_delta
                a_list.append(sel_a)
                b_list.append(sel_b)
                w_list.append(np.full(len(sel_a), float(phase_pair_weight), dtype=np.float64))
                t_list.append(targets.astype(np.float64))
                phase_count += len(sel_a)
                tile_added = True

        if embedding_pair_weight > 0.0 and tile.embedding is not None and emb_a is not None:
            norm_len = np.linalg.norm(norms_a, axis=1)
            valid_n = norm_len > 1e-6
            if valid_n.any():
                pts_e = pts[valid_n]
                probs_e = probs_a[valid_n]
                phi_e = phases_a[valid_n]
                emb_e = emb_a[valid_n]
                n_unit = norms_a[valid_n] / norm_len[valid_n, None]
                ref_axes = np.eye(3, dtype=np.float64)[np.argmin(np.abs(n_unit), axis=1)]
                u = np.cross(n_unit, ref_axes)
                u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
                v = np.cross(n_unit, u)

                tan_step = max(float(np.min(spacing)), tile_step)
                offsets = [
                    r * (math.cos(ang) * u + math.sin(ang) * v)
                    for r in (1.5 * tan_step, 3.0 * tan_step, 5.0 * tan_step)
                    for ang in (
                        0.0,
                        math.pi / 3.0,
                        2.0 * math.pi / 3.0,
                        math.pi,
                        4.0 * math.pi / 3.0,
                        5.0 * math.pi / 3.0,
                    )
                ]
                cand_a = np.concatenate([pts_e] * len(offsets), axis=0)
                cand_b = np.concatenate([pts_e + off for off in offsets], axis=0)
                cand_phi_a = np.tile(phi_e, len(offsets))
                cand_pa = np.tile(probs_e, len(offsets))
                cand_emb_a = np.concatenate([emb_e] * len(offsets), axis=0)
                cand_na = np.concatenate([n_unit] * len(offsets), axis=0)

                cand_pb, in_tile = _sample_tile_field(tile.surface_prob, cand_b, tile)
                cand_phi_b, _ = _sample_tile_field(tile.phase, cand_b, tile)
                cand_emb_b, _ = _sample_tile_embedding(cand_b, tile)
                in_dest = (cand_b >= origin).all(axis=1) & (cand_b <= grid_hi).all(axis=1)
                vec = cand_b - cand_a
                dist = np.linalg.norm(vec, axis=1)
                tangent_cos = np.abs(np.sum(cand_na * vec, axis=1)) / np.maximum(dist, 1e-12)
                ok = in_tile & in_dest & np.isfinite(cand_pb) & np.isfinite(cand_phi_b) & (cand_pb >= surface_min_prob)
                ok &= np.abs(cand_phi_a - cand_phi_b) <= 0.15
                ok &= tangent_cos <= 0.35
                if cand_emb_b is not None:
                    ok &= np.sum(cand_emb_a * cand_emb_b, axis=1) >= float(embedding_min_cosine)
                if ok.any():
                    sel_a, sel_b, sel_conf = cand_a[ok], cand_b[ok], (cand_pa * cand_pb)[ok]
                    res = _filter_resolvable_pairs(sel_a, sel_b, origin, spacing, shape)
                    if res.any():
                        sel_a, sel_b, sel_conf = sel_a[res], sel_b[res], sel_conf[res]
                        if len(sel_a) > max_pairs_per_tile:
                            keep_idx = _subsample_pairs_spatially(sel_conf, max_pairs_per_tile)
                            sel_a, sel_b = sel_a[keep_idx], sel_b[keep_idx]
                        a_list.append(sel_a)
                        b_list.append(sel_b)
                        w_list.append(np.full(len(sel_a), float(embedding_pair_weight), dtype=np.float64))
                        t_list.append(np.zeros(len(sel_a), dtype=np.float64))
                        embedding_count += len(sel_a)
                        tile_added = True

        if tile_added:
            tiles_contributing += 1

    if not a_list:
        return None, None, dict(phase_pairs=0, embedding_pairs=0, tiles_contributing=0)

    all_a = np.concatenate(a_list, axis=0)
    all_b = np.concatenate(b_list, axis=0)
    all_w = np.concatenate(w_list, axis=0)
    all_t = np.concatenate(t_list, axis=0)
    stencil = StencilConstraints.pairs(all_a, all_b, origin, spacing, shape, weight=all_w, targets=all_t)
    quadratic = pair_constraints(all_a, all_b, origin, spacing, shape, weight=all_w, targets=all_t)
    audit = dict(
        phase_pairs=int(phase_count),
        embedding_pairs=int(embedding_count),
        total_pairs=int(len(all_a)),
        tiles_contributing=int(tiles_contributing),
        max_phase_span_turns=float(max_phase_span_turns),
        embedding_min_cosine=float(embedding_min_cosine),
        stencil_digest=stencil.digest,
        quadratic_digest=quadratic.digest,
    )
    return stencil, quadratic, audit


def concat_stencil_constraints(items: Sequence[StencilConstraints | None]) -> StencilConstraints | None:
    """Concatenate StencilConstraints preserving exact rows, targets, weights, and distinct groups."""
    active = [item for item in items if item is not None]
    if not active:
        return None
    if len(active) == 1:
        return active[0]
    shape = active[0].shape
    if any(item.shape != shape for item in active[1:]):
        raise ValueError("cannot concatenate StencilConstraints over different grid shapes")
    max_width = max(item._nodes.shape[1] for item in active)
    nodes_list, coeff_list, weights_list, targets_list, groups_list = [], [], [], [], []
    group_offset = 0
    for item in active:
        n_rows, width = item._nodes.shape
        if width < max_width:
            pad = max_width - width
            nodes = np.pad(item._nodes, ((0, 0), (0, pad)), mode="constant", constant_values=0)
            coeff = np.pad(item._original_coeff, ((0, 0), (0, pad)), mode="constant", constant_values=0.0)
        else:
            nodes, coeff = item._nodes, item._original_coeff
        groups = item._groups.copy()
        used = groups >= 0
        if used.any():
            unique, mapped = np.unique(groups[used], return_inverse=True)
            groups[used] = mapped + group_offset
            group_offset += len(unique)
        nodes_list.append(nodes)
        coeff_list.append(coeff)
        weights_list.append(item._weights)
        targets_list.append(item._targets)
        groups_list.append(groups)
    return StencilConstraints(
        np.concatenate(nodes_list, axis=0),
        np.concatenate(coeff_list, axis=0),
        shape,
        weights=np.concatenate(weights_list, axis=0),
        targets=np.concatenate(targets_list, axis=0),
        groups=np.concatenate(groups_list, axis=0),
    )


def annotate_fibre_breaks(
    fibres: Iterable[dict[str, Any]],
    tiles: Sequence[WindingTile],
    *,
    afv_cut_phase_turns: float = 0.45,
    afv_cut_min_cosine: float = 0.25,
    min_surface_prob: float = 0.3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Inject break_before cuts where an AFV polyline jumps sheets in phase/embedding."""
    if not np.isfinite(afv_cut_phase_turns) or afv_cut_phase_turns <= 0.0:
        raise ValueError("afv_cut_phase_turns must be positive and finite")
    if not np.isfinite(afv_cut_min_cosine) or not -1.0 <= afv_cut_min_cosine <= 1.0:
        raise ValueError("afv_cut_min_cosine must lie in [-1, 1]")

    annotated: list[dict[str, Any]] = []
    cut_fibre_ids: list[int] = []
    inspected = 0
    cuts_inserted = 0

    for record in fibres:
        inspected += 1
        pts = np.asarray(record["points_xyz"], dtype=np.float64)
        n = len(pts)
        existing = (
            np.zeros(n, dtype=bool)
            if record.get("break_before") is None
            else np.asarray(record["break_before"], dtype=bool).copy()
        )
        added_here = False
        if n >= 2:
            new_breaks = existing.copy()
            for i in range(1, n):
                if new_breaks[i]:
                    continue
                pair = pts[i - 1 : i + 1]
                if not np.isfinite(pair).all():
                    continue
                best_tile: WindingTile | None = None
                best_feather = -1.0
                for tile in tiles:
                    fvals, inside = _sample_tile_field(tile.feather, pair, tile)
                    if inside.all() and np.isfinite(fvals).all():
                        min_f = float(np.min(fvals))
                        if min_f > best_feather:
                            best_feather = min_f
                            best_tile = tile
                if best_tile is None:
                    continue
                probs, ok_p = _sample_tile_field(best_tile.surface_prob, pair, best_tile)
                phases, ok_phi = _sample_tile_field(best_tile.phase, pair, best_tile)
                if not (ok_p.all() and ok_phi.all() and np.all(probs >= min_surface_prob)):
                    continue
                dphi = abs(float(phases[1] - phases[0]))
                emb_jump = False
                if best_tile.embedding is not None and dphi >= 0.25:
                    embs, ok_e = _sample_tile_embedding(pair, best_tile)
                    if embs is not None and ok_e.all():
                        n0 = np.linalg.norm(embs[0])
                        n1 = np.linalg.norm(embs[1])
                        if n0 > 1e-6 and n1 > 1e-6 and float(np.dot(embs[0], embs[1])) < afv_cut_min_cosine:
                            emb_jump = True
                if dphi >= afv_cut_phase_turns or emb_jump:
                    new_breaks[i] = True
                    cuts_inserted += 1
                    added_here = True
            existing = new_breaks
        if added_here:
            cut_fibre_ids.append(int(record["fibre_id"]))
        annotated.append(dict(record, break_before=existing))

    audit = dict(
        fibres_inspected=int(inspected),
        fibres_cut=len(cut_fibre_ids),
        cuts_inserted=int(cuts_inserted),
        cut_fibre_ids=cut_fibre_ids,
        afv_cut_phase_turns=float(afv_cut_phase_turns),
        afv_cut_min_cosine=float(afv_cut_min_cosine),
    )
    return annotated, audit


def sha256_bytes_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def ensure_grid_shape(
    lo_xyz: ArrayLike, hi_xyz: ArrayLike, spacing_xyz: ArrayLike, shape_zyx: Sequence[int] | None
) -> tuple[int, int, int]:
    return grid_shape(lo_xyz, hi_xyz, spacing_xyz, shape_zyx)
