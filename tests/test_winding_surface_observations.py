"""Tests for multi-head winding_surface_model observations, Z2 sync, constraints, and AFV cuts."""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr

from block_solver import solve_blocks
from coherence_pipeline import compile_fibres
from constraint_templates import StencilConstraints
from dataset_config import load_dataset
from field_constraints import solve_with_relations
from field_solver import solve_field
from field_sources import NpyObservations
from field_store import BlockStore
from field_topology import build_transversal_inventory
from paris_data import load_paris_box, orient_radial, save_field
from patch_check import sha256
from winding_surface_observations import (
    WindingTile,
    annotate_fibre_breaks,
    compile_winding_model_constraints,
    concat_stencil_constraints,
    load_centerline_points,
    load_tile_arrays,
    load_winding_tiles_manifest,
    orient_tile_normals_to_phase,
    sample_surface_probability,
    synchronize_tile_signs,
    tile_feather_weights,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_afv(path: Path, fibres: list[tuple[int, np.ndarray]]) -> None:
    if path.exists():
        path.unlink()
    with sqlite3.connect(path) as db:
        db.executescript(
            """CREATE TABLE fibers(id INTEGER PRIMARY KEY, length REAL, annotation TEXT);
            CREATE TABLE blocks(id INTEGER PRIMARY KEY, fiber_id INTEGER, first_segment INTEGER, points BLOB);
            CREATE TABLE block_bounds(id INTEGER, min_x REAL, max_x REAL, min_y REAL, max_y REAL, min_z REAL, max_z REAL);"""
        )
        for fid, pts in fibres:
            db.execute("INSERT INTO fibers VALUES (?,?,?)", (fid, float(len(pts)), "{}"))
            db.execute("INSERT INTO blocks VALUES (?,?,?,?)", (fid, fid, 0, pts.astype("<f8").tobytes()))
            bounds = np.stack([pts.min(0), pts.max(0)], axis=1).ravel().tolist()
            db.execute("INSERT INTO block_bounds VALUES (?,?,?,?,?,?,?)", [fid, *bounds])


def _sheet_embedding(phi: np.ndarray, dim: int = 8) -> np.ndarray:
    centers = np.arange(dim, dtype=np.float64)
    emb = np.exp(-0.5 * ((phi[..., None] - centers) / 0.25) ** 2).astype(np.float32)
    norm = np.linalg.norm(emb, axis=-1, keepdims=True)
    return np.divide(emb, np.maximum(norm, 1e-6), out=emb)


def _save_tile_npz(
    tiles_dir: Path,
    tile_id: str,
    origin_xyz: list[float],
    spacing_xyz: list[float],
    prob: np.ndarray,
    normal_xyz: np.ndarray,
    phase: np.ndarray,
    emb: np.ndarray | None = None,
) -> dict:
    tiles_dir.mkdir(parents=True, exist_ok=True)
    rel = Path("tiles") / f"{tile_id}.npz"
    out = tiles_dir.parent / rel
    arrays = dict(
        surface_prob=prob.astype(np.float32),
        normal_xyz=normal_xyz.astype(np.float32),
        phase=phase.astype(np.float32),
    )
    if emb is not None:
        arrays["embedding"] = emb.astype(np.float32)
    np.savez_compressed(out, **arrays)
    return dict(
        id=tile_id,
        path=rel.as_posix(),
        sha256=sha256(out),
        origin_xyz=origin_xyz,
        spacing_xyz=spacing_xyz,
        shape_zyx=list(phase.shape),
    )


def test_s_fold_tiled_z2_synchronization_recovers_exact_field(tmp_path: Path):
    shape = (8, 10, 18)
    z, y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
    truth = (x - 4.0 * np.sin(np.pi * (x - 4.5) / 8.0) + 0.15 * y + 0.1 * z).astype(np.float64)
    gz, gy, gx = np.gradient(truth)
    grad_true = np.stack((gx, gy, gz), axis=-1)
    norm_true = np.linalg.norm(grad_true, axis=-1, keepdims=True)
    unit_true = grad_true / np.maximum(norm_true, 1e-8)

    # Show naive radial orientation flips inside the folded lobe (where dW/dx < 0).
    cp = np.array([[0.0, 5.0, -5.0], [0.0, 5.0, 20.0]], dtype=np.float64)
    unsigned = unit_true.copy()
    unsigned[::2] *= -1.0
    radial_oriented = orient_radial(unsigned, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], cp)
    fixed = np.full(shape, np.nan, dtype=np.float64)
    for axis in range(3):
        for side in (0, -1):
            ix = [slice(None)] * 3
            ix[axis] = side
            fixed[tuple(ix)] = truth[tuple(ix)]
    radial_target = (radial_oriented * norm_true).astype(np.float32)
    radial_field, radial_info = solve_field(
        radial_target, np.ones(shape, dtype=np.float32), [1.0, 1.0, 1.0], fixed=fixed, rtol=1e-6, maxiter=2000
    )
    assert radial_info["converged"]
    assert float(np.max(np.abs(radial_field - truth))) > 1.0

    # Partition into overlapping 3D tiles with adversarial global signs and phase offsets.
    rng = np.random.default_rng(12)
    tile_entries = []
    manifest_dir = tmp_path / "bundle"
    manifest_dir.mkdir()
    x_spans = [(0, 10), (5, 14), (9, 18)]
    y_spans = [(0, 7), (3, 10)]
    for ix, (x0, x1) in enumerate(x_spans):
        for iy, (y0, y1) in enumerate(y_spans):
            sign = -1.0 if (ix + iy) % 2 == 1 else 1.0
            offset = float(rng.uniform(-3.0, 3.0))
            sub_phi = sign * truth[:, y0:y1, x0:x1] + offset
            sub_n = unit_true[:, y0:y1, x0:x1].copy()
            # Corrupt half the voxels with inverted normal signs to verify intra-tile phase alignment.
            flip_mask = rng.random(sub_phi.shape) < 0.5
            sub_n[flip_mask] *= -1.0
            sub_prob = np.full(sub_phi.shape, 0.9, dtype=np.float32)
            tile_entries.append(
                _save_tile_npz(
                    manifest_dir / "tiles",
                    f"tile_{ix}_{iy}",
                    [float(x0), float(y0), 0.0],
                    [1.0, 1.0, 1.0],
                    sub_prob,
                    sub_n,
                    sub_phi,
                )
            )
    manifest_path = manifest_dir / "winding_tiles.json"
    manifest_path.write_text(
        json.dumps(
            dict(
                schema="winding-tiles-v1",
                frame="synth-sfold/world",
                voxel_um=1000,
                spacing_xyz=[1.0, 1.0, 1.0],
                tiles=tile_entries,
            )
        )
    )
    centerline_path = tmp_path / "centerline.json"
    centerline_path.write_text(json.dumps(dict(control_points=[dict(x=0.0, y=5.0, z=0.0), dict(x=0.0, y=5.0, z=10.0)])))
    ct_path = tmp_path / "ct.npy"
    np.save(ct_path, np.full(shape, 100, dtype=np.uint8))
    afv_path = tmp_path / "fibres.afv"
    _make_afv(afv_path, [(1, np.array([[1.0, 2.0, 2.0], [1.0, 7.0, 2.0]]))])

    cfg_path = tmp_path / "dataset.json"
    cfg_path.write_text(
        json.dumps(
            dict(
                schema="winding-dataset-v1",
                frame="synth-sfold/world",
                voxel_um=1000,
                grid=dict(origin_xyz=[0.0, 0.0, 0.0], spacing_xyz=[1.0, 1.0, 1.0], shape_zyx=list(shape)),
                sheet_step=1.0,
                calibration="synthetic S-fold truth",
                afv=dict(
                    path=str(afv_path),
                    native_frame="synth-sfold/native",
                    native_voxel_um=[1000, 1000, 1000],
                    scale_xyz=[1.0, 1.0, 1.0],
                    offset_xyz=[0.0, 0.0, 0.0],
                ),
                sources=dict(
                    ct=dict(
                        path=str(ct_path),
                        frame="synth-sfold/world",
                        origin_xyz=[0.0, 0.0, 0.0],
                        spacing_xyz=[1.0, 1.0, 1.0],
                    ),
                    winding_tiles=dict(
                        path=str(manifest_path),
                        sha256=sha256(manifest_path),
                        frame="synth-sfold/world",
                    ),
                ),
                prediction=dict(
                    normal_encoding="winding_phase",
                    density_scale=1.0,
                    surface_threshold=0.5,
                    material_weight=1.0,
                    background_weight=0.1,
                ),
                orientation=dict(
                    mode="tile_sync", centerline=dict(path=str(centerline_path), frame="synth-sfold/world")
                ),
            )
        )
    )
    dataset = load_dataset(cfg_path)
    target, weights, _, meta = load_paris_box(
        [0.0, 0.0, 0.0], [18.0, 10.0, 8.0], spacing=[1.0, 1.0, 1.0], dataset=dataset, shape_zyx=list(shape)
    )
    sync = meta["winding_observations"]["sync"]
    assert sync["frustrated_edge_fraction"] == 0.0
    assert sync["overlap_edges"] >= 7
    assert sync["global_gauge_authority"] == "centerline_majority_radial_flux"

    synced_field, synced_info = solve_field(
        target, weights, [1.0, 1.0, 1.0], fixed=fixed, dtype="float64", rtol=1e-7, maxiter=2000
    )
    assert synced_info["converged"]
    assert float(np.max(np.abs(synced_field - truth))) < 0.2


def test_compressed_multi_wrap_stack_without_air_gaps(tmp_path: Path):
    shape = (8, 10, 16)
    z, y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
    truth = (0.4 * x).astype(np.float64)  # 6 wraps across 0..15
    prob = np.full(shape, 0.90, dtype=np.float32)
    directors = np.zeros((*shape, 3), dtype=np.float32)
    directors[..., 0] = 1.0

    # Confirm Lasagna air-gap transversal inventory finds 0 relations without air pockets.
    inv = build_transversal_inventory(
        prob, directors, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 0.05, truth, support=np.ones(shape, dtype=bool)
    )
    assert len(inv["relations"]) == 0

    emb = _sheet_embedding(truth, dim=12)
    tile = WindingTile(
        tile_id="compressed",
        origin_xyz=np.zeros(3, dtype=np.float64),
        spacing_xyz=np.ones(3, dtype=np.float64),
        shape_zyx=shape,
        surface_prob=prob,
        normal_xyz=directors,
        phase=truth,
        embedding=emb,
        feather=tile_feather_weights(shape),
        grad_phi_xyz=directors.astype(np.float64) * 0.4,
    )
    stencil, quad, audit = compile_winding_model_constraints(
        [tile],
        np.array([1], dtype=np.int8),
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        shape,
        sheet_step=1.0,
        phase_pair_weight=6.0,
        max_phase_span_turns=5.5,
        embedding_pair_weight=0.5,
        embedding_min_cosine=0.75,
        surface_min_prob=0.5,
    )
    assert stencil is not None and quad is not None
    assert audit["phase_pairs"] > 0 and audit["embedding_pairs"] > 0

    # Attenuate gradient observations in an interior slab so only Delta-phase + embedding preserve the ramp.
    degraded_target = directors * 0.4
    degraded_target[:, :, 4:12, :] = 0.0
    degraded_weights = np.ones(shape, dtype=np.float32)
    degraded_weights[:, :, 4:12] = 0.01
    fixed = np.full(shape, np.nan, dtype=np.float64)
    fixed[:, :, 0] = truth[:, :, 0]

    unconstrained, _ = solve_with_relations(
        degraded_target, degraded_weights, [1.0, 1.0, 1.0], fixed=fixed, dtype="float64", rtol=1e-7, maxiter=2000
    )
    assert float(np.max(np.abs(unconstrained - truth))) > 1.0

    mono_field, mono_info = solve_with_relations(
        degraded_target,
        degraded_weights,
        [1.0, 1.0, 1.0],
        constraints=quad,
        fixed=fixed,
        dtype="float64",
        rtol=1e-7,
        maxiter=2000,
    )
    assert mono_info["converged"]
    assert float(np.max(np.abs(mono_field - truth))) < 0.1

    t_path = tmp_path / "obs_target.npy"
    w_path = tmp_path / "obs_weights.npy"
    o_path = tmp_path / "obs_observed.npy"
    obs_arr = np.ones(shape, dtype=bool)
    np.save(t_path, degraded_target.astype(np.float32))
    np.save(w_path, degraded_weights.astype(np.float32))
    np.save(o_path, obs_arr)
    hashes = {
        "target": sha256(t_path),
        "weights": sha256(w_path),
        "observed": sha256(o_path),
    }
    obs_loader = NpyObservations(t_path, w_path, o_path, hashes)
    identity = {"case": "compressed_multi_wrap", "inputs": hashes}
    order = [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]
    blk_result = solve_blocks(
        tmp_path / "blk",
        shape,
        8,
        identity,
        obs_loader,
        origin_xyz=[0.0, 0.0, 0.0],
        spacing_xyz=[1.0, 1.0, 1.0],
        order=order,
        constraints=stencil,
        fixed=lambda lo, hi: fixed[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]].copy(),
        halo=2,
        sweeps=4,
        coarse_factor=4,
        rtol=1e-7,
        maxiter=1000,
        dtype="float64",
    )
    assert blk_result["status"] in ("CONVERGED", "SWEEP_BUDGET_REACHED")
    checkpoint_meta = json.loads((tmp_path / "blk" / "CHECKPOINT.json").read_text())
    with BlockStore(
        tmp_path / "blk",
        checkpoint_meta["shape"],
        checkpoint_meta["chunk"],
        checkpoint_meta["identity"],
        resume=True,
    ) as store:
        assembled = store.read([0, 0, 0], shape)
    assert float(np.max(np.abs(assembled - truth))) < 0.1


def test_afv_false_merge_breaker_cuts_sheet_jump():
    shape = (8, 12, 12)
    _, _, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
    truth = x.astype(np.float64)
    prob = np.full(shape, 0.95, dtype=np.float32)
    normals = np.zeros((*shape, 3), dtype=np.float32)
    normals[..., 0] = 1.0
    emb = _sheet_embedding(truth, dim=8)
    tile = WindingTile(
        tile_id="merge_crop",
        origin_xyz=np.zeros(3, dtype=np.float64),
        spacing_xyz=np.ones(3, dtype=np.float64),
        shape_zyx=shape,
        surface_prob=prob,
        normal_xyz=normals,
        phase=truth,
        embedding=emb,
        feather=np.ones(shape, dtype=np.float32),
        grad_phi_xyz=normals.astype(np.float64),
    )
    # Defective AFV fibre runs along sheet x=2 then falsely jumps to x=6!
    jumped_pts = np.array([[2.0, 1.0, 4.0], [2.0, 4.0, 4.0], [6.0, 7.0, 4.0], [6.0, 10.0, 4.0]], dtype=np.float64)
    fibres = [dict(fibre_id=42, points_xyz=jumped_pts)]

    target = normals.copy()
    weights = np.ones(shape, dtype=np.float32)
    fixed = np.full(shape, np.nan, dtype=np.float64)
    fixed[:, :, 0] = truth[:, :, 0]

    raw_pair, _, _ = compile_fibres(
        fibres, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], shape, voxel_mm=1.0, pitch_mm=0.5, pair_weight=5.0
    )
    bad_field, _ = solve_with_relations(
        target, weights, [1.0, 1.0, 1.0], constraints=raw_pair, fixed=fixed, dtype="float64", rtol=1e-7
    )
    assert float(np.max(np.abs(bad_field - truth))) > 0.35

    annotated, cut_audit = annotate_fibre_breaks(fibres, [tile], afv_cut_phase_turns=0.45, afv_cut_min_cosine=0.25)
    assert cut_audit["fibres_inspected"] == 1
    assert cut_audit["fibres_cut"] == 1
    assert cut_audit["cuts_inserted"] == 1
    assert cut_audit["cut_fibre_ids"] == [42]

    clean_pair, _, _ = compile_fibres(
        annotated, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], shape, voxel_mm=1.0, pitch_mm=0.5, pair_weight=5.0
    )
    good_field, info = solve_with_relations(
        target, weights, [1.0, 1.0, 1.0], constraints=clean_pair, fixed=fixed, dtype="float64", rtol=1e-7
    )
    assert info["converged"]
    assert float(np.max(np.abs(good_field - truth))) < 0.02


def test_end_to_end_tile_exporter_and_runners(tmp_path: Path, monkeypatch):
    tools_dir = str(ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import export_winding_surface_tiles as exporter
    import run_coherence

    import whole_reference

    shape = (14, 14, 14)
    z, y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
    truth = (0.3 * x + 0.05 * y).astype(np.float64)
    ct = (120.0 + 40.0 * np.sin(2.0 * np.pi * truth)).astype(np.float32)
    ct[:, :, 0] = 0.0

    # Verify standardise_ct_crop zero-mean / unit-std statistics.
    std_crop = exporter.standardise_ct_crop(torch.from_numpy(ct[:10, :10, :10]))
    assert std_crop.shape == (1, 1, 10, 10, 10)
    assert abs(float(std_crop.mean())) < 1e-5

    rng = np.random.default_rng(3)

    # Track exact coordinates using sorted starts order from export_tiles.
    starts = [exporter.tile_starts_1d(n, 10, 4) for n in shape]
    grid_starts = [(z0, y0, x0) for z0 in starts[0] for y0 in starts[1] for x0 in starts[2]]
    call_idx = {"i": 0}

    def exact_stub_encode(crop: torch.Tensor) -> dict[str, np.ndarray]:
        z0, y0, x0 = grid_starts[call_idx["i"]]
        sign = -1.0 if call_idx["i"] % 2 else 1.0
        call_idx["i"] += 1
        sl = (slice(z0, z0 + 10), slice(y0, y0 + 10), slice(x0, x0 + 10))
        sub_phi = sign * truth[sl] + float(rng.uniform(-2.0, 2.0))
        n_xyz = np.zeros((10, 10, 10, 3), dtype=np.float32)
        n_xyz[..., 0] = 0.3 / math.hypot(0.3, 0.05)
        n_xyz[..., 1] = 0.05 / math.hypot(0.3, 0.05)
        prob = np.where(x[sl] == 0, 0.1, 0.92).astype(np.float32)
        emb = _sheet_embedding(truth[sl], dim=8)
        return dict(
            band_p=prob,
            normal=np.moveaxis(n_xyz, -1, 0),
            phase=sub_phi[None],
            embedding=np.moveaxis(emb, -1, 0),
        )

    bundle_dir = tmp_path / "exported_tiles"
    manifest = exporter.export_tiles(
        ct,
        bundle_dir,
        encode_fn=exact_stub_encode,
        frame="e2e/world",
        voxel_um=1000.0,
        origin_xyz=[0.0, 0.0, 0.0],
        spacing_xyz=[1.0, 1.0, 1.0],
        side=10,
        stride=4,
        metadata={"model": "stub_atlas_joint"},
    )
    assert manifest["schema"] == "winding-tiles-v1" and len(manifest["tiles"]) == 8

    ct_path = tmp_path / "ct.npy"
    np.save(ct_path, ct)
    ref_path = tmp_path / "reference.npy"
    save_field(
        ref_path,
        truth.astype(np.float32),
        dict(
            origin_xyz=[0.0, 0.0, 0.0],
            spacing_xyz=[1.0, 1.0, 1.0],
            shape_zyx=list(shape),
            frame="e2e/world",
            voxel_um=1000,
        ),
        dict(converged=True, dtype="float32"),
        1.0,
    )
    afv_path = tmp_path / "fibres.afv"
    # Fibre 1 spans a single sheet with constant 0.3*x+0.05*y = 1.5; Fibre 2 jumps wraps.
    good_f = np.array([[5.0, 0.0, 4.0], [4.0, 6.0, 4.0], [3.5, 9.0, 4.0]], dtype=np.float64)
    jump_f = np.array([[2.0, 2.0, 7.0], [2.0, 4.0, 7.0], [9.0, 6.0, 7.0], [9.0, 8.0, 7.0]], dtype=np.float64)
    _make_afv(afv_path, [(1, good_f), (2, jump_f)])

    cfg_path = tmp_path / "dataset.json"
    cfg_path.write_text(
        json.dumps(
            dict(
                schema="winding-dataset-v1",
                frame="e2e/world",
                voxel_um=1000,
                grid=dict(origin_xyz=[0.0, 0.0, 0.0], spacing_xyz=[1.0, 1.0, 1.0], shape_zyx=list(shape)),
                sheet_step=1.0,
                calibration="synthetic e2e calibration",
                afv=dict(
                    path=str(afv_path),
                    native_frame="e2e/native",
                    native_voxel_um=[1000, 1000, 1000],
                    scale_xyz=[1.0, 1.0, 1.0],
                    offset_xyz=[0.0, 0.0, 0.0],
                ),
                sources=dict(
                    ct=dict(
                        path=str(ct_path), frame="e2e/world", origin_xyz=[0.0, 0.0, 0.0], spacing_xyz=[1.0, 1.0, 1.0]
                    ),
                    winding_tiles=dict(
                        path=str(manifest["manifest_path"]), sha256=manifest["manifest_sha256"], frame="e2e/world"
                    ),
                ),
                prediction=dict(
                    normal_encoding="winding_phase",
                    density_scale=1.0,
                    surface_threshold=0.5,
                    material_weight=1.0,
                    background_weight=0.1,
                ),
                orientation=dict(mode="tile_sync"),
                artifacts=dict(reference_field=dict(path=str(ref_path), sha256=sha256(ref_path))),
                solver=dict(device="cpu", rtol=1e-4, maxiter=1000),
                constraints=dict(
                    pair_weight=0.5,
                    pitch_mm=0.5,
                    phase_pair_weight=0.25,
                    max_phase_span_turns=5.5,
                    embedding_pair_weight=0.1,
                    embedding_min_cosine=0.8,
                    afv_cut_phase_turns=0.45,
                    afv_cut_min_cosine=0.25,
                ),
                context=dict(
                    exterior_faces=["x_min"],
                    exterior_authority="synthetic black ct outer face",
                    halo=3,
                    sweeps=6,
                    arrival_max_nodes_per_axis=10,
                    profile_step_mm=0.05,
                ),
            )
        )
    )

    out_global = tmp_path / "run_global"
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_coherence.py", "global", "--config", str(cfg_path), "--output", str(out_global), "--stages", "B2"],
    )
    assert run_coherence.main() == 0
    g_audit = json.loads((out_global / "constraint-audit.json").read_text())
    assert g_audit["afv_breaks"]["cuts_inserted"] >= 1
    assert g_audit["winding_model_constraints"]["phase_pairs"] > 0
    assert (out_global / "winding_model_constraints.npz").is_file()

    out_pilot = tmp_path / "run_pilot"
    monkeypatch.setattr(
        sys, "argv", ["run_coherence.py", "continuous-pilot", "--config", str(cfg_path), "--output", str(out_pilot)]
    )
    assert run_coherence.main() == 0
    pilot_res = json.loads((out_pilot / "RESULTS.json").read_text())
    assert pilot_res["cases"]["continuous_pilot"]["converged"] is True

    out_local = tmp_path / "run_local"
    monkeypatch.setattr(
        sys, "argv", ["run_coherence.py", "local", "--config", str(cfg_path), "--output", str(out_local)]
    )
    assert run_coherence.main() == 0
    local_res = json.loads((out_local / "RESULTS.json").read_text())
    assert local_res["cases"]["B2"]["converged"] is True

    out_whole = tmp_path / "run_whole"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "whole_reference.py",
            "--config",
            str(cfg_path),
            "--output",
            str(out_whole),
            "--constraint-mode",
            "robust_consensus",
        ],
    )
    whole_reference.main()
    assert (out_whole / "coarse.npy").is_file()
    w_audit = json.loads((out_whole / "continuous-audit.json").read_text())
    assert w_audit["afv_breaks"]["fibres_cut"] == 1
    assert w_audit["winding_model_constraints"]["total_pairs"] > 0


def test_volume_mode_downsampling_frustrated_cycle_and_validation(tmp_path: Path):
    # 1. Frustrated 3-cycle Z2 sync
    dummy_tiles = [
        WindingTile(
            tile_id=f"t{k}",
            origin_xyz=np.zeros(3),
            spacing_xyz=np.ones(3),
            shape_zyx=(3, 3, 3),
            surface_prob=np.ones((3, 3, 3), dtype=np.float32),
            normal_xyz=np.ones((3, 3, 3, 3), dtype=np.float32),
            phase=np.zeros((3, 3, 3), dtype=np.float64),
            embedding=None,
            feather=np.ones((3, 3, 3), dtype=np.float32),
            grad_phi_xyz=np.zeros((3, 3, 3, 3), dtype=np.float64),
        )
        for k in range(3)
    ]
    signs, audit = synchronize_tile_signs(dummy_tiles, pairwise_couplings={(0, 1): 5.0, (1, 2): 5.0, (0, 2): -1.0})
    assert signs.tolist() == [1, 1, 1]
    assert audit["frustrated_edges"] == 1
    assert audit["frustrated_edge_fraction"] == pytest.approx(1.0 / 3.0)

    p_signs, p_audit = synchronize_tile_signs(dummy_tiles, mode="provided", pairwise_couplings={(0, 1): -2.0})
    assert p_signs.tolist() == [1, 1, 1] and p_audit["global_gauge_authority"] == "provided"

    # 2. Single-volume winding_phase with 2x downsampling + 4D embedding (anti-aliasing path)
    src_shape = (10, 10, 10)
    z, y, x = np.meshgrid(np.arange(10), np.arange(10), np.arange(10), indexing="ij")
    phase = (0.5 * x).astype(np.float32)
    emb = _sheet_embedding(phase, dim=6)
    arrays = dict(
        ct=np.full(src_shape, 100, dtype=np.uint8),
        surface=np.full(src_shape, 0.9, dtype=np.float32),
        nx=np.ones(src_shape, dtype=np.float32),
        ny=np.zeros(src_shape, dtype=np.float32),
        nz=np.zeros(src_shape, dtype=np.float32),
        phase=phase,
        embedding=emb,
    )
    src_paths = {}
    for name, val in arrays.items():
        p = tmp_path / f"{name}.npy"
        np.save(p, val)
        src_paths[name] = p
    afv_path = tmp_path / "f.afv"
    _make_afv(afv_path, [(1, np.array([[2.0, 2.0, 2.0], [2.0, 6.0, 2.0]]))])
    src_meta = {
        name: dict(path=str(p), frame="vol/world", origin_xyz=[0.0, 0.0, 0.0], spacing_xyz=[1.0, 1.0, 1.0])
        for name, p in src_paths.items()
    }
    cfg = tmp_path / "vol_dataset.json"
    base_cfg = dict(
        schema="winding-dataset-v1",
        frame="vol/world",
        voxel_um=1000,
        grid=dict(origin_xyz=[1.0, 1.0, 1.0], spacing_xyz=[2.0, 2.0, 2.0], shape_zyx=[4, 4, 4]),
        sheet_step=1.0,
        calibration="vol test",
        afv=dict(
            path=str(afv_path),
            native_frame="vol/n",
            native_voxel_um=[1000, 1000, 1000],
            scale_xyz=[1.0, 1.0, 1.0],
            offset_xyz=[0.0, 0.0, 0.0],
        ),
        sources=src_meta,
        prediction=dict(
            normal_encoding="winding_phase",
            density_scale=1.0,
            surface_threshold=0.5,
            surface_scale=1.0,
            material_weight=1.0,
            background_weight=0.1,
        ),
        orientation=dict(mode="provided"),
    )
    cfg.write_text(json.dumps(base_cfg))
    ds = load_dataset(cfg)
    target, weights, _, meta = load_paris_box(
        [1.0, 1.0, 1.0], [9.0, 9.0, 9.0], spacing=[2.0, 2.0, 2.0], dataset=ds, shape_zyx=[4, 4, 4]
    )
    assert target.shape == (4, 4, 4, 3) and np.allclose(target[..., 0], 0.5, atol=0.05)
    assert meta["winding_observations"]["manifest"]["has_embedding"] is True
    assert sample_surface_probability(ds, [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [4, 4, 4]).shape == (4, 4, 4)

    # 3. Validation checks
    bad_span = json.loads(json.dumps(base_cfg))
    bad_span["constraints"] = dict(max_phase_span_turns=6.5)
    (tmp_path / "bad_span.json").write_text(json.dumps(bad_span))
    with pytest.raises(ValueError, match="max_phase_span_turns"):
        load_dataset(tmp_path / "bad_span.json")

    bad_legacy = json.loads(json.dumps(base_cfg))
    bad_legacy["prediction"]["normal_encoding"] = "signed_xyz"
    bad_legacy["sources"]["density"] = bad_legacy["sources"]["surface"]
    bad_legacy["constraints"] = dict(phase_pair_weight=1.0)
    (tmp_path / "bad_legacy.json").write_text(json.dumps(bad_legacy))
    with pytest.raises(ValueError, match="winding_phase"):
        load_dataset(tmp_path / "bad_legacy.json")

    # Corrupted tile hash
    tile_file = tmp_path / "tile.npz"
    np.savez(tile_file, surface_prob=arrays["surface"], normal_xyz=emb[..., :3], phase=phase)
    man = tmp_path / "bad_tiles.json"
    man.write_text(
        json.dumps(
            dict(
                schema="winding-tiles-v1",
                frame="vol/world",
                voxel_um=1000,
                spacing_xyz=[1.0, 1.0, 1.0],
                tiles=[
                    dict(
                        id="t0",
                        path=tile_file.name,
                        sha256="0" * 64,
                        origin_xyz=[0.0, 0.0, 0.0],
                        shape_zyx=[10, 10, 10],
                    )
                ],
            )
        )
    )
    with pytest.raises(ValueError, match="hash mismatch"):
        load_winding_tiles_manifest(dict(path=str(man), frame="vol/world"))

    # Stencil concatenation sanity + orient_tile_normals_to_phase
    aligned, _ = orient_tile_normals_to_phase(emb[..., :3], phase, arrays["surface"], [1.0, 1.0, 1.0])
    assert aligned.shape == (10, 10, 10, 3)
    assert concat_stencil_constraints([None]) is None
    st_pairs = StencilConstraints.pairs(
        [[1.0, 2.0, 2.0]], [[3.0, 2.0, 2.0]], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], (6, 6, 6), targets=[2.0]
    )
    st_cons = StencilConstraints.consensus(
        [[1.0, 1.0, 1.0], [1.0, 3.0, 1.0]], [0, 0], [1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], (6, 6, 6)
    )
    combined = concat_stencil_constraints([st_pairs, st_cons])
    assert combined is not None and len(combined._weights) == 3
    assert combined._targets[0] == 2.0 and combined._groups[1] == 0 and combined._groups[2] == 0

    # Extra branch coverage: offset/channel-first 4D embedding + zero-weight constraints + exporter CLI check
    emb_cf = np.moveaxis(_sheet_embedding(np.zeros((12, 12, 12)), dim=4), -1, 0)
    emb_cf_path = tmp_path / "emb_cf.npy"
    np.save(emb_cf_path, emb_cf)
    resamp_cfg = json.loads(json.dumps(base_cfg))
    resamp_cfg["sources"]["embedding"] = dict(
        path=str(emb_cf_path), frame="vol/world", origin_xyz=[-1.0, -1.0, -1.0], spacing_xyz=[1.0, 1.0, 1.0]
    )
    (tmp_path / "resamp.json").write_text(json.dumps(resamp_cfg))
    ds_resamp = load_dataset(tmp_path / "resamp.json")
    t_res, _, _, m_res = load_paris_box(
        [1.0, 1.0, 1.0], [9.0, 9.0, 9.0], spacing=[2.0, 2.0, 2.0], dataset=ds_resamp, shape_zyx=[4, 4, 4]
    )
    assert t_res.shape == (4, 4, 4, 3) and m_res["winding_observations"]["manifest"]["has_embedding"] is True

    # Out-of-bounds volume support rejection
    with pytest.raises(ValueError, match="outside phase volume support"):
        load_paris_box(
            [20.0, 0.0, 0.0], [28.0, 8.0, 8.0], spacing=[2.0, 2.0, 2.0], dataset=load_dataset(cfg), shape_zyx=[4, 4, 4]
        )

    # Duplicate / nonfinite manifest rejection
    bad_dup = tmp_path / "dup.json"
    bad_dup.write_text('{"schema": "winding-tiles-v1", "schema": "winding-tiles-v1"}')
    with pytest.raises(ValueError, match="duplicate"):
        load_winding_tiles_manifest(dict(path=str(bad_dup), frame="vol/world"))

    # Zero constraint weights return None cleanly; bad spans rejected
    s_none, q_none, c_meta = compile_winding_model_constraints(
        [dummy_tiles[0]], np.array([1], dtype=np.int8), [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], (3, 3, 3), sheet_step=1.0
    )
    assert s_none is None and q_none is None and c_meta["phase_pairs"] == 0
    with pytest.raises(ValueError, match="max_phase_span_turns"):
        compile_winding_model_constraints(
            [dummy_tiles[0]],
            np.array([1], dtype=np.int8),
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            (3, 3, 3),
            sheet_step=1.0,
            max_phase_span_turns=7.0,
        )

    # Exporter CLI SHA mismatch guard + mocked run
    tools_dir = str(ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import export_winding_surface_tiles as exporter

    fake_ckpt = tmp_path / "ckpt.pt"
    fake_ckpt.write_bytes(b"weights")
    with pytest.raises(ValueError, match="checkpoint SHA-256 mismatch"):
        exporter.main(
            [
                "--ct",
                str(src_paths["ct"]),
                "--output",
                str(tmp_path / "cli_out"),
                "--checkpoint",
                str(fake_ckpt),
                "--checkpoint-sha256",
                "0" * 64,
                "--frame",
                "vol/world",
                "--voxel-um",
                "1000",
                "--side",
                "6",
                "--stride",
                "4",
                "--device",
                "cpu",
            ]
        )

    # 4. Partial winding_tiles coverage rejection & tile array/manifest edge checks
    ok_tile = tmp_path / "ok_tile.npz"
    np.savez(
        ok_tile,
        surface_prob=np.full((6, 6, 6), 0.9, dtype=np.float32),
        normal_xyz=np.broadcast_to(np.array([1.0, 0.0, 0.0], np.float32), (6, 6, 6, 3)).copy(),
        phase=np.broadcast_to(np.arange(6, dtype=np.float32), (6, 6, 6)).copy(),
    )
    valid_man = tmp_path / "valid_tiles.json"
    valid_man_dict = dict(
        schema="winding-tiles-v1",
        frame="vol/world",
        voxel_um=1000,
        spacing_xyz=[1.0, 1.0, 1.0],
        tiles=[
            dict(
                id="ok0",
                path=ok_tile.name,
                sha256=sha256(ok_tile),
                origin_xyz=[0.0, 0.0, 0.0],
                shape_zyx=[6, 6, 6],
            )
        ],
    )
    valid_man.write_text(json.dumps(valid_man_dict))
    partial_cfg = dict(
        schema="winding-dataset-v1",
        frame="vol/world",
        voxel_um=1000,
        grid=dict(origin_xyz=[0.0, 0.0, 0.0], spacing_xyz=[1.0, 1.0, 1.0], shape_zyx=[6, 6, 6]),
        sheet_step=1.0,
        calibration="partial test",
        afv=base_cfg["afv"],
        sources=dict(ct=src_meta["ct"], winding_tiles=dict(path=str(valid_man), frame="vol/world")),
        prediction=dict(
            normal_encoding="winding_phase",
            density_scale=1.0,
            surface_threshold=0.5,
            material_weight=1.0,
            background_weight=0.1,
        ),
        orientation=dict(mode="provided"),
    )
    (tmp_path / "partial_tiles.json").write_text(json.dumps(partial_cfg))
    with pytest.raises(ValueError, match="do not cover"):
        load_paris_box(
            [0.0, 0.0, 0.0],
            [9.0, 6.0, 6.0],
            spacing=[1.0, 1.0, 1.0],
            dataset=load_dataset(tmp_path / "partial_tiles.json"),
            shape_zyx=[6, 6, 9],
        )

    # Manifest validation branches
    with pytest.raises(ValueError, match="manifest hash mismatch"):
        load_winding_tiles_manifest(dict(path=str(valid_man), sha256="0" * 64))
    with pytest.raises(ValueError, match="dataset frame"):
        load_winding_tiles_manifest(dict(path=str(valid_man)), expected_frame="other/frame")
    with pytest.raises(ValueError, match="manifest frame"):
        load_winding_tiles_manifest(dict(path=str(valid_man), frame="other/frame"))
    with pytest.raises(ValueError, match="disagrees"):
        load_winding_tiles_manifest(dict(path=str(valid_man), spacing_xyz=[2.0, 2.0, 2.0]))
    for label, payload, err in [
        ("nonfinite", '{"schema": "winding-tiles-v1", "voxel_um": NaN}', "nonfinite"),
        ("not_obj", "[]", "JSON object"),
        (
            "bad_schema",
            '{"schema": "bad", "frame": "a/b", "voxel_um": 1, "spacing_xyz": [1,1,1], "tiles": []}',
            "schema",
        ),
        (
            "empty_tiles",
            json.dumps(dict(valid_man_dict, tiles=[])),
            "nonempty list",
        ),
        (
            "dup_id",
            json.dumps(dict(valid_man_dict, tiles=[valid_man_dict["tiles"][0], valid_man_dict["tiles"][0]])),
            "unique nonempty",
        ),
    ]:
        bad_p = tmp_path / f"{label}.json"
        bad_p.write_text(payload)
        with pytest.raises(ValueError, match=err):
            load_winding_tiles_manifest(dict(path=str(bad_p)))

    # Channel-first (C, Z, Y, X) and tile validation branches
    cf_tile = tmp_path / "cf_tile.npz"
    cf_emb = _sheet_embedding(np.zeros((4, 4, 4)), dim=4)
    np.savez(
        cf_tile,
        band_p=np.full((1, 4, 4, 4), 0.8, dtype=np.float32),
        normal=np.broadcast_to(np.array([1.0, 0.0, 0.0], np.float32)[:, None, None, None], (3, 4, 4, 4)).copy(),
        phase=np.broadcast_to(np.arange(4, dtype=np.float32), (1, 4, 4, 4)).copy(),
        embedding=np.moveaxis(cf_emb, -1, 0),
    )
    loaded_cf = load_tile_arrays(
        dict(
            id="cf",
            path=str(cf_tile),
            sha256=sha256(cf_tile),
            origin_xyz=[0.0, 0.0, 0.0],
            spacing_xyz=[1.0, 1.0, 1.0],
            shape_zyx=[4, 4, 4],
        )
    )
    assert loaded_cf.normal_xyz.shape == (4, 4, 4, 3) and loaded_cf.embedding is not None
    assert loaded_cf.embedding.shape == (4, 4, 4, 4)
    with pytest.raises(ValueError, match="4D"):
        np.savez(
            tmp_path / "bad_nd.npz",
            surface_prob=np.zeros((4, 4, 4)),
            normal_xyz=np.zeros((4, 4, 4)),
            phase=np.zeros((4, 4, 4)),
        )
        load_tile_arrays(
            dict(
                id="b1",
                path=str(tmp_path / "bad_nd.npz"),
                origin_xyz=[0, 0, 0],
                spacing_xyz=[1, 1, 1],
                shape_zyx=[4, 4, 4],
            )
        )
    with pytest.raises(ValueError, match="embedding dimension"):
        np.savez(
            tmp_path / "bad_emb1.npz",
            surface_prob=np.full((4, 4, 4), 0.5),
            normal_xyz=np.zeros((4, 4, 4, 3)),
            phase=np.zeros((4, 4, 4)),
            embedding=np.zeros((4, 4, 4, 1), dtype=np.float32),
        )
        load_tile_arrays(
            dict(
                id="b2",
                path=str(tmp_path / "bad_emb1.npz"),
                origin_xyz=[0, 0, 0],
                spacing_xyz=[1, 1, 1],
                shape_zyx=[4, 4, 4],
            )
        )
    with pytest.raises(ValueError, match="dimensions >= 2"):
        tile_feather_weights((1, 4, 4))

    # Zarr 4D embedding + bad SHA check
    z_emb_path = tmp_path / "emb.zarr"
    z_arr = zarr.create_array(str(z_emb_path), zarr_format=3, shape=(*src_shape, 4), dtype="float32", fill_value=0)
    z_arr[:] = _sheet_embedding(phase, dim=4)
    z_cfg = json.loads(json.dumps(base_cfg))
    z_cfg["sources"]["embedding"] = dict(
        path=str(z_emb_path),
        frame="vol/world",
        origin_xyz=[0.0, 0.0, 0.0],
        spacing_xyz=[1.0, 1.0, 1.0],
        missing_chunks="fill_value",
    )
    (tmp_path / "zarr_vol.json").write_text(json.dumps(z_cfg))
    _, _, _, z_meta = load_paris_box(
        [1.0, 1.0, 1.0],
        [9.0, 9.0, 9.0],
        spacing=[2.0, 2.0, 2.0],
        dataset=load_dataset(tmp_path / "zarr_vol.json"),
        shape_zyx=[4, 4, 4],
    )
    assert z_meta["winding_observations"]["manifest"]["has_embedding"] is True

    # Centerline points loader + validation
    cp_path = tmp_path / "centerline.json"
    cp_path.write_text(json.dumps(dict(control_points=[dict(x=1.0, y=1.0, z=float(z0)) for z0 in (0, 2, 4)])))
    pts = load_centerline_points(
        dict(
            frame="vol/world",
            orientation=dict(centerline=dict(path=str(cp_path), sha256=sha256(cp_path), frame="vol/world")),
        )
    )
    assert pts is not None and pts.shape == (3, 3)
    with pytest.raises(ValueError, match="mismatch"):
        load_centerline_points(
            dict(
                frame="vol/world",
                orientation=dict(centerline=dict(path=str(cp_path), sha256="0" * 64, frame="vol/world")),
            )
        )

    # Large-component k > 256 power-iteration Z2 sign sync + empty guard
    with pytest.raises(ValueError, match="at least one"):
        synchronize_tile_signs([])
    tiny_prob = np.ones((2, 2, 2), dtype=np.float32)
    tiny_n = np.broadcast_to(np.array([1.0, 0.0, 0.0], np.float32), (2, 2, 2, 3)).copy()
    tiny_phi = np.zeros((2, 2, 2), dtype=np.float64)
    tiny_w = np.ones((2, 2, 2), dtype=np.float32)
    big_tiles = [
        WindingTile(
            tile_id=f"b_{idx}",
            origin_xyz=np.array([float(idx * 10), 0.0, 0.0]),
            spacing_xyz=np.ones(3),
            shape_zyx=(2, 2, 2),
            surface_prob=tiny_prob,
            normal_xyz=tiny_n,
            phase=tiny_phi,
            embedding=None,
            feather=tiny_w,
            grad_phi_xyz=tiny_n.astype(np.float64),
        )
        for idx in range(260)
    ]
    big_signs, big_audit = synchronize_tile_signs(big_tiles, pairwise_couplings={(i, i + 1): -1.0 for i in range(259)})
    assert big_audit["frustrated_edges"] == 0
    assert big_signs.tolist() == [1 if idx % 2 == 0 else -1 for idx in range(260)]

    # Anchor-to-anchor wide-gap fallback when normal rays stay orthogonal to sheet gap
    gap_shape = (6, 6, 12)
    gap_prob = np.zeros(gap_shape, dtype=np.float32)
    gap_prob[:, :, 1] = 0.95
    gap_prob[:, :, 9] = 0.95
    gap_phi = np.zeros(gap_shape, dtype=np.float64)
    gap_phi[:, :, 9] = 3.0
    gap_n = np.zeros((*gap_shape, 3), dtype=np.float32)
    gap_n[..., 1] = 1.0  # normal along +Y misses x=1 <-> x=9 ray probes
    gap_tile = WindingTile(
        tile_id="gap",
        origin_xyz=np.zeros(3),
        spacing_xyz=np.ones(3),
        shape_zyx=gap_shape,
        surface_prob=gap_prob,
        normal_xyz=gap_n,
        phase=gap_phi,
        embedding=_sheet_embedding(gap_phi, dim=6),
        feather=np.ones(gap_shape, dtype=np.float32),
        grad_phi_xyz=gap_n.astype(np.float64),
    )
    gap_stencil, gap_quad, gap_audit = compile_winding_model_constraints(
        [gap_tile],
        np.array([1], dtype=np.int8),
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        gap_shape,
        sheet_step=1.0,
        phase_pair_weight=2.0,
        max_pairs_per_tile=500,
    )
    assert gap_stencil is not None and gap_quad is not None and gap_audit["phase_pairs"] > 0
