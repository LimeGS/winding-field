#!/usr/bin/env python3
"""Decoupled tiled inference exporter producing SHA-pinned winding-tiles-v1 bundles.

Runs only AtlasSurfaceModel.encode_volume (DINOvol + 3D U-Net winding heads) over
overlapping ZYX crops (default 192^3, stride 128), skipping the 49x49 surface decoder.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray

BASE = Path(__file__).resolve().parents[1]
if str(BASE / "src") not in sys.path:
    sys.path.insert(0, str(BASE / "src"))

from dataset_config import frame as validate_frame
from dataset_config import positive, xyz
from patch_check import sha256


def standardise_ct_crop(ct: torch.Tensor) -> torch.Tensor:
    """Exact match to atlas_mini_h.standardise over a 5D (B, 1, D, H, W) tensor."""
    x = ct.float()
    if x.ndim == 3:
        x = x[None, None]
    elif x.ndim == 4:
        x = x[:, None]
    elif x.ndim != 5 or x.shape[1] != 1:
        raise ValueError("CT crop must have shape (D,H,W), (B,D,H,W), or (B,1,D,H,W)")
    mean = x.mean((2, 3, 4), keepdim=True)
    std = x.std((2, 3, 4), keepdim=True).clamp(min=1.0)
    return (x - mean) / std


def tile_starts_1d(length: int, side: int, stride: int) -> list[int]:
    """Tile start indices along one axis covering [0, length) with terminal anchor."""
    if type(length) is not int or type(side) is not int or type(stride) is not int:
        raise ValueError("length, side, and stride must be integers")
    if side < 2 or stride < 1 or length < side:
        raise ValueError(f"invalid tiling geometry: length={length}, side={side}, stride={stride}")
    last = length - side
    starts = list(range(0, last + 1, stride))
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def _to_numpy(value: Any) -> NDArray[Any]:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _scalar_field(arr: NDArray[Any], side_zyx: tuple[int, int, int], name: str) -> NDArray[Any]:
    if arr.ndim == 5 and arr.shape[:2] == (1, 1):
        arr = arr[0, 0]
    elif arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape != side_zyx:
        raise ValueError(f"{name} output shape {arr.shape} differs from crop {side_zyx}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} output contains nonfinite values")
    return arr


def _vector_field(arr: NDArray[Any], side_zyx: tuple[int, int, int], expected_c: int | None, name: str) -> NDArray[Any]:
    if arr.ndim == 5 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 4:
        raise ValueError(f"{name} output must be 4D (C,Z,Y,X) or (Z,Y,X,C), got {arr.shape}")
    if arr.shape[1:] == side_zyx:
        arr = np.moveaxis(arr, 0, -1)
    elif arr.shape[:3] != side_zyx:
        raise ValueError(f"{name} spatial shape {arr.shape} differs from crop {side_zyx}")
    if expected_c is not None and arr.shape[-1] != expected_c:
        raise ValueError(f"{name} expected {expected_c} channels, got {arr.shape[-1]}")
    if expected_c is None and arr.shape[-1] < 2:
        raise ValueError(f"{name} expected >= 2 channels, got {arr.shape[-1]}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} output contains nonfinite values")
    return arr


def export_tiles(
    ct_volume: Any,
    output_dir: str | Path,
    *,
    encode_fn: Callable[[torch.Tensor], dict[str, Any]],
    frame: str,
    voxel_um: float,
    origin_xyz: ArrayLike = (0.0, 0.0, 0.0),
    spacing_xyz: ArrayLike = (1.0, 1.0, 1.0),
    side: int = 192,
    stride: int = 128,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run encode_fn across overlapping cubic crops and write a SHA-pinned winding-tiles-v1 bundle."""
    frame = validate_frame(frame)
    voxel_um = positive(voxel_um, "voxel_um")
    origin = xyz(origin_xyz, "origin_xyz")
    spacing = xyz(spacing_xyz, "spacing_xyz", positive=True)
    if len(ct_volume.shape) != 3:
        raise ValueError("CT input volume must be a 3D ZYX array")
    shape_zyx = tuple(int(v) for v in ct_volume.shape)
    side_zyx = (int(side), int(side), int(side))
    starts_axes = [tile_starts_1d(n, int(side), int(stride)) for n in shape_zyx]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tiles_dir = out / "tiles"
    tiles_dir.mkdir(exist_ok=True)

    tiles_meta: list[dict[str, Any]] = []
    for z0, y0, x0 in itertools.product(*starts_axes):
        crop = np.asarray(ct_volume[z0 : z0 + side, y0 : y0 + side, x0 : x0 + side])
        if crop.shape != side_zyx:
            raise ValueError(f"cropped CT tile shape {crop.shape} differs from {side_zyx}")
        tensor = standardise_ct_crop(torch.from_numpy(np.ascontiguousarray(crop)))
        outputs = encode_fn(tensor)
        if not isinstance(outputs, dict):
            raise ValueError("encode_fn must return a dict of predicted volumetric heads")
        prob_raw = outputs.get("surface_prob", outputs.get("band_p"))
        if prob_raw is None and "band" in outputs:
            band_t = outputs["band"]
            prob_raw = (
                band_t.sigmoid() if isinstance(band_t, torch.Tensor) else 1.0 / (1.0 + np.exp(-np.asarray(band_t)))
            )
        norm_raw = outputs.get("normal_xyz", outputs.get("normal"))
        phase_raw = outputs.get("phase")
        if prob_raw is None or norm_raw is None or phase_raw is None:
            raise ValueError("encode_fn output requires band_p/surface_prob, normal/normal_xyz, and phase")

        prob = np.clip(_scalar_field(_to_numpy(prob_raw), side_zyx, "surface_prob"), 0.0, 1.0).astype(np.float16)
        norm_xyz = _vector_field(_to_numpy(norm_raw), side_zyx, 3, "normal_xyz").astype(np.float16)
        phase = _scalar_field(_to_numpy(phase_raw), side_zyx, "phase").astype(np.float32)

        payload: dict[str, NDArray[Any]] = dict(surface_prob=prob, normal_xyz=norm_xyz, phase=phase)
        if outputs.get("embedding") is not None:
            emb = _vector_field(_to_numpy(outputs["embedding"]), side_zyx, None, "embedding")
            enorm = np.linalg.norm(emb.astype(np.float64), axis=-1, keepdims=True)
            emb_unit = np.divide(
                emb.astype(np.float64),
                np.maximum(enorm, 1e-12),
                out=np.zeros_like(emb, dtype=np.float64),
                where=enorm > 1e-6,
            )
            payload["embedding"] = emb_unit.astype(np.float16)

        tid = f"z{z0:05d}_y{y0:05d}_x{x0:05d}"
        rel_path = Path("tiles") / f"{tid}.npz"
        tile_path = out / rel_path
        np.savez_compressed(tile_path, **payload)
        tile_origin = origin + np.array([x0, y0, z0], dtype=np.float64) * spacing
        tiles_meta.append(
            dict(
                id=tid,
                path=rel_path.as_posix(),
                sha256=sha256(tile_path),
                origin_xyz=tile_origin.tolist(),
                spacing_xyz=spacing.tolist(),
                shape_zyx=list(side_zyx),
            )
        )

    manifest: dict[str, Any] = {
        "schema": "winding-tiles-v1",
        "frame": frame,
        "voxel_um": voxel_um,
        "spacing_xyz": spacing.tolist(),
        "tiles": tiles_meta,
    }
    if metadata:
        for key in ("model", "checkpoint_sha256", "ct_sha256"):
            if metadata.get(key) is not None:
                manifest[key] = metadata[key]
    manifest_path = out / "winding_tiles.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    manifest["manifest_path"] = str(manifest_path)
    manifest["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return manifest


def _open_ct(path: Path) -> Any:
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r", allow_pickle=False)
    import zarr

    return zarr.open(str(path), mode="r")


def _load_atlas_encoder(
    checkpoint_path: Path, checkpoint_sha256: str, device: str
) -> Callable[[torch.Tensor], dict[str, Any]]:
    actual = sha256(checkpoint_path)
    if actual != checkpoint_sha256:
        raise ValueError(f"checkpoint SHA-256 mismatch: expected {checkpoint_sha256}, got {actual}")
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasSurfaceModel

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model = AtlasSurfaceModel(
        surface_dim=int(cfg.get("surface_dim", 384)),
        surface_heads=int(cfg.get("surface_heads", 12)),
        surface_layers=int(cfg.get("surface_layers", 10)),
        embed_dim=int(cfg.get("embed_dim", 32)),
        half_res_winding_heads=bool(cfg.get("half_res_winding_heads", False)),
        detach_physical_heads_for_surface=bool(cfg.get("detach_physical_heads_for_surface", True)),
        token_refine_dilations=tuple(int(d) for d in cfg.get("token_refine_dilations", ())),
        pretrained=False,
    )
    model.load_state_dict(state, strict=False)
    model.eval().to(device)
    dev_type = torch.device(device).type

    @torch.inference_mode()
    def encode(crop: torch.Tensor) -> dict[str, Any]:
        inp = crop.to(device)
        if dev_type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model.encode_volume(inp)
        else:
            out = model.encode_volume(inp)
        return {
            "band_p": out["band_p"],
            "normal": out["normal"],
            "phase": out["phase"],
            "embedding": out["embedding"],
        }

    return encode


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ct", type=Path, required=True, help="3D ZYX CT .npy or .zarr array")
    parser.add_argument("--output", type=Path, required=True, help="output directory for winding_tiles.json + tiles/")
    parser.add_argument("--checkpoint", type=Path, required=True, help="atlas_joint checkpoint .pt path")
    parser.add_argument("--checkpoint-sha256", required=True, help="mandatory lowercase 64-hex checkpoint SHA-256")
    parser.add_argument("--frame", required=True, help="declared world coordinate frame")
    parser.add_argument("--voxel-um", type=float, required=True, help="reference voxel size in micrometres")
    parser.add_argument("--origin-xyz", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    parser.add_argument("--spacing-xyz", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    parser.add_argument("--side", type=int, default=192, help="cubic crop side length (default 192)")
    parser.add_argument("--stride", type=int, default=128, help="sliding crop stride (default 128)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(list(argv) if argv is not None else None)

    ct_sha = sha256(args.ct) if args.ct.is_file() else None
    encode_fn = _load_atlas_encoder(args.checkpoint, args.checkpoint_sha256, args.device)
    ct_volume = _open_ct(args.ct)
    manifest = export_tiles(
        ct_volume,
        args.output,
        encode_fn=encode_fn,
        frame=args.frame,
        voxel_um=args.voxel_um,
        origin_xyz=args.origin_xyz,
        spacing_xyz=args.spacing_xyz,
        side=args.side,
        stride=args.stride,
        metadata={
            "model": args.checkpoint.name,
            "checkpoint_sha256": args.checkpoint_sha256,
            "ct_sha256": ct_sha,
        },
    )
    print(
        json.dumps(
            {
                "schema": manifest["schema"],
                "tiles": len(manifest["tiles"]),
                "manifest_path": manifest["manifest_path"],
                "manifest_sha256": manifest["manifest_sha256"],
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
