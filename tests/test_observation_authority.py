"""Counterexamples for missing CT, B5 support and global tile convergence."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import zarr
from run_coherence import arrival_boundary_run, local_run, observations
from test_dataset_runner import arrival_dataset

from dataset_config import _zarr_chunk_policy, load_dataset


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_missing_ct_is_not_observed_black(tmp_path, zarr_format):
    path = arrival_dataset(tmp_path / "inputs")
    config = json.loads(path.read_text())
    shape = tuple(config["grid"]["shape_zyx"])
    store = path.parent / "ct.zarr"
    array = zarr.open_array(
        str(store), mode="w", zarr_format=zarr_format, shape=shape, chunks=(*shape[:2], 1), dtype="int16", fill_value=0
    )
    array[:, :, 1:] = 255
    config["sources"]["ct"]["path"] = store.name
    path.write_text(json.dumps(config))
    with pytest.raises((FileNotFoundError, ValueError), match="(?i)chunk"):
        observations(load_dataset(path))
    # A complete sparse CT can explicitly identify its fill as observed.
    config["sources"]["ct"]["missing_chunks"] = "fill_value"
    path.write_text(json.dumps(config))
    _, _, fixed, meta = observations(load_dataset(path))
    assert np.all(fixed[:, :, 0] == 0) and np.isnan(fixed[:, :, 1:]).all()
    assert meta["anchor_source_receipts"][0]["missing_chunks"] == "fill_value"
    # Exercise the fallback used by older Zarr 3 clients on unsharded volumes.
    legacy = SimpleNamespace(store=array.store, path=array.path)
    strict = _zarr_chunk_policy(legacy, "error")
    assert np.all(strict[:, :, 1] == 255)
    with pytest.raises(ValueError, match="missing Zarr observation chunk"):
        _ = strict[:, :, 0]


@pytest.mark.parametrize("checksummed", [False, True])
def test_sharded_ct_with_a_present_shard_and_absent_inner_chunk(tmp_path, checksummed):
    path = arrival_dataset(tmp_path / "inputs")
    config = json.loads(path.read_text())
    shape = tuple(config["grid"]["shape_zyx"])
    store = path.parent / "sharded.zarr"
    if checksummed:
        from zarr.codecs import BytesCodec, Crc32cCodec, ShardingCodec

        options = dict(
            chunks=shape,
            serializer=ShardingCodec(chunk_shape=(*shape[:2], 1), codecs=[BytesCodec()]),
            compressors=[Crc32cCodec()],
        )
    else:
        options = dict(chunks=(*shape[:2], 1), shards=shape)
    array = zarr.create_array(str(store), zarr_format=3, shape=shape, dtype="int16", fill_value=0, **options)
    array[:, :, 1:] = 255
    # The x-min chunk has never been written; other inner chunks occupy the same shard.
    assert (store / "c/0/0/0").is_file()
    assert np.all(array[:, :, 0] == 0) and np.all(array[:, :, 1] == 255)
    config["sources"]["ct"]["path"] = store.name
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="cannot verify inner chunks of sharded"):
        observations(load_dataset(path))
    config["sources"]["ct"]["missing_chunks"] = "fill_value"
    path.write_text(json.dumps(config))
    _, _, fixed, meta = observations(load_dataset(path))
    assert np.all(fixed[:, :, 0] == 0) and np.isnan(fixed[:, :, 1:]).all()
    assert meta["anchor_source_receipts"][0]["missing_chunks"] == "fill_value"


def test_arrival_routes_stop_at_conflicting_ct_wall(tmp_path):
    path = arrival_dataset(tmp_path / "inputs")
    cfg = json.loads(path.read_text())
    cfg["solver"].pop("rtol")
    path.write_text(json.dumps(cfg))
    ct_file = path.parent / "ct.npy"
    ct = np.load(ct_file)
    ct[:, :, 3] = 0
    np.save(ct_file, ct)
    dataset = load_dataset(path)
    for runner, name, file in [(local_run, "local", "B5.npy"), (arrival_boundary_run, "boundary", "arrival.npy")]:
        out = tmp_path / name
        receipt = runner(dataset, out, "cpu")["cases"]["B5"]
        field = np.load(out / file)
        assert receipt["contradictory_material_black_ct_nodes"] == ct[:, :, 3].size
        assert np.isfinite(field[:, :, :3]).all()
        assert np.isnan(field[:, :, 3:]).all()


def test_tile_comparison_pass_distinguishes_global_equation_residual():
    from coarse_reference import run_pilot_arrays

    rng = np.random.default_rng(1)
    shape = (15, 17, 31)
    target = 0.001 * rng.normal(size=(*shape, 3)).astype("f4")
    *_, info = run_pilot_arrays(
        target, np.ones(shape, np.float32), [1.0] * 3, halo=1, sweeps=1, rtol=1e-4, maxiter=4000, sheet_step=1
    )
    assert info["status"] == "PASS"
    assert info["passes"][-1]["global_relative_residual"] > info["configuration"]["rtol"]
    assert not info["global_residual_converged"]
