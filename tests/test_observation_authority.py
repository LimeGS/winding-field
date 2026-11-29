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


def test_tile_comparison_pass_distinguishes_global_equation_residual(tmp_path):
    from coarse_reference import compare_pilot_outputs, run_pilot_arrays

    rng = np.random.default_rng(1)
    shape = (15, 17, 31)
    target = 0.001 * rng.normal(size=(*shape, 3)).astype("f4")
    *_, info = run_pilot_arrays(
        target,
        np.ones(shape, np.float32),
        [1.0] * 3,
        halo=1,
        sweeps=1,
        rtol=1e-4,
        maxiter=4000,
        sheet_step=1,
        output=tmp_path,
    )
    assert info["comparison_passed"]
    assert info["status"] == "FAIL"
    assert info["passes"][-1]["global_relative_residual"] > info["configuration"]["rtol"]
    assert not info["global_residual_converged"]
    # Simulate a previous producer that used PASS for the comparison gates alone.
    info["status"] = "PASS"
    (tmp_path / "receipt.json").write_text(json.dumps(info))
    comparison = compare_pilot_outputs(tmp_path, tmp_path)
    assert comparison["interior_p95_sheets"] == 0
    assert comparison["status"] == "FAIL" and not comparison["gates"]["cases_pass"]


@pytest.mark.parametrize(
    "dtype,background,other",
    [
        (np.int32, 2**24, 2**24 + 1),
        (np.int64, -(2**63), -(2**63) + 1),
        (np.uint64, 2**64 - 1, 2**64 - 2),
        (np.float64, 0.0, 1e-50),
    ],
)
def test_fractional_ct_sampling_preserves_native_anchor_codes(tmp_path, dtype, background, other):
    path = arrival_dataset(tmp_path / "inputs")
    config = json.loads(path.read_text())
    shape = tuple(config["grid"]["shape_zyx"])
    config["context"]["black_value"] = background
    # Halfway between CT voxels: nearest-neighbour sampling chooses the upper one.
    ct_source = config["sources"]["ct"]
    ct_source["origin_xyz"][0] -= ct_source["spacing_xyz"][0] / 2
    data = np.full((*shape[:2], shape[2] + 1), other, dtype)
    data[0, :, 1] = background
    np.save(path.parent / "ct.npy", data)
    path.write_text(json.dumps(config))
    _, _, fixed, meta = observations(load_dataset(path))
    expected = np.zeros(shape, bool)
    expected[0, :, 0] = True
    np.testing.assert_array_equal(np.isfinite(fixed), expected)
    assert meta["anchor_source_receipts"][0]["dtype"] == np.dtype(dtype).name


@pytest.mark.parametrize(
    "values,background",
    [
        (np.array([0], np.float32), 1e-50),
        (np.array([2**53], np.float64), 2**53 + 1),
        (np.array([2**64 - 1], np.uint64), float(2**64)),
        (np.array([0], np.int16), 0.5),
    ],
)
def test_unrepresentable_background_matches_no_samples(values, background):
    from paris_data import black_mask

    assert not black_mask(values, background).any()


def test_arrival_seed_files_use_exact_ct_codes(tmp_path):
    path = arrival_dataset(tmp_path / "inputs")
    config = json.loads(path.read_text())
    config["solver"].pop("rtol")
    shape = tuple(config["grid"]["shape_zyx"])
    ct = np.full(shape, 255, np.float64)
    ct[:, :, 0] = 0
    ct[1, 2, 0] = 1e-50
    np.save(path.parent / "ct.npy", ct)
    path.write_text(json.dumps(config))
    dataset = load_dataset(path)
    for runner, name, file in [(local_run, "local", "B5-seeds.npy"), (arrival_boundary_run, "boundary", "seeds.npy")]:
        out = tmp_path / name
        runner(dataset, out, "cpu")
        np.testing.assert_array_equal(np.load(out / file), ct == 0)


@pytest.mark.parametrize(
    "damage", [None, "rounded_anchor", "extra_interior", "missing_pin", "nonzero_pin", "empty_faces"]
)
def test_cache_checks_fixed_values_against_declared_ct(tmp_path, damage):
    from patch_check import sha256

    path = arrival_dataset(tmp_path / "inputs")
    config = json.loads(path.read_text())
    ct = np.load(path.parent / "ct.npy").astype(np.float64)
    ct[2, 2, 0] = 1e-50
    np.save(path.parent / "ct.npy", ct)
    target, weights, fixed, metadata = observations(load_dataset(path))
    if damage == "rounded_anchor":
        fixed[2, 2, 0] = 0
    elif damage == "extra_interior":
        fixed[1, 2, 4] = 0
    elif damage == "missing_pin":
        fixed[0, 0, 0] = np.nan
    elif damage == "nonzero_pin":
        fixed[0, 0, 0] = 3
    elif damage == "empty_faces":
        config["context"]["exterior_faces"] = []
    cache = {}
    for name, values in dict(target=target, weights=weights, fixed=fixed).items():
        p = path.parent / f"{name}.npy"
        np.save(p, values)
        cache[name] = dict(path=p.name, sha256=sha256(p))
    p = path.parent / "cache.json"
    p.write_text(json.dumps(metadata))
    cache["metadata"] = dict(path=p.name, sha256=sha256(p))
    config["cache"] = cache
    path.write_text(json.dumps(config))
    if damage:
        with pytest.raises(ValueError, match="cached fixed values"):
            observations(load_dataset(path))
    else:
        np.testing.assert_array_equal(observations(load_dataset(path))[2], fixed)


def test_raw_face_runner_preserves_exact_global_sample_index(tmp_path):
    from paris_data import sample_source

    path = arrival_dataset(tmp_path / "inputs", face="x_max")
    config = json.loads(path.read_text())
    grid = config["grid"]
    grid["shape_zyx"][2] = 2
    grid["origin_xyz"][0] = np.nextafter(0.25, 0)
    grid["spacing_xyz"][0] = 0.25
    for source in config["sources"].values():
        source["origin_xyz"][0] = 0
        source["spacing_xyz"][0] = 1
    shape = tuple(grid["shape_zyx"])
    ct = np.full(shape, 255, np.uint8)
    ct[0, :, 0] = ct[1:, :, 1] = 0
    np.save(path.parent / "ct.npy", ct)
    path.write_text(json.dumps(config))
    dataset = load_dataset(path)
    volume = sample_source(dataset, "ct", grid["origin_xyz"], grid["spacing_xyz"], shape, order=0)
    _, _, fixed, meta = observations(dataset)
    np.testing.assert_array_equal(volume[:, :, 1], ct[:, :, 0])
    np.testing.assert_array_equal(np.isfinite(fixed[:, :, 1]), volume[:, :, 1] == 0)
    assert meta["anchor_source_receipts"][0]["crop_hi_zyx"][2] == 1


def test_background_classification_and_nearest_sampling_reject_denormal_flushing():
    import torch

    from paris_data import black_mask
    from physical_grid import sample_volume

    tiny = np.array([1], np.uint32).view(np.float32).reshape(1, 1, 1)
    assert not black_mask(tiny, 0).any()
    try:
        if not torch.set_flush_denormal(True):
            pytest.skip("the host cannot enable denormal flushing")
        with pytest.raises(ValueError, match="gradual underflow"):
            black_mask(tiny, 0)
        with pytest.raises(ValueError, match="gradual underflow"):
            sample_volume(tiny, [0] * 3, [1] * 3, [1] * 3, [1] * 3, order=0, dtype=None)
    finally:
        torch.set_flush_denormal(False)
