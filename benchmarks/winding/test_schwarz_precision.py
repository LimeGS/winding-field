"""A manufactured affine solution checks signs, units and XYZ/ZYX in the dense oracle."""

import importlib.util
from pathlib import Path

import numpy as np


def test_dense_reference_recovers_affine_field_with_fractional_pairs(monkeypatch):
    spec = importlib.util.spec_from_file_location("schwarz_precision", Path(__file__).with_name("schwarz_precision.py"))
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    slopes = np.array([0.125, -0.25, 0.0625])
    z, y, x = np.indices(bench.SHAPE)
    xyz = np.stack([x, y, z], axis=-1) * bench.SPACING
    truth = 0.375 + xyz @ slopes
    _, weights, anchors = bench.fixture()
    fixed = np.isfinite(anchors)
    anchors[fixed] = truth[fixed]
    monkeypatch.setattr(bench, "PAIR_TARGET", ((bench.A - bench.B) * bench.SPACING) @ slopes)
    target = np.broadcast_to(slopes.astype(np.float32), (*bench.SHAPE, 3))
    reference = bench.dense_reference(target, weights, anchors)
    np.testing.assert_allclose(reference[0], truth, rtol=0, atol=1e-12)
    assert bench.errors(truth, reference)["free_relative_residual"] < 1e-12


def test_throughput_edge_targets_and_fractional_pairs_match_sampled_field(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    import schwarz_throughput as bench

    shape = (4, 6, 8)
    lo = (2, 4, 7)
    hi = np.asarray(lo) + shape
    gradients, _, _, _ = bench.observations({}, hi)(lo, hi)
    truth = bench.field(*bench.xyz_grid(lo, hi))
    for axis in range(3):
        g = gradients[..., 2 - axis].astype(np.float64).swapaxes(0, axis)
        np.testing.assert_allclose((g[:-1] + g[1:]) / 2, np.diff(truth, axis=axis).swapaxes(0, axis), rtol=0, atol=2e-8)

    position = np.array([8.25, 5.5, 3.75])
    base = np.floor(position).astype(int)
    fraction = position - base
    interpolated = 0.0
    for offset in np.ndindex(2, 2, 2):
        zyx = (base + offset)[::-1] - lo
        interpolated += np.prod(np.where(offset, fraction, 1 - fraction)) * truth[tuple(zyx)]
    np.testing.assert_allclose(bench.field(*position), interpolated, rtol=0, atol=1e-14)
