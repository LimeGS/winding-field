"""Exercise exterior constraints through real block solves and persisted checkpoints."""

import json

import numpy as np
import pytest
from test_block_coarse import field, run

from constraint_templates import StencilConstraints
from field_store import BlockStore

SHAPE = (4, 4, 8)
CHUNK = 4
LEFT, RIGHT = (1, 1, 2), (1, 1, 6)  # The other endpoint is beyond each halo.
PAIR_WEIGHT = 10.0


def _box(lo, hi):
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def _case(gradient_x=0.0, pair_target=0.0):
    gradient = np.zeros((*SHAPE, 3), np.float32)
    gradient[..., 0] = gradient_x
    weights = np.ones(SHAPE, np.float32)
    support = np.ones(SHAPE, bool)

    def observations(lo, hi):
        crop = _box(lo, hi)
        return gradient[crop], weights[crop], support[crop], {}

    pairs = StencilConstraints.pairs(
        [LEFT[::-1]], [RIGHT[::-1]], (0, 0, 0), (1, 1, 1), SHAPE, weight=PAIR_WEIGHT, targets=pair_target
    )
    return dict(
        shape=SHAPE,
        identity={"fixture": "exterior-residual"},
        load_observations=observations,
        origin_xyz=(0, 0, 0),
        spacing_xyz=(1, 1, 1),
        constraints=pairs,
        halo=1,
        coarse_factor=2,
        coarse_floor=0.0,
        coarse_workers=1,
        rtol=1e-11,
    )


def _seed(root, base, initial):
    run(root, base, CHUNK, stop=lambda: True)
    meta = json.loads((root / "CHECKPOINT.json").read_bytes())
    with BlockStore(root, SHAPE, CHUNK, meta["identity"], resume=True) as store:
        for k in range(2):
            box = initial[:, :, k * CHUNK : (k + 1) * CHUNK]
            store.commit((0, 0, k), box, meta["progress"], np.ones(box.shape, bool))


def _anchored_case(**options):
    prescribed = np.full(SHAPE, np.nan)
    prescribed[RIGHT] = 3.0
    base = dict(_case(), fixed=lambda lo, hi: prescribed[_box(lo, hi)], sweeps=1)
    return dict(base, **options), np.nan_to_num(prescribed)


def test_single_level_left_core_reads_prescribed_exterior_before_its_first_commit(tmp_path):
    base, initial = _anchored_case(coarse_factor=None)
    cold, seeded = tmp_path / "cold", tmp_path / "seeded"
    run(cold, base, CHUNK)
    _seed(seeded, base, initial)
    run(seeded, base, CHUNK, resume=True)
    cold_field, _ = field(cold)
    seeded_field, _ = field(seeded)
    # The first crop has a zero halo and a distant prescribed value of 3. Its pair pulls LEFT upwards.
    assert 0.0 < seeded_field[LEFT] < 3.0
    np.testing.assert_array_equal(cold_field[:, :, :CHUNK], seeded_field[:, :, :CHUNK])


@pytest.mark.parametrize("seeded", [False, True], ids=["cold", "seeded-anchor"])
@pytest.mark.parametrize("colours", [0, 8], ids=["sequential", "colour-batches"])
def test_remote_prescribed_endpoint_stays_fixed_during_coarse_and_local_solves(tmp_path, seeded, colours):
    base, initial = _anchored_case(colours=colours)
    if colours:
        base.update(checkpoint="sweep", cache_bytes=10**6, local_workers=2)
    root = tmp_path / "field"
    if seeded:
        _seed(root, base, initial)
    run(root, base, CHUNK, resume=seeded)
    # The one anchor fixes the constant solution. It is represented exactly in this coarse space.
    values, meta = field(root)
    # At sweep entry six free neighbours receive +3 from the anchor, and LEFT receives +30.
    expected_norm = 3.0 * np.sqrt(6 + PAIR_WEIGHT**2)
    assert meta["progress"]["coarse"]["residual_norm"] == pytest.approx(expected_norm)
    np.testing.assert_allclose(values, 3.0, atol=1e-9, rtol=0)


def _whole_residual_norm(values, gradient_x, pair_target):
    """Global b - A w from unit grid edges and the single signed pair, with the origin pinned."""
    residual = np.zeros_like(values)
    for axis in range(3):
        low, high = [slice(None)] * 3, [slice(None)] * 3
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        flux = (gradient_x if axis == 2 else 0.0) - np.diff(values, axis=axis)
        residual[tuple(low)] -= flux
        residual[tuple(high)] += flux
    pair = PAIR_WEIGHT * (pair_target - (values[LEFT] - values[RIGHT]))
    residual[LEFT] += pair
    residual[RIGHT] -= pair
    residual[0, 0, 0] = 0.0
    return float(np.linalg.norm(residual))


@pytest.mark.parametrize("gradient_x,pair_target", [(1.0, 0.75), (0.0, 0.0)], ids=["nonzero-rhs", "zero-rhs"])
def test_cut_free_pair_uses_global_reference_norm_after_resume(tmp_path, gradient_x, pair_target):
    root = tmp_path / "field"
    base = dict(_case(gradient_x, pair_target), sweeps=2)
    initial = np.indices(SHAPE)[2].astype(float) ** 2
    _seed(root, base, initial)
    checkpoint = root / "CHECKPOINT.json"

    def first_sweep_complete():
        return bool(json.loads(checkpoint.read_bytes())["progress"].get("completed_sweeps"))

    reference = _whole_residual_norm(np.zeros(SHAPE), gradient_x, pair_target)
    before = initial
    for sweep in (1, 2):
        receipt = run(root, base, CHUNK, resume=True, stop=first_sweep_complete if sweep == 1 else None)
        assert receipt["status"] == ("CHECKPOINTED_STOP" if sweep == 1 else "SWEEP_BUDGET_REACHED")
        after, meta = field(root)
        progress = meta["progress"]
        state = progress["coarse"]
        # Coarse diagnostics describe the field *at sweep entry*. A decoded zero gauge may round on commit.
        before[0, 0, 0] = 0.0
        expected = _whole_residual_norm(before, gradient_x, pair_target)
        assert state["sweep"] == sweep
        assert state["residual_norm"] == pytest.approx(expected, rel=1e-10, abs=1e-12)
        if reference:
            assert state["relative_residual"] == pytest.approx(expected / reference, rel=1e-10)
        else:
            assert state["relative_residual"] is None
        assert progress["coarse_operator"]["reference_residual_norm"] == pytest.approx(reference)
        before = after
