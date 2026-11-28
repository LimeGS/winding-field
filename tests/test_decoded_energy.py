"""The stored update can differ from the floating-point minimizer of a crop."""

import json

import numpy as np
import pytest
from test_block_coarse import field, run

from constraint_templates import StencilConstraints
from field_store import BlockStore


def _energy(values):
    return float(sum(np.sum((np.diff(values, axis=axis) - slope) ** 2) for axis, slope in enumerate((0, 2**25, 1))))


@pytest.mark.parametrize(
    ("offset", "checkpoint", "coarse", "halo"),
    [(0.0, "block", False, 0), (0.25, "sweep", False, 1), (0.0, "sweep", True, 2)],
)
def test_guard_handles_a_codec_that_increases_energy_even_for_an_exact_solution(
    tmp_path, offset, checkpoint, coarse, halo
):
    shape = (2, 2, 3)
    _, y, x = np.indices(shape)
    optimum = np.asarray(x + 2**25 * y, dtype=np.float64)
    seed = optimum.copy()
    seed[0, 0, 1] += offset
    root = tmp_path / "guard"

    def observations(lo, hi):
        dims = tuple(hi - lo)
        target = np.zeros((*dims, 3), dtype=np.float32)
        target[..., :2] = 1, 2**25
        return target, np.ones(dims, np.float32), np.ones(dims, bool), {}

    case = dict(
        shape=shape,
        identity={"fixture": "codec-energy"},
        origin_xyz=[0] * 3,
        spacing_xyz=[1] * 3,
        load_observations=observations,
        halo=halo,
        checkpoint=checkpoint,
        coarse_factor=2 if coarse else None,
        local_step=True,
        dtype="float64",
        rtol=1e-15,
    )
    run(root, case, 3, stop=lambda: True)
    _, meta = field(root)
    with BlockStore(root, shape, 3, meta["identity"], resume=True) as store:
        # Commit the ordinary encoding separately through the real store and decode it.
        anchor = np.zeros(shape, bool)
        anchor.flat[0] = True
        store.commit([0] * 3, optimum, meta["progress"], exact_mask=anchor)
        ordinary = store.read([0] * 3, shape)
        np.testing.assert_array_equal(ordinary, store.preview_core(optimum, anchor))
        assert _energy(ordinary) > _energy(seed)
        store.commit([0] * 3, seed, meta["progress"], exact_mask=np.ones(shape, bool))
    run(root, case, 3, resume=True)
    saved, meta = field(root)
    guard = meta["progress"]["local_energy_guard"]
    assert guard["baseline"] == ("feasible_field_with_pending_coarse" if coarse else "feasible_field")
    assert guard["scope"] == "original_rows"
    assert guard["normal_change_upper"] > 0
    assert guard["decision"] == "lossless_proposal"
    assert _energy(saved) - _energy(seed) <= guard["change_upper"] <= 0
    if offset == 0:
        np.testing.assert_array_equal(saved, optimum)
    else:
        assert _energy(saved) < 1e-14


def test_indeterminate_equal_energy_proposal_retains_exact_baseline(tmp_path, monkeypatch):
    import block_solver

    shape = (2, 2, 3)
    x = np.indices(shape)[2].astype(float)

    def observations(lo, hi):
        target = np.zeros((*shape, 3), np.float32)
        target[..., 0] = 1
        return target, np.ones(shape, np.float32), np.ones(shape, bool), {}

    # On this problem x=0 and x=2*i have exactly equal positive energy.
    monkeypatch.setattr(block_solver, "solve_field", lambda *args, **kwargs: (2 * x, {"converged": True}))
    root = tmp_path / "tie"
    run(
        root,
        dict(
            shape=shape,
            identity={"case": "equal-energy"},
            load_observations=observations,
            origin_xyz=[0] * 3,
            spacing_xyz=[1] * 3,
        ),
        3,
        local_step=True,
        halo=2,
    )
    saved, meta = field(root)
    guard = meta["progress"]["local_energy_guard"]
    assert guard["normal_change_upper"] > 0 and guard["change_upper"] == 0
    assert guard["decision"] == "retained_feasible_core"
    assert not saved.any()


def test_folding_three_exterior_terms_must_not_hide_an_energy_increase(tmp_path):
    shape = (2, 2, 10)
    declared = np.zeros(shape, dtype=float)
    declared.flat[1] = np.nan
    declared.flat[7:10] = 1
    stencils = StencilConstraints([[1, 7, 8, 9]], [[1, 2**54, 1, -(2**54)]], shape, weights=100, targets=1)

    # In exact arithmetic the far terms already attain the target. Their binary64
    # subtotal rounds to zero, so the conditional crop proposes to move its free node.
    def observations(lo, hi):
        dims = tuple(hi - lo)
        return np.zeros((*dims, 3), np.float32), np.ones(dims, np.float32), np.ones(dims, bool), {}

    case = dict(
        shape=shape,
        identity={"case": "exterior-cancellation"},
        load_observations=observations,
        fixed=lambda lo, hi: declared[tuple(slice(a, b) for a, b in zip(lo, hi))],
        constraints=stencils,
        origin_xyz=[0] * 3,
        spacing_xyz=[1] * 3,
        halo=1,
        dtype="float64",
    )
    for policy, expected_positive in ((False, True), (True, False)):
        root = tmp_path / str(policy)

        def stopped():
            return json.loads((root / "CHECKPOINT.json").read_bytes())["progress"].get("next_block") == 1

        run(root, case, 2, local_step=policy, stop=stopped)
        saved, meta = field(root)
        assert bool(saved.flat[1] > 0.9) == expected_positive
        if policy:
            assert saved.flat[1] == 0
            guard = meta["progress"]["local_energy_guard"]
            assert guard["scope"] == "original_rows" and guard["decision"] == "retained_feasible_core"
