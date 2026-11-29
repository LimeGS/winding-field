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


def test_final_verification_reads_decoded_field_on_both_ends_of_cut_pair(tmp_path):
    base, initial = _anchored_case(coarse_factor=None)
    root = tmp_path / "residual"
    # Old checkpoints can have a stored anchor different from its declaration.
    # Use such an actual saved field and verify at an already exhausted budget.
    run(root, base, CHUNK)
    meta = json.loads((root / "CHECKPOINT.json").read_text())
    values = np.zeros(SHAPE)
    values[RIGHT] = 4.5
    with BlockStore(root, SHAPE, CHUNK, meta["identity"], resume=True) as store:
        for i in range(2):
            core = values[:, :, CHUNK * i : CHUNK * (i + 1)]
            store.commit((0, 0, i), core, meta["progress"], np.ones(core.shape, bool))
        decoded = store.read((0, 0, 0), SHAPE)

    def dense_norm(x):
        residual = np.zeros(SHAPE)
        for axis in range(3):
            lo, hi = [slice(None)] * 3, [slice(None)] * 3
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            d = x[tuple(hi)] - x[tuple(lo)]
            residual[tuple(lo)] += d
            residual[tuple(hi)] -= d
        force = PAIR_WEIGHT * (x[RIGHT] - x[LEFT])
        residual[LEFT] += force
        residual[RIGHT] -= force
        residual[RIGHT] = 0
        return np.linalg.norm(residual.ravel())

    receipt = run(root, base, CHUNK, resume=True, verify_final_residual=True)
    final = receipt["final_residual"]
    assert receipt["status"] == "SWEEP_BUDGET_REACHED"
    assert final["status"] == "measured" and final["checked_blocks"] == 2
    assert final["residual_norm"] == pytest.approx(dense_norm(decoded), rel=1e-14)
    assert final["reference_norm"] == pytest.approx(dense_norm(initial), rel=1e-14)
    assert final["relative_residual"] == pytest.approx(dense_norm(decoded) / dense_norm(initial))
    assert final["max_anchor_error"] == abs(decoded[RIGHT] - 3)
    assert not receipt["global_converged"] and not receipt["physical_acceptance"]


@pytest.mark.parametrize("checkpoint", ["block", "sweep"])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_two_distinct_anchors_and_payload_bytes_survive_readback(tmp_path, checkpoint, dtype):
    base = _case()
    anchors = np.full(SHAPE, np.nan)
    anchors[0, 0, 0], anchors[0, 0, 1] = 0.01, 1e9 + 0.125
    base.update(fixed=lambda lo, hi: anchors[_box(lo, hi)], coarse_factor=None, rtol=1e-5)
    root = tmp_path / "actual"
    receipt = run(root, base, CHUNK, checkpoint=checkpoint, dtype=dtype)
    values, meta = field(root)
    np.testing.assert_array_equal(values[np.isfinite(anchors)], anchors[np.isfinite(anchors)])
    with np.load(root / meta["chunks"]["0-0-0"]["path"]) as packed:
        assert packed["delta"].dtype == np.float64 and packed["offset"] == 0
    assert meta["progress"]["decoded_fixed_value_error_max"] == receipt["decoded_fixed_value_error_max"] == 0
    assert receipt["stored_bytes"] == sum(rec["bytes"] for rec in meta["chunks"].values()) > 0
    assert not receipt["global_converged"] and receipt["final_residual"]["status"] == "not_requested"


def test_stop_during_last_solve_prevents_publication(tmp_path, monkeypatch):
    import block_solver

    root = tmp_path / "stopped"
    real = block_solver.solve_field

    def request_stop(*args, **kwargs):
        field, receipt = real(*args, **kwargs)
        (root / "STOP").touch()
        return field, receipt

    monkeypatch.setattr(block_solver, "solve_field", request_stop)
    base = _case()
    base.update(coarse_factor=None)
    report = run(root, base, max(SHAPE))
    assert report["status"] == "CHECKPOINTED_STOP" and report["next_block"] == 0
    assert field(root)[1]["chunks"] == {}


def test_final_verification_zero_rhs_and_unsupported_domains(tmp_path):
    base = _case()
    base.update(coarse_factor=None)
    zero = run(tmp_path / "zero", base, CHUNK, verify_final_residual=True)
    assert zero["global_converged"] and not zero["physical_acceptance"]
    assert zero["final_residual"]["zero_reference"] and zero["final_residual"]["residual_norm"] == 0
    assert zero["final_residual"]["relative_residual"] is None
    base["constraints"] = lambda lo, hi, reader: None
    custom = run(tmp_path / "custom", base, CHUNK, verify_final_residual=True)
    assert not custom["global_converged"]
    assert custom["final_residual"] == dict(requested=True, available=False, status="custom_constraint_provider")
    base["fixed"] = lambda lo, hi: np.zeros(tuple(hi - lo))
    from block_solver import solve_blocks

    partial = solve_blocks(
        tmp_path / "partial", **base, chunk=CHUNK, order=[(0, 0, 0)], partial_order=True, verify_final_residual=True
    )
    assert not partial["global_converged"]
    assert partial["final_residual"] == dict(requested=True, available=False, status="partial_domain")


@pytest.mark.parametrize("arithmetic", ["exact", "outward"])
def test_free_residual_does_not_disappear_when_gradient_and_fixed_field_cancel(tmp_path, monkeypatch, arithmetic):
    import block_solver

    if arithmetic == "outward":
        monkeypatch.setattr(block_solver, "_EXACT_VERIFY_NODES", 0)
    b = 2.0**54
    shape = (2, 2, 4)
    gradient = np.zeros((*shape, 3), np.float32)
    gradient[..., 0] = [0, 2, 2 * b, -2 * b]
    anchors = np.full(shape, np.nan)
    anchors[:, :, :2] = -b

    def load(lo, hi):
        size = tuple(hi - lo)
        return gradient[_box(lo, hi)], np.ones(size, np.float32), np.ones(size, bool), {}

    receipt = block_solver.solve_blocks(
        tmp_path / "field",
        shape,
        2,
        {"case": "cancel"},
        load,
        origin_xyz=(0, 0, 0),
        spacing_xyz=(1, 1, 1),
        order=[[0, 0, 0], [0, 0, 1]],
        fixed=lambda lo, hi: anchors[_box(lo, hi)],
        rtol=1e-12,
        verify_final_residual=True,
    )
    check = receipt["final_residual"]
    assert not receipt["global_converged"]
    if arithmetic == "exact":
        assert check["residual_norm"] == check["reference_norm"] == 2
        assert check["relative_residual"] == 1
    else:
        assert check["status"] == "precision_limited" and check["residual_norm_upper"] >= 2
        assert check["reference_norm_lower"] <= 2


def test_outward_check_encloses_original_distant_consensus_rows(tmp_path, monkeypatch):
    import block_solver

    base = _case(gradient_x=0.25)
    # Binary coefficients include repeated nodes in a row and a group spanning the cut.
    terms = [[1, 1, 6], [2, 7, 7], [1, 2, 7]]
    base["constraints"] = StencilConstraints(
        terms,
        [[1.25, -0.25, -1], [1, -0.25, -0.75], [0.75, 0.25, -1]],
        SHAPE,
        weights=[1.5, 2, 3],
        targets=[0, 1, 0.75],
        groups=[8, 8, -1],
    )
    base.update(coarse_factor=None, sweeps=1)
    exact = run(tmp_path / "field", base, CHUNK, verify_final_residual=True)["final_residual"]
    monkeypatch.setattr(block_solver, "_EXACT_VERIFY_NODES", 0)
    interval = run(tmp_path / "field", base, CHUNK, verify_final_residual=True, resume=True)["final_residual"]
    assert interval["arithmetic"] == "outward_enclosure"
    assert interval["residual_norm_upper"] >= exact["residual_norm"]
    assert interval["reference_norm_lower"] <= exact["reference_norm"]
    assert interval["residual_norm_upper"] == pytest.approx(exact["residual_norm"], abs=1e-12)
    assert interval["reference_norm_lower"] == pytest.approx(exact["reference_norm"], abs=1e-12)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("fixed_mode", ["none", "empty", "prescribed"])
def test_two_node_absolute_offset_matches_global_objective(tmp_path, grouped, fixed_mode):
    from block_solver import solve_blocks
    from field_solver import solve_field

    shape = (1, 1, 2)
    if grouped:
        # Eliminating the shared center from y-c and 2y-2-c leaves a positive
        # multiple of (y-2)^2. A global constant therefore has a measured offset.
        stencil = StencilConstraints([[1], [1]], [[1], [2]], shape, targets=[0, 2], groups=[7, 7])
    else:
        stencil = StencilConstraints([[1]], [[1]], shape, targets=[2])
    weight = np.ones(shape, np.float32)
    target = np.zeros((*shape, 3), np.float32)
    fixed = np.full(shape, np.nan)
    if fixed_mode == "prescribed":
        fixed.flat[0] = 2

    def load(lo, hi):
        box = _box(lo, hi)
        return target[box], weight[box], np.ones(tuple(hi - lo), bool), {}

    rows = stencil.restrict((0, 0, 0), shape, lambda i: np.zeros(np.shape(i)))
    mono, _ = solve_field(
        target, weight, constraints=rows, fixed=fixed if fixed_mode != "none" else None, dtype="float64"
    )
    root = tmp_path / "tiny"
    data = solve_blocks(
        root,
        shape,
        2,
        {"two.nodes": True},
        load,
        origin_xyz=(0, 0, 0),
        spacing_xyz=(1, 1, 1),
        order=[(0, 0, 0)],
        constraints=stencil,
        fixed=(lambda lo, hi: fixed[_box(lo, hi)]) if fixed_mode != "none" else None,
        rtol=1e-12,
        verify_final_residual=True,
    )
    W, manifest = field(root)
    np.testing.assert_array_equal(W, mono)
    np.testing.assert_allclose(W, 2, rtol=0, atol=2e-15)
    assert data["global_converged"] and data["final_residual"]["anchors"] == int(fixed_mode == "prescribed")
    assert manifest["identity"]["boundary"] == ("natural-constraint-offset" if fixed_mode == "none" else "caller-fixed")


def test_all_nan_dirichlet_provider_uses_same_gauge_as_monolithic_difference_problem(tmp_path):
    base = _case(gradient_x=1)
    base["fixed"] = lambda lo, hi: np.full(tuple(hi - lo), np.nan)
    root = tmp_path / "no_pins"
    r = run(root, base, CHUNK, sweeps=2, verify_final_residual=True)
    W, meta = field(root)
    assert meta["identity"]["boundary"] == "caller-fixed-auto-zero-gauge"
    assert W.flat[0] == 0 and r["final_residual"]["anchors"] == 1


def test_nonrepresentable_declared_int64_anchor_refuses_before_checkpoint(tmp_path):
    from block_solver import solve_blocks

    def load(lo, hi):
        dims = tuple(hi - lo)
        return np.zeros((*dims, 3), np.float32), np.ones(dims, np.float32), np.ones(dims, bool), {}

    root = tmp_path / "exact_anchor"
    with pytest.raises(ValueError, match="represent"):
        solve_blocks(
            root,
            (1, 1, 1),
            1,
            dict(case="exact-pin"),
            load,
            origin_xyz=(0, 0, 0),
            spacing_xyz=(1, 1, 1),
            order=[(0, 0, 0)],
            fixed=lambda lo, hi: np.array([[[2**53 + 1]]], np.int64),
            verify_final_residual=True,
        )
    assert not root.exists()


@pytest.mark.parametrize("grouped", [True, False])
def test_offset_from_distant_observations_survives_coarse_and_chunk_boundaries(tmp_path, grouped):
    from block_solver import solve_blocks

    shape = (1, 1, 8)
    nodes = [[0, 7], [7, 0], [7, 0]] if grouped else [[0, 7], [7, 0]]
    coeff = [[1, -1], [1, 0], [2, 0]] if grouped else [[1, -1], [1, 0]]
    targets = [0, 0, 3] if grouped else [0, 3]
    groups = [-1, 17, 17] if grouped else None
    rows = StencilConstraints(nodes, coeff, shape, targets=targets, groups=groups)

    def load(lo, hi):
        dims = tuple(hi - lo)
        return np.zeros((*dims, 3), np.float32), np.ones(dims, np.float32), np.ones(dims, bool), {}

    root = tmp_path / "remote"
    seen = solve_blocks(
        root,
        shape,
        3,
        dict(k="remote"),
        load,
        origin_xyz=(0, 0, 0),
        spacing_xyz=(1, 1, 1),
        order=[(0, 0, 0), (0, 0, 1), (0, 0, 2)],
        constraints=rows,
        coarse_factor=2,
        coarse_workers=1,
        rtol=1e-11,
        verify_final_residual=True,
    )
    W, meta = field(root)
    assert meta["identity"]["boundary"] == "natural-constraint-offset"
    assert seen["global_converged"] and seen["final_residual"]["anchors"] == 0
    np.testing.assert_allclose(W, 3, rtol=0, atol=2e-12)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("dtype,epsilon", [("float32", 2**-25), ("float64", 2**-52)])
def test_global_offset_must_be_resolvable_before_a_block_checkpoint(tmp_path, dtype, epsilon, grouped):
    from block_solver import solve_blocks

    shape = (1, 1, 6)
    nodes = [[0, 5], [5, 0]] if grouped else [[0, 5]]
    coeff = [[1, 0], [1, epsilon]] if grouped else [[1, -1 + epsilon]]
    rows = StencilConstraints(nodes, coeff, shape, groups=[3, 3] if grouped else None, targets=1)
    root = tmp_path / "unresolved"
    with pytest.raises(ValueError, match="absolute constraint gauge"):
        solve_blocks(
            root,
            shape,
            3,
            {"case": "unresolved global gauge"},
            lambda lo, hi: pytest.fail("gauge must be decided before reading observations"),
            origin_xyz=(0, 0, 0),
            spacing_xyz=(1, 1, 1),
            order=[(0, 0, 0), (0, 0, 1)],
            dtype=dtype,
            constraints=rows,
            verify_final_residual=True,
        )
    assert not (root / "CHECKPOINT.json").exists()


def test_callback_positive_declaration_must_survive_narrowing_before_any_block(tmp_path):
    from block_solver import solve_blocks

    shape = (1, 1, 6)
    stencil = StencilConstraints([[0, 5]], [[1, -1 + 2**-25]], shape, targets=1)

    def provider(lo, hi, read):
        return stencil.restrict(lo, hi, read)

    provider.anchors_constant = stencil.anchors_constant
    assert provider.anchors_constant
    root = tmp_path / "lost-provider-gauge"
    with pytest.raises(ValueError, match="absolute constraint gauge"):
        solve_blocks(
            root,
            shape,
            3,
            {"case": "narrowed callback"},
            lambda *_: pytest.fail("no observations needed"),
            origin_xyz=(0, 0, 0),
            spacing_xyz=(1, 1, 1),
            order=[(0, 0, 0), (0, 0, 1)],
            constraints=provider,
            dtype="float32",
        )
    assert not root.exists()
