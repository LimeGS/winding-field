"""Two-level (coarse + block sweep) solves through ``solve_blocks`` and its checkpoint."""

import hashlib
import itertools
import json
import threading

import numpy as np
import pytest
import scipy.sparse as sp

from block_solver import solve_blocks
from constraint_templates import StencilConstraints
from field_amg import assemble_free_operator
from field_block_coarse import CoarseSpace
from field_schwarz import trilinear_prolongation
from field_sources import NpyObservations
from field_store import BlockStore


def problem(tmp_path, shape=(20, 16, 16), seed=0, pairs=True, reach=3):
    rng = np.random.default_rng(seed)
    z, y, x = np.indices(shape)
    r = np.hypot(y - shape[1] / 2 + 0.5, x - shape[2] / 2 + 0.5)
    sheets = (np.abs(r / 3 - np.round(r / 3)) < 0.3) & (rng.random(shape) > 0.2)
    arrays = dict(
        target=np.stack(
            [(x - shape[2] / 2) / np.maximum(r, 1e-6) / 3, (y - shape[1] / 2) / np.maximum(r, 1e-6) / 3, 0 * r], -1
        ).astype(np.float32)
        + 0.05 * rng.standard_normal((*shape, 3)).astype(np.float32),
        weights=np.where(sheets, 1.0, 1e-3).astype(np.float32),
        observed=sheets,
    )
    for key, value in arrays.items():
        np.save(tmp_path / f"{key}.npy", value)
    hashes = {k: hashlib.sha256((tmp_path / f"{k}.npy").read_bytes()).hexdigest() for k in arrays}
    origin, spacing = np.zeros(3), np.ones(3)
    constraints = None
    if pairs:
        start = rng.choice(np.flatnonzero(sheets), size=40, replace=False)
        a = np.stack(np.unravel_index(start, shape), 1)
        b = np.clip(a + rng.integers(-reach, reach + 1, size=a.shape), 0, np.array(shape) - 1)
        constraints = StencilConstraints.pairs(
            a[:, ::-1].astype(float), b[:, ::-1].astype(float), origin, spacing, shape, weight=5.0, cache_bytes=10**6
        )
    return dict(
        shape=shape,
        identity={"test_case": "coarse", "inputs": hashes},
        load_observations=NpyObservations(*(tmp_path / f"{k}.npy" for k in arrays), hashes),
        origin_xyz=origin,
        spacing_xyz=spacing,
        constraints=constraints,
        rtol=1e-9,
        maxiter=4000,
    )


def blocks(shape, chunk):
    grid = [-(-n // chunk) for n in shape]
    return [list(k) for k in itertools.product(*map(range, grid))]


def field(root):
    meta = json.loads((root / "CHECKPOINT.json").read_text())
    with BlockStore(root, meta["shape"], meta["chunk"], meta["identity"], resume=True) as store:
        return store.read([0] * 3, store.shape), meta


def run(root, base, chunk, **options):
    return solve_blocks(root, chunk=chunk, order=blocks(base["shape"], chunk), **base, **options)


@pytest.mark.parametrize("pairs", [False, True])
def test_galerkin_assembly_matches_the_global_product(pairs):
    rng = np.random.default_rng(1)
    shape, factor, chunk, halo = (9, 7, 10), 3, 4, 1
    weights = rng.uniform(0.1, 2.0, shape)
    mask = np.zeros(shape, bool)
    mask[0, 0, 0] = True
    rows = None
    if pairs:  # Long pairs: most of them leave the crop of the block that owns one endpoint.
        a = rng.uniform(0, 1, (30, 3)) * (np.array(shape[::-1]) - 1)
        b = rng.uniform(0, 1, (30, 3)) * (np.array(shape[::-1]) - 1)
        rows = StencilConstraints.pairs(a, b, np.zeros(3), np.ones(3), shape, weight=3.0, cache_bytes=10**6)
    space = CoarseSpace(shape, factor)
    for key in itertools.product(*(range(-(-n // chunk)) for n in shape)):
        low = np.array(key) * chunk
        high = np.minimum(low + chunk, shape)
        lo, hi = np.maximum(low - halo, 0), np.minimum(high + halo, shape)
        crop = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        local = exterior = None
        if rows is not None:
            local = rows.restrict(lo, hi, lambda flat: np.zeros(np.shape(flat)))
            template = rows.prepare(lo, hi)
            if template is not None:
                row, node, coeff = template.exterior()
                exterior = (row, node, node != 0, coeff)
        space.add_block(lo, low, high, weights[crop], ~mask[crop], local, slab=2, exterior=exterior)
    p = sp.diags((~mask.ravel()).astype(float)) @ trilinear_prolongation(shape, factor)
    full = None if rows is None else rows.restrict([0, 0, 0], shape, lambda flat: np.zeros(np.shape(flat)))
    expected = (p.T @ assemble_free_operator(weights, mask, constraints=full) @ p).toarray()
    np.testing.assert_allclose(space.matrix.toarray(), expected, atol=1e-9)


def test_coarse_sweeps_reach_the_single_block_solution_faster(tmp_path):
    base = problem(tmp_path)
    run(tmp_path / "exact", base, 32, halo=0, sweeps=1)
    exact, _ = field(tmp_path / "exact")
    errors = {}
    for name, options in (("one", {}), ("two", dict(coarse_factor=4))):
        result = run(tmp_path / name, base, 8, halo=2, sweeps=6, **options)
        assert result["status"] == "SWEEP_BUDGET_REACHED"
        errors[name] = float(np.abs(field(tmp_path / name)[0] - exact).max())
    assert errors["two"] < 0.01 * errors["one"], errors
    meta = field(tmp_path / "two")[1]
    assert meta["identity"]["coarse"] == dict(kind="trilinear", factor=4, revision=2, floor=1e-3, step="energy")
    assert "coarse" not in field(tmp_path / "one")[1]["identity"]
    sweeps = meta["progress"]["completed_sweeps"]
    residuals = [s["relative_residual"] for s in sweeps]
    assert residuals[0] == pytest.approx(1.0) and residuals[-1] < 1e-2 and all(s["coarse_s"] >= 0 for s in sweeps)
    status = json.loads((tmp_path / "two/STATUS.json").read_text())
    assert status["coarse"]["factor"] == 4 and status["coarse"]["stage"] == "done"
    assert status["coarse"]["method"] == "direct"


def test_iterative_coarse_solve_matches_the_direct_one_and_reports_its_iterations(tmp_path):
    base = problem(tmp_path)
    fields = {}
    for name, limit in (("direct", 10**6), ("amg", 0)):
        result = run(tmp_path / name, base, 8, halo=2, sweeps=4, coarse_factor=4, coarse_direct_limit=limit)
        assert result["status"] == "SWEEP_BUDGET_REACHED"
        fields[name], meta = field(tmp_path / name)
        coarse = meta["progress"]["coarse"]
        status = json.loads((tmp_path / name / "STATUS.json").read_text())["coarse"]
        if name == "amg":
            assert status["method"] == "amg-pcg" and coarse["converged"] and 0 < coarse["iterations"] < 100
        else:
            assert status["method"] == "direct" and "iterations" not in coarse
    np.testing.assert_allclose(fields["amg"], fields["direct"], atol=1e-6)


def test_stop_inside_the_coarse_phase_resumes_to_the_same_field(tmp_path):
    base = problem(tmp_path, pairs=False)
    straight = run(tmp_path / "straight", base, 8, halo=2, sweeps=3, coarse_factor=4)
    assert straight["status"] == "SWEEP_BUDGET_REACHED"
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] in (5, 40, 75)

    root = tmp_path / "stopped"
    stops = 0
    result = run(root, base, 8, halo=2, sweeps=3, coarse_factor=4, stop=stop)
    while result["status"] == "CHECKPOINTED_STOP":
        stops += 1
        result = run(root, base, 8, halo=2, sweeps=3, coarse_factor=4, stop=stop, resume=True)
    assert stops == 3 and result["status"] == "SWEEP_BUDGET_REACHED"
    np.testing.assert_allclose(field(root)[0], field(tmp_path / "straight")[0], atol=1e-6)
    with pytest.raises(ValueError):
        run(root, base, 8, halo=2, sweeps=4, coarse_factor=8, resume=True)


def test_tampered_coarse_correction_is_rejected_on_resume(tmp_path):
    base = problem(tmp_path, pairs=False)
    root = tmp_path / "run"
    calls = {"n": 0}

    def stop():  # Stop during the first apply pass, after the correction is saved.
        calls["n"] += 1
        return calls["n"] == 16

    assert run(root, base, 8, halo=2, sweeps=2, coarse_factor=4, stop=stop)["status"] == "CHECKPOINTED_STOP"
    assert field(root)[1]["progress"]["coarse"]["stage"] == "apply"
    np.save(root / field(root)[1]["progress"]["coarse"]["correction_file"], np.zeros(5))
    with pytest.raises(ValueError, match="coarse correction"):
        run(root, base, 8, halo=2, sweeps=2, coarse_factor=4, resume=True)


@pytest.mark.parametrize("factor", [1, 0, -2])
def test_invalid_coarse_factor_is_rejected(tmp_path, factor):
    with pytest.raises(ValueError):
        run(tmp_path / "bad", problem(tmp_path, pairs=False), 8, halo=2, coarse_factor=factor)


@pytest.mark.parametrize("box", [((0, 0, 0), (9, 7, 10)), ((2, 1, 3), (7, 6, 10)), ((4, 3, 9), (5, 4, 10))])
def test_box_transfers_match_the_prolongation_rows(box):
    rng = np.random.default_rng(2)
    space = CoarseSpace((9, 7, 10), 3)
    lo, hi = (np.array(v) for v in box)
    size = tuple(hi - lo)
    zyx = np.stack([g.ravel() for g in np.meshgrid(*map(np.arange, lo, hi), indexing="ij")], 1)
    values, free = rng.standard_normal(size), rng.random(size) > 0.3
    coarse = rng.standard_normal(space.size)
    out = coarse.copy()
    space.restrict_box(lo, hi, values, free, out)
    np.testing.assert_allclose(out, coarse + space.rows(zyx, free.ravel()).T @ values.ravel(), atol=1e-13)
    np.testing.assert_allclose(space.prolong_box(lo, hi, coarse).ravel(), space.rows(zyx) @ coarse, atol=1e-13)


@pytest.mark.parametrize("pairs", [False, True])
def test_threaded_residual_pass_gives_the_same_bytes(tmp_path, pairs):
    """Workers only compute; parts are added in block order, so nothing depends on threads."""
    base = problem(tmp_path, pairs=pairs)
    out = {}
    for workers in (1, 3, 8):
        root = tmp_path / f"w{workers}"
        result = run(root, base, 8, halo=2, sweeps=3, coarse_factor=4, coarse_workers=workers)
        assert result["status"] == "SWEEP_BUDGET_REACHED"
        values, meta = field(root)
        sweeps = [{k: v for k, v in s.items() if not k.endswith("_s")} for s in meta["progress"]["completed_sweeps"]]
        operator = hashlib.sha256((root / "COARSE_OPERATOR.npz").read_bytes()).hexdigest()
        correction = hashlib.sha256((root / meta["progress"]["coarse"]["correction_file"]).read_bytes()).hexdigest()
        out[workers] = (values.tobytes(), json.dumps(sweeps, sort_keys=True), operator, correction)
    assert out[1] == out[3] == out[8]


def test_stop_inside_a_threaded_residual_pass_resumes_to_the_same_field(tmp_path):
    base = problem(tmp_path, pairs=False)
    straight = run(tmp_path / "straight", base, 8, halo=2, sweeps=3, coarse_factor=4, coarse_workers=1)
    assert straight["status"] == "SWEEP_BUDGET_REACHED"
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] in (5, 40, 75)

    root = tmp_path / "stopped"
    result = run(root, base, 8, halo=2, sweeps=3, coarse_factor=4, coarse_workers=4, stop=stop)
    while result["status"] == "CHECKPOINTED_STOP":
        result = run(root, base, 8, halo=2, sweeps=3, coarse_factor=4, coarse_workers=4, stop=stop, resume=True)
    assert calls["n"] > 75 and result["status"] == "SWEEP_BUDGET_REACHED"
    assert field(root)[0].tobytes() == field(tmp_path / "straight")[0].tobytes()


@pytest.mark.parametrize("workers", [0, -1, 1.5, True])
def test_invalid_coarse_workers_are_rejected(tmp_path, workers):
    with pytest.raises(ValueError):
        run(tmp_path / "run", problem(tmp_path, pairs=False), 8, halo=2, coarse_factor=4, coarse_workers=workers)


def test_threaded_residual_pass_leaves_sparse_invariant_checks_off(tmp_path):
    """A process-wide torch flag toggled by concurrent operator builds once stayed on after the pass."""
    import torch

    assert not torch.sparse.check_sparse_tensor_invariants.is_enabled()
    for seed in range(3):
        (tmp_path / str(seed)).mkdir()
        base = problem(tmp_path / str(seed), seed=seed)
        run(tmp_path / f"run{seed}", base, 8, halo=2, sweeps=1, coarse_factor=4, coarse_workers=8)
        assert not torch.sparse.check_sparse_tensor_invariants.is_enabled()


COLOURED = dict(halo=2, coarse_factor=4, checkpoint="sweep", cache_bytes=10**8, colours=8)


def chunks(root):
    return {k: v["sha256"] for k, v in field(root)[1]["chunks"].items()}


def test_colour_batches_do_not_depend_on_the_worker_count(tmp_path):
    # Long pairs couple blocks of one colour: they must read the field as it was before the batch.
    base = problem(tmp_path, reach=12)
    for name, workers in (("one", 1), ("three", 3)):
        result = run(tmp_path / name, base, 8, sweeps=3, local_workers=workers, **COLOURED)
        assert result["status"] == "SWEEP_BUDGET_REACHED"
    assert chunks(tmp_path / "one") == chunks(tmp_path / "three")
    np.testing.assert_array_equal(field(tmp_path / "one")[0], field(tmp_path / "three")[0])
    meta = field(tmp_path / "one")[1]
    assert meta["identity"]["colours"] == 8
    run(tmp_path / "plain", base, 8, sweeps=1, halo=2, coarse_factor=4)
    plain = field(tmp_path / "plain")[1]["identity"]
    assert "colours" not in plain and plain["order_sha256"] == meta["identity"]["order_sha256"]


def test_colour_batches_reach_the_single_block_solution(tmp_path):
    base = problem(tmp_path, reach=12)
    run(tmp_path / "exact", base, 32, halo=0, sweeps=1)
    exact, _ = field(tmp_path / "exact")
    errors = {}
    for name, options in (("sequential", dict(halo=2, coarse_factor=4)), ("colours", dict(COLOURED, local_workers=2))):
        run(tmp_path / name, base, 8, sweeps=10, **options)
        errors[name] = float(np.abs(field(tmp_path / name)[0] - exact).max())
    # Same order of accuracy as the sequential sweep after the same number of sweeps.
    assert errors["sequential"] < 0.01 and errors["colours"] < 1.5 * errors["sequential"], errors


def test_stop_between_colour_batches_resumes_to_the_same_field(tmp_path):
    base = problem(tmp_path, reach=12)
    run(tmp_path / "straight", base, 8, sweeps=2, local_workers=2, **COLOURED)
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] in (3, 30, 41)

    root, stops = tmp_path / "stopped", 0
    result = run(root, base, 8, sweeps=2, local_workers=2, stop=stop, **COLOURED)
    while result["status"] == "CHECKPOINTED_STOP":
        stops += 1
        result = run(root, base, 8, sweeps=2, local_workers=2, stop=stop, resume=True, **COLOURED)
    assert stops == 3 and result["status"] == "SWEEP_BUDGET_REACHED"
    assert chunks(root) == chunks(tmp_path / "straight")


@pytest.mark.parametrize(
    "options, message",
    [
        (dict(COLOURED, checkpoint="block"), "checkpoint='sweep'"),
        (dict(COLOURED, halo=9), "halo <= chunk"),
        (dict(COLOURED, colours=4), "colours must be"),
        (dict(halo=2, local_workers=2), "colour batches"),
        (dict(halo=2, local_devices=["cpu"]), "colour batches"),
    ],
)
def test_invalid_colour_options_are_rejected(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        run(tmp_path / "bad", problem(tmp_path, pairs=False), 8, **options)


def test_exact_coarse_solve_takes_the_full_step(tmp_path):
    base = problem(tmp_path)
    run(tmp_path / "two", base, 8, halo=2, sweeps=3, coarse_factor=4)
    status = json.loads((tmp_path / "two/STATUS.json").read_text())
    assert status["coarse"]["step"] == pytest.approx(1.0, abs=1e-6)
    assert status["coarse"]["floor"] == 1e-3 and status["coarse"]["dropped"] >= 0


def sabotaged(monkeypatch, scale):
    """Make every coarse solve return ``scale`` times the exact correction."""
    original = CoarseSpace.solver

    def solver(self, *args):
        solve, info = original(self, *args)
        return (lambda rhs: scale * solve(rhs)), info

    monkeypatch.setattr(CoarseSpace, "solver", solver)


def test_energy_step_neutralises_a_harmful_coarse_correction(tmp_path, monkeypatch):
    base = problem(tmp_path)
    sabotaged(monkeypatch, -20.0)
    result = run(tmp_path / "two", base, 8, halo=2, sweeps=6, coarse_factor=4)
    assert result["status"] == "SWEEP_BUDGET_REACHED"
    meta = field(tmp_path / "two")[1]
    residuals = [s["relative_residual"] for s in meta["progress"]["completed_sweeps"]]
    assert all(b <= a * (1 + 1e-9) for a, b in zip(residuals, residuals[1:])), residuals
    assert json.loads((tmp_path / "two/STATUS.json").read_text())["coarse"]["step"] == 0.0


def test_divergence_guard_stops_a_rising_residual(tmp_path, monkeypatch):
    import block_solver

    base = problem(tmp_path)
    count = len(blocks(base["shape"], 8))
    calls = [0]
    original = block_solver._current_residual

    def rising(*args):  # residual norms that grow 1.5x per sweep from the third sweep on
        r = original(*args)
        sweep = calls[0] // count
        calls[0] += 1
        return r * (1.5 ** max(sweep - 1, 0) * 1e3 if sweep >= 2 else 1.0)

    monkeypatch.setattr(block_solver, "_current_residual", rising)
    with pytest.raises(RuntimeError, match="coarse Schwarz diverging: relative residual rose 2 sweeps"):
        run(tmp_path / "two", base, 8, halo=2, sweeps=8, coarse_factor=4, coarse_workers=1, local_step=False)
    meta = field(tmp_path / "two")[1]
    assert len(meta["progress"]["completed_sweeps"]) == 3  # sweeps 3 and 4 rose above sweep 2; sweep 4 stops


def test_divergence_guard_ignores_the_roundoff_floor_near_rtol(tmp_path):
    # Local solves stop at rtol, so the relative residual levels off a few times above it and
    # wobbles there; before the fix, three such wobbles in a row stopped the run as diverging.
    base = dict(problem(tmp_path), rtol=1e-10)
    result = run(tmp_path / "two", base, 8, halo=2, sweeps=36, coarse_factor=4, coarse_workers=1)
    assert result["status"] == "SWEEP_BUDGET_REACHED"
    residuals = [s["relative_residual"] for s in field(tmp_path / "two")[1]["progress"]["completed_sweeps"]]
    floor = residuals[-8:]
    assert any(b > a for a, b in zip(floor, floor[1:])), residuals  # the floor did rise
    assert max(floor) < 100 * base["rtol"], residuals


def test_divergence_guard_can_be_disabled(tmp_path, monkeypatch):
    import block_solver

    base = problem(tmp_path)
    count = len(blocks(base["shape"], 8))
    calls = [0]
    original = block_solver._current_residual

    def rising(*args):
        r = original(*args)
        sweep = calls[0] // count
        calls[0] += 1
        return r * (1e3 * 1.5**sweep)

    monkeypatch.setattr(block_solver, "_current_residual", rising)
    result = run(
        tmp_path / "two", base, 8, halo=2, sweeps=4, coarse_factor=4, coarse_workers=1, coarse_divergence_sweeps=0
    )
    assert result["status"] == "SWEEP_BUDGET_REACHED"


def test_fixed_exterior_nodes_keep_the_coarse_operator_symmetric(tmp_path):
    base = problem(tmp_path, pairs=False)
    shape = base["shape"]
    rng = np.random.default_rng(3)
    # Pairs from free nodes at x >= 9 to the fixed face x <= 1: every one leaves its block's crop.
    a = np.stack([rng.integers(0, shape[0], 60), rng.integers(0, shape[1], 60), rng.integers(9, shape[2], 60)], 1)
    b = np.stack([a[:, 0], a[:, 1], rng.integers(0, 2, 60)], 1)
    base["constraints"] = StencilConstraints.pairs(
        a[:, ::-1].astype(float),
        b[:, ::-1].astype(float),
        np.zeros(3),
        np.ones(3),
        shape,
        weight=5.0,
        cache_bytes=10**6,
    )

    def fixed(lo, hi):
        values = np.full(tuple(int(q - p) for p, q in zip(lo, hi)), np.nan)
        values[:, :, : max(0, 2 - int(lo[2]))] = 0.0  # the x <= 1 slab is fixed
        return values

    run(tmp_path / "two", base, 8, halo=1, sweeps=1, coarse_factor=4, fixed=fixed, coarse_floor=0.0)
    m = sp.load_npz(tmp_path / "two/COARSE_OPERATOR.npz").tocsr()
    asym = abs(m - m.T)
    assert asym.max() <= 1e-9 * abs(m).max(), float(asym.max() / abs(m).max())


def test_floor_leaves_unsupported_coarse_nodes_out():
    space = CoarseSpace((9, 9, 9), 4)
    n = space.size
    diagonal = np.ones(n)
    diagonal[:3] = 1e-9  # three nearly unsupported coarse nodes
    space.matrix = sp.diags(diagonal).tocsr()
    solve, info = space.solver(10**6, 1e-3)
    out = solve(np.ones(n))
    assert info["dropped"] == 3 and np.all(out[:3] == 0) and np.allclose(out[3:], 1.0)
    solve, info = space.solver(10**6, 0.0)
    assert info["dropped"] == 0 and solve(np.ones(n))[0] == pytest.approx(1e9)


@pytest.mark.parametrize("options", [dict(coarse_floor=1.0), dict(coarse_floor=-0.1), dict(coarse_step=1)])
def test_invalid_coarse_safeguards_are_rejected(tmp_path, options):
    with pytest.raises(ValueError, match="coarse_"):
        run(tmp_path / "x", problem(tmp_path), 8, halo=2, sweeps=1, coarse_factor=4, **options)


def test_auto_local_step_turns_on_after_the_coarse_residual_rises(tmp_path, monkeypatch):
    import inspect

    import block_solver

    base = problem(tmp_path)
    count = len(blocks(base["shape"], 8))
    calls = [0]
    original = block_solver._current_residual

    def rising(*args):  # coarse residual norms that grow from the third sweep on
        r = original(*args)
        if any(frame.function == "energy_step" for frame in inspect.stack()[1:4]):
            return r
        sweep = calls[0] // count
        calls[0] += 1
        return r * (1e3 * 1.5**sweep if sweep >= 2 else 1.0)

    falling = run(tmp_path / "falling", base, 8, halo=2, sweeps=3, coarse_factor=4, coarse_workers=1)
    plain = run(tmp_path / "plain", base, 8, halo=2, sweeps=3, coarse_factor=4, coarse_workers=1, local_step=False)
    assert falling["status"] == plain["status"] == "SWEEP_BUDGET_REACHED"
    np.testing.assert_array_equal(field(tmp_path / "falling")[0], field(tmp_path / "plain")[0])
    done = field(tmp_path / "falling")[1]["progress"]["completed_sweeps"]
    assert [s["local_step_active"] for s in done] == [False, False, False]
    monkeypatch.setattr(block_solver, "_current_residual", rising)
    run(tmp_path / "rising", base, 8, halo=2, sweeps=4, coarse_factor=4, coarse_workers=1, coarse_divergence_sweeps=0)
    done = field(tmp_path / "rising")[1]["progress"]["completed_sweeps"]
    assert [s["local_step_active"] for s in done] == [False, False, True, True]


def test_legacy_correction_checkpoint_resumes_and_migrates(tmp_path):
    base = problem(tmp_path, pairs=False)
    root = tmp_path / "legacy"

    def stop():
        progress = json.loads((root / "CHECKPOINT.json").read_text())["progress"]
        return progress.get("next_block") == 1

    assert run(root, base, 8, sweeps=2, coarse_factor=4, stop=stop)["status"] == "CHECKPOINTED_STOP"
    manifest = json.loads((root / "CHECKPOINT.json").read_text())
    state = manifest["progress"]["coarse"]
    (root / state.pop("correction_file")).rename(root / "COARSE_CORRECTION.npy")
    (root / "CHECKPOINT.json").write_text(json.dumps(manifest))
    assert run(root, base, 8, sweeps=2, coarse_factor=4, resume=True)["status"] == "SWEEP_BUDGET_REACHED"
    run(tmp_path / "straight", base, 8, sweeps=2, coarse_factor=4)
    np.testing.assert_array_equal(field(root)[0], field(tmp_path / "straight")[0])
    assert not (root / "COARSE_CORRECTION.npy").exists()
    assert len(list(root.glob("COARSE_CORRECTION.*.npy"))) == 1


@pytest.mark.parametrize(("provider", "reach"), [("callable", 1), ("callable", 12), ("stencil", 12)])
def test_guarded_coupled_colours_do_not_depend_on_the_worker_count(tmp_path, monkeypatch, provider, reach):
    # Short pairs never leave the neighbouring cores, so a whole colour is solved at once.
    # Long pairs read cores of the same colour: those blocks wait for the commits before them.
    import block_solver

    base = problem(tmp_path, shape=(24, 32, 32), reach=reach)
    compiled = base["constraints"]
    if provider == "callable":
        base["constraints"] = lambda lo, hi, read_nodes: compiled.restrict(lo, hi, read_nodes)
        base["identity"]["constraint_provider"] = {"geometry": compiled.digest}
    threads, guards = set(), {}
    bound, commit = block_solver.decoded_energy_change_upper, BlockStore.commit

    def upper(*args, **kwargs):
        threads.add(threading.current_thread().name.split("_")[0])
        return bound(*args, **kwargs)

    def record(store, key, core, progress, *args, **kwargs):
        guards[name].append((tuple(key), progress["local_energy_guard"], progress["core_max_update"]))
        return commit(store, key, core, progress, *args, **kwargs)

    monkeypatch.setattr(block_solver, "decoded_energy_change_upper", upper)
    monkeypatch.setattr(BlockStore, "commit", record)
    for name, workers in (("one", 1), ("four", 4)):
        guards[name] = []
        threads.clear()
        result = run(tmp_path / name, base, 8, sweeps=2, local_workers=workers, local_step=True, **COLOURED)
        assert result["status"] == "SWEEP_BUDGET_REACHED"
        assert ("block-solve" in threads) == (workers > 1)
    assert guards["one"] == guards["four"] and len(guards["one"]) == 2 * 48
    assert chunks(tmp_path / "one") == chunks(tmp_path / "four")
    np.testing.assert_array_equal(field(tmp_path / "one")[0], field(tmp_path / "four")[0])
    assert "coupled_colour_guard_revision" in field(tmp_path / "one")[1]["identity"]


@pytest.mark.parametrize("halo", [1, 2])
def test_guard_serializes_only_colour_with_shared_energy_row(tmp_path, monkeypatch, halo):
    # At frozen zero, each of three separated free nodes almost entirely fits
    # the same target on its own. Adding all three would nearly quadruple its energy.
    shape = (2, 2, 10)
    free = np.zeros(shape, bool)
    free[0, 0, [1, 5, 9]] = True
    declared = np.where(free, np.nan, 0.0)
    row = StencilConstraints([[1, 5, 9]], [[1, 1, 1]], shape, weights=1e6, targets=1)

    def observations(lo, hi):
        size = tuple(hi - lo)
        return np.zeros((*size, 3), np.float32), np.ones(size, np.float32), np.ones(size, bool), {}

    def energy(x):
        return sum(np.sum(np.diff(x, axis=i) ** 2) for i in range(3)) + 1e6 * (x[free].sum() - 1) ** 2

    values = np.zeros(shape)
    history, guards = [], []
    original = BlockStore.commit

    def instrument(store, key, core, *args, **kwargs):
        result = original(store, key, core, *args, **kwargs)
        start = 2 * int(key[2])
        values[:, :, start : start + 2] = store.read((0, 0, start), (2, 2, start + 2))
        history.append(energy(values))
        guards.append(args[0].get("local_energy_guard"))
        return result

    monkeypatch.setattr(BlockStore, "commit", instrument)
    base = dict(
        shape=shape,
        identity={"case": "coupled-colour"},
        load_observations=observations,
        origin_xyz=[0] * 3,
        spacing_xyz=[1] * 3,
        fixed=lambda lo, hi: declared[tuple(slice(a, b) for a, b in zip(lo, hi))],
        constraints=row,
        checkpoint="sweep",
        halo=halo,
        colours=8,
        local_workers=2,
    )
    grid = np.array([[[0, 1, 0, 1, 0]]])
    assert row._coupled_batches(grid, 2) == {0}
    disjoint = StencilConstraints([[1, 5], [7, 9]], [[1, -1], [1, -1]], shape, weights=[0, 1])
    assert not disjoint._coupled_batches(grid, 2)
    grouped = StencilConstraints([[1], [9]], [[1], [1]], shape, groups=[2, 2])
    assert grouped._coupled_batches(grid, 2) == {0}
    run(tmp_path / "frozen", base, 2, local_step=False)
    assert history[2] > 3e6
    values.fill(0)
    history.clear()
    guards.clear()
    run(tmp_path / "guarded", base, 2, local_step=True)
    assert np.max(np.diff([1e6, *history])) < 1e-7
    assert history[-1] < 10
    assert len(guards) == 5 and all(g["scope"] == "original_rows" and g["change_upper"] <= 0 for g in guards)
