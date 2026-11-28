"""Compare the production line searches to Lean using the direction actually written."""

import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import block_solver
from constraint_templates import StencilConstraints
from field_block_coarse import CoarseSpace
from field_store import BlockStore

BRIDGE = Path(__file__).resolve().parents[1] / ".lake" / "build" / "bin" / "galerkin_bridge"
SHAPE = (2, 2, 7)
CHUNK = HALO = 2
LEFT, HALO_NODE, ANCHOR = (0, 0, 1), (0, 0, 2), (0, 0, 6)
ANCHOR_VALUE = 3
PAIR_WEIGHT = 4


def _fixture():
    """Build the global graph independently of production restriction and interpolation."""
    nodes = list(np.ndindex(SHAPE))
    ids = {node: i for i, node in enumerate(nodes)}
    rows = []
    for node in nodes:
        for axis in range(3):
            neighbour = list(node)
            neighbour[axis] += 1
            if tuple(neighbour) in ids:
                row = [0] * len(nodes)
                row[ids[node]], row[ids[tuple(neighbour)]] = -1, 1
                rows.append(row)
    pair = [0] * len(nodes)
    pair[ids[LEFT]], pair[ids[ANCHOR]] = 1, -1
    rows.append(pair)
    # Twice P: y and z are endpoint nodes, x uses linear hats with stride two.
    prolongation = [
        [max(2 - abs(x - 2 * k), 0) if (z, y) == (cz, cy) else 0 for cz, cy, k in np.ndindex((2, 2, 4))]
        for z, y, x in nodes
    ]
    starts = range(0, SHAPE[-1], CHUNK)
    return {
        "rows": rows,
        "weights": [1] * (len(rows) - 1) + [PAIR_WEIGHT],
        "targets": [0] * len(rows),
        "blocks": [[i for i, (_, _, x) in enumerate(nodes) if low <= x < low + CHUNK] for low in starts],
        "crops": [[i for i, (_, _, x) in enumerate(nodes) if low - HALO <= x < low + CHUNK + HALO] for low in starts],
        "prolongation": prolongation,
        "free": [n != ANCHOR for n in nodes],
        "prescribed": [ANCHOR_VALUE if n == ANCHOR else 0 for n in nodes],
        "stored": [0] * len(nodes),
        "pending": [False] * len(nodes),
        "correction": [0] * len(nodes),
    }


def _lean(case, **contract):
    reply = subprocess.run(
        [BRIDGE], input=json.dumps({**case, **contract}) + "\n", capture_output=True, text=True, check=True, timeout=90
    )
    return json.loads(reply.stdout)


def _solve(root, **kwargs):
    anchors = np.full(SHAPE, np.nan)
    anchors[ANCHOR] = ANCHOR_VALUE
    pair = StencilConstraints.pairs([LEFT[::-1]], [ANCHOR[::-1]], (0, 0, 0), (1, 1, 1), SHAPE, weight=PAIR_WEIGHT)

    def observations(lo, hi):
        shape = tuple(hi - lo)
        return np.zeros((*shape, 3), np.float32), np.ones(shape, np.float32), np.ones(shape, bool), {}

    return block_solver.solve_blocks(
        root,
        SHAPE,
        CHUNK,
        {"case": "committed-energy"},
        observations,
        fixed=lambda lo, hi: anchors[tuple(slice(a, b) for a, b in zip(lo, hi))],
        spacing_xyz=(1, 1, 1),
        origin_xyz=(0, 0, 0),
        constraints=pair,
        halo=HALO,
        dtype="float64",
        order=[(0, 0, k) for k in range((SHAPE[2] + CHUNK - 1) // CHUNK)],
        device="cpu",
        **kwargs,
    )


def _assert_energy(case, result, field):
    row_errors = np.asarray(case["targets"]) - np.asarray(case["rows"]) @ field.ravel()
    observed = np.dot(case["weights"], row_errors**2)
    expected = Fraction(result["afterNumerator"], result["step"][1] ** 2)
    assert observed == pytest.approx(float(expected), abs=1e-12)
    assert expected <= result["before"]


@pytest.mark.parametrize("magnitude,expected_step", [(4, Fraction(3, 8)), (2, Fraction(1)), (-1, Fraction(0))])
def test_local_step_measures_only_the_committed_free_core(tmp_path, monkeypatch, magnitude, expected_step):
    case = _fixture()
    proposal = np.zeros(SHAPE, dtype=int)
    proposal[LEFT], proposal[HALO_NODE] = magnitude, 9
    result = _lean(case, contract="energy-local", activeBlock=0, direction=proposal.ravel().tolist())
    step = Fraction(*result["step"])
    assert step == expected_step

    original_residual = block_solver._current_residual
    original_commit = BlockStore.commit
    calls, commits = [], []

    def propose(target, weights, spacing, **kwargs):
        current = kwargs["initial"]
        # This is a valid crop proposal: x=2 is free halo and the boundary x=3 stays fixed.
        assert current.shape == (2, 2, 4)
        return current + proposal[:, :, :4], {"converged": True}

    def residual(target, weights, spacing, rows, field, mask, device):
        value = original_residual(target, weights, spacing, rows, field, mask, device)
        calls.append((field.copy(), value.copy()))
        return value

    def commit(store, key, core, *args, **kwargs):
        commits.append(core.copy())  # Capture before float32 delta encoding.
        return original_commit(store, key, core, *args, **kwargs)

    monkeypatch.setattr(block_solver, "solve_field", propose)
    monkeypatch.setattr(block_solver, "_current_residual", residual)
    monkeypatch.setattr(BlockStore, "commit", commit)
    status = _solve(tmp_path / "local", local_step=True, stop=lambda: bool(commits))
    assert status["status"] == "CHECKPOINTED_STOP"
    assert len(commits) == 1
    (start, r), (moved, moved_r) = calls
    direction = np.asarray(result["direction"]).reshape(SHAPE)
    np.testing.assert_array_equal(moved - start, direction[:, :, :4])
    assert direction[HALO_NODE] == 0
    assert np.sum(r * (moved - start)) == result["gain"]
    assert np.sum((r - moved_r) * (moved - start)) == result["curvature"]

    field = np.reshape(case["prescribed"], SHAPE).astype(float)
    np.testing.assert_allclose(commits[0], field[:, :, :CHUNK] + float(step) * direction[:, :, :CHUNK], rtol=0, atol=0)
    field[:, :, :CHUNK] = commits[0]
    _assert_energy(case, result, field)


@pytest.mark.parametrize("scale,expected_step", [(2, Fraction(1, 2)), (-2, Fraction(0))])
def test_coarse_step_matches_saved_global_correction(tmp_path, monkeypatch, scale, expected_step):
    case = _fixture()
    # The exact solver's free-node update is the constant 3. Double or reverse it to
    # exercise clipping through the normal coarse path. The JSON encodes 2P, hence e/2.
    nc = len(case["prolongation"][0])
    result = _lean(case, contract="energy-coarse", coarseCorrection=[scale * ANCHOR_VALUE // 2] * nc)
    step = Fraction(*result["step"])
    assert step == expected_step

    original = CoarseSpace.solver
    stats = {}

    def scaled_solver(space, *args):
        solve, info = original(space, *args)

        def solve_and_scale(rhs):
            proposal = scale * solve(rhs)
            stats.update(proposal=proposal, gain=rhs @ proposal, curvature=proposal @ (space.matrix @ proposal))
            return proposal

        return solve_and_scale, info

    monkeypatch.setattr(CoarseSpace, "solver", scaled_solver)
    root = tmp_path / "coarse"

    def published():
        manifest = json.loads((root / "CHECKPOINT.json").read_text())
        return "correction_file" in manifest["progress"].get("coarse", {})

    status = _solve(root, coarse_factor=2, coarse_workers=1, stop=published)
    manifest = json.loads((root / "CHECKPOINT.json").read_text())
    assert manifest["progress"]["next_block"] == 0
    coarse = manifest["progress"]["coarse"]
    saved_vector = root / coarse["correction_file"]
    digest = hashlib.sha256(saved_vector.read_bytes()).hexdigest()
    assert coarse["correction_sha256"] == digest and saved_vector.name == f"COARSE_CORRECTION.{digest}.npy"
    assert status["status"] == "CHECKPOINTED_STOP"
    assert stats["gain"] == pytest.approx(result["gain"])
    assert stats["curvature"] == pytest.approx(result["curvature"])
    np.testing.assert_allclose(stats["proposal"], scale * ANCHOR_VALUE, rtol=0, atol=1e-11)
    assert status["coarse"]["step"] == pytest.approx(float(step))
    correction = np.load(saved_vector)
    np.testing.assert_allclose(correction, float(step) * stats["proposal"], rtol=0, atol=1e-11)
    update = CoarseSpace(SHAPE, 2).prolong_box((0, 0, 0), SHAPE, correction)
    update[ANCHOR] = 0
    np.testing.assert_allclose(update.ravel(), float(step) * np.asarray(result["direction"]), rtol=0, atol=1e-11)
    _assert_energy(case, result, np.reshape(case["prescribed"], SHAPE) + update)
