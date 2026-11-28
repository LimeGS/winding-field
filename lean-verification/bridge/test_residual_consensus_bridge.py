"""Compare the executable affine-residual and consensus contracts with CPU core operators."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from block_solver import solve_blocks
from constraint_templates import StencilConstraints
from field_block_coarse import CoarseSpace, block_residual
from field_constraints import QuadraticConstraints
from field_store import BlockStore

BRIDGE = Path(__file__).resolve().parents[1] / ".lake/build/bin/galerkin_bridge"
SHAPE = (1, 1, 6)
BLOCKS = [[0, 1, 2], [3, 4, 5]]
CROPS = [[0, 1, 2, 3], [2, 3, 4, 5]]


def _fixture(kind):
    return {
        "contract": kind,
        "blocks": BLOCKS,
        "crops": CROPS,
        "free": [True, True, True, True, True, False],
        "prescribed": [0, 0, 0, 0, 0, 3],
        "stored": [1, 2, -1, 0, 7, 11],
        "pending": [False, False, False, True, True, True],
        "correction": [8, 4, 3, 2, -3, 29],
        # The four coarse nodes are at x=0,2,4,5. Encode their hats at twice the physical scale.
        "prolongation": [[2, 0, 0, 0], [1, 1, 0, 0], [0, 2, 0, 0], [0, 1, 1, 0], [0, 0, 2, 0], [0, 0, 0, 2]],
    }


def _lean(payload):
    run = subprocess.run(
        [str(BRIDGE)], input=json.dumps(payload) + "\n", text=True, capture_output=True, check=True, timeout=30
    )
    return json.loads(run.stdout)


def _bounds(ids):
    return np.array([0, 0, ids[0]]), np.array([1, 1, ids[-1] + 1])


def _row(lo, hi, sign=1):
    values = [0] * SHAPE[-1]
    values[lo], values[hi] = sign, -sign
    return values


def _flux_residual(x):
    """Fine reference from the five oriented edge fluxes and both physical pair defects."""
    result = np.zeros(6)
    edge_flux = np.array([3, 5, 7, 9, 11]) * (np.array([2, 6, 10, 14, 18]) - np.diff(x))
    result[:-1] -= edge_flux
    result[1:] += edge_flux
    for a, b, weight, target in [(0, 5, 3, -1), (1, 4, 5, 2)]:
        flux = weight * (target - (x[a] - x[b]))
        result[a] += flux
        result[b] -= flux
    result[5] = 0  # Prescribed value, so its normal equation is eliminated.
    return result


def test_residual_and_reference_agree_with_owned_core_fluxes():
    fixture = _fixture("residual")
    fixture.update(
        rows=[_row(i, i + 1, -1) for i in range(5)] + [_row(0, 5), _row(1, 4)],
        weights=[3, 5, 7, 9, 11, 3, 5],
        targets=[2, 6, 10, 14, 18, -1, 2],
    )
    lean = _lean(fixture)
    # Node 1 is committed, node 4 still needs its correction, and node 5 must read its anchor.
    physical = np.array([1, 2, -1, 2, 4, 3], dtype=np.float64)
    reference = np.array([0, 0, 0, 0, 0, 3], dtype=np.float64)
    np.testing.assert_array_equal(lean["field"], physical)
    exact, exact_reference = _flux_residual(physical), _flux_residual(reference)
    np.testing.assert_array_equal(lean["global"], exact)
    assert lean["normSq"] == exact @ exact
    assert lean["referenceNormSq"] == exact_reference @ exact_reference

    pairs = StencilConstraints([[0, 5], [1, 4]], [[1, -1], [1, -1]], SHAPE, weights=[3, 5], targets=[-1, 2])
    nodal_weights = 2 + 2 * np.arange(6, dtype=float)
    free = np.asarray(fixture["free"])
    space = CoarseSpace(SHAPE, factor=2)
    rhs = np.zeros(space.size)
    reused_targets_norm_sq = 0.0
    for block, crop, lean_owned in zip(BLOCKS, CROPS, lean["owned"], strict=True):
        lo, hi = _bounds(crop)
        local = np.asarray(block) - crop[0]
        gradient = np.zeros((1, 1, len(crop), 3))
        gradient[..., 0] = 2 * np.asarray(crop)  # x spacing 2 gives the five oriented targets.
        args = gradient, nodal_weights[crop].reshape(1, 1, -1), (2, 1, 1)
        mask = (~free[crop]).reshape(1, 1, -1)
        rows = pairs.restrict(lo, hi, lambda ids: physical[ids])
        ref_rows = pairs.restrict(lo, hi, lambda ids: reference[ids])
        r, hybrid = block_residual(*args, rows, physical[crop].reshape(1, 1, -1), mask, "cpu")
        ref, _ = block_residual(*args, ref_rows, reference[crop].reshape(1, 1, -1), mask, "cpu")
        owned = r.ravel()[local]
        np.testing.assert_array_equal(owned, exact[block])
        np.testing.assert_array_equal(lean_owned, owned)
        np.testing.assert_array_equal(ref.ravel()[local], exact_reference[block])
        space.restrict_box(*_bounds(block), owned.reshape(1, 1, -1), free[block].reshape(1, 1, -1), rhs)
        hybrid_values = hybrid.ravel()[local]
        reused_targets_norm_sq += hybrid_values @ hybrid_values
    np.testing.assert_array_equal(lean["rhs"], 2 * rhs)
    assert reused_targets_norm_sq != lean["referenceNormSq"]


@pytest.mark.parametrize("weights", [[1, 3], [0, 0]], ids=["exterior-group-member", "zero-mass"])
def test_consensus_preserves_an_exterior_only_group_member(weights):
    fixture = _fixture("consensus")
    fixture.update(rows=[[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1]], targets=[2, -1], weights=weights)
    lean = _lean(fixture)
    physical = np.array([1, 2, -1, 2, 4, 3], dtype=np.float64)
    mass = sum(weights)
    # Complete-group deviations at x=0 and x=5 are -1 and +4. The second node is an anchor
    # but its observation still changes the shared mean and the normal equation of the first.
    deviations = np.array([-1, 4])
    expected = np.zeros(6, dtype=int)
    expected[[0, 5]] = np.asarray(weights) * (mass * deviations - np.dot(weights, deviations))
    assert lean["den"] == (mass or 1)
    np.testing.assert_array_equal(lean["global"], expected)

    group = StencilConstraints([[0], [5]], [[1], [1]], SHAPE, weights=weights, targets=[2, -1], groups=[0, 0])
    for block, crop, lean_owned in zip(BLOCKS, CROPS, lean["owned"], strict=True):
        rows = group.restrict(*_bounds(crop), lambda ids: physical[ids])
        # Each crop touches one observation. The second one must survive with an empty local row.
        assert np.count_nonzero(np.diff(rows.matrix.indptr) == 0) == 1
        operator = rows.operator("cpu", dtype=np.float64)
        equation = (operator.matvec(torch.from_numpy(physical[crop])) - operator.rhs()).numpy()
        local = np.asarray(block) - crop[0]
        numerator = equation[local] * lean["den"]
        np.testing.assert_array_equal(numerator, expected[block])
        np.testing.assert_array_equal(lean_owned, numerator)


def test_block_solver_exterior_reader_agrees_with_lean_before_first_local_commit(tmp_path):
    # With zero slopes and a zero-target pair, the exact solution is the constant anchor.
    # The seeded store forces separate current/reference restrictions before the first local solve.
    shape = (2, 2, 6)
    nodes = list(np.ndindex(shape))
    n = len(nodes)
    encoded_pair = [0] * n
    encoded_pair[0], encoded_pair[5] = 1, -1
    fixture = dict(
        contract="residual",
        blocks=[[i for i, (_, _, x) in enumerate(nodes) if x in block] for block in BLOCKS],
        crops=[[i for i, (_, _, x) in enumerate(nodes) if x in crop] for crop in CROPS],
        free=[i != 5 for i in range(n)],
        prescribed=[3 if i == 5 else 0 for i in range(n)],
        stored=[12 if i == 5 else 0 for i in range(n)],
        rows=[encoded_pair],
        weights=[1],
        targets=[0],
        correction=[3] * n,
        pending=[True] * n,
        prolongation=[[] for _ in nodes],
    )
    expected = _lean(fixture)["field"]
    assert expected == [3] * n
    pairs = StencilConstraints([[0, 5]], [[1, -1]], shape)
    left_reads = []

    class Probe:
        def __call__(self, lo, hi, read):
            if lo[2] == 0:
                left_reads.append(np.asarray(read(np.array([4, 5]))).copy())
            return pairs.restrict(lo, hi, read)

        def exterior(self, lo, hi):
            return pairs.prepare(lo, hi).exterior()

    def observations(lo, hi):
        shape = tuple(hi - lo)
        return np.zeros((*shape, 3), np.float32), np.ones(shape, np.float32), np.ones(shape, bool), {}

    prescribed = np.full(shape, np.nan)
    prescribed[0, 0, 5] = 3
    root = tmp_path / "field"
    options = dict(
        root=root,
        shape=shape,
        chunk=3,
        order=[(0, 0, 0), (0, 0, 1)],
        halo=1,
        identity={"fixture": "lean-exterior-read"},
        origin_xyz=(0, 0, 0),
        spacing_xyz=(1, 1, 1),
        load_observations=observations,
        fixed=lambda lo, hi: prescribed[:, :, lo[2] : hi[2]],
        constraints=Probe(),
        coarse_factor=2,
        coarse_floor=0.0,
        sweeps=1,
        dtype="float64",
        device="cpu",
    )
    solve_blocks(**options, stop=lambda: True)
    checkpoint = json.loads((root / "CHECKPOINT.json").read_text())
    with BlockStore(root, shape, 3, checkpoint["identity"], resume=True) as store:
        for k, block in enumerate(BLOCKS):
            values = np.asarray(fixture["stored"]).reshape(shape)[:, :, block]
            store.commit((0, 0, k), values, checkpoint["progress"], np.ones(values.shape, bool))
    status = solve_blocks(**options, resume=True)
    assert status["status"] == "SWEEP_BUDGET_REACHED"
    # The free exterior endpoint initially reads zero and acquires the pending coarse correction.
    # At every restriction the prescribed endpoint must read exactly 3, despite the stored 12.
    np.testing.assert_array_equal(left_reads[0], [0, 3])
    assert all(sample[1] == expected[5] for sample in left_reads)
    np.testing.assert_allclose(left_reads[-1], expected[4:6], rtol=0, atol=1e-12)


def _mixed_case(kind):
    # Both groups and the independent crossing pair contribute at node 0. Groups cross crops
    # and the anchored exterior node 5 contributes to group 17 as well as to the pair.
    nodes = np.array([[0, 0], [0, 5], [0, 1], [5, 5], [4, 4], [3, 3]])
    coefficients = np.array([[1, 0], [1, -1], [1, 1], [1, 0], [1, 0], [1, 0]])
    weights, targets, groups = [1, 5, 2, 2, 1, 1], [2, -1, 1, -1, 1, 3], [17, -1, 73, 17, 73, 17]
    matrix = np.zeros((len(nodes), SHAPE[-1]), dtype=int)
    np.add.at(matrix, (np.arange(len(nodes))[:, None], nodes), coefficients)
    fixture = _fixture(kind)
    fixture.update(rows=matrix.tolist(), weights=weights, targets=targets, groups=groups)
    full = QuadraticConstraints(csr_matrix(matrix), weights, targets, groups)
    stencils = StencilConstraints(nodes, coefficients, SHAPE, weights=weights, targets=targets, groups=groups)
    return fixture, full, stencils


def _normal_residual(rows, field):
    op = rows.operator("cpu", dtype=np.float64)
    return (op.rhs() - op.matvec(torch.from_numpy(field))).numpy()


def test_mixed_residual_agrees_with_full_and_cropped_quadratic_constraints():
    fixture, full, stencils = _mixed_case("mixed-residual")
    lean = _lean(fixture)
    physical = np.array([1, 2, -1, 2, 4, 3], dtype=np.float64)
    reference = np.array([0, 0, 0, 0, 0, 3], dtype=np.float64)
    free = np.asarray(fixture["free"])
    np.testing.assert_array_equal(lean["field"], physical)
    np.testing.assert_array_equal(full.group_sum, [4, 3])
    den = lean["den"]
    assert den == 12
    assert lean["normSq"] != lean["referenceNormSq"]
    for field, norm_key in [(physical, "normSq"), (reference, "referenceNormSq")]:
        scaled = den * np.where(free, _normal_residual(full, field), 0)
        if norm_key == "normSq":
            np.testing.assert_allclose(lean["global"], scaled, rtol=0, atol=1e-12)
        assert lean[norm_key] == pytest.approx(scaled @ scaled, rel=1e-14)
        owned_norm = 0.0
        for block, crop, lean_owned in zip(BLOCKS, CROPS, lean["owned"], strict=True):
            restricted = stencils.restrict(*_bounds(crop), lambda ids: field[ids])
            local = np.asarray(block) - crop[0]
            owned = den * np.where(free[block], _normal_residual(restricted, field[crop])[local], 0)
            np.testing.assert_allclose(owned, scaled[block], rtol=0, atol=1e-12)
            if norm_key == "normSq":
                np.testing.assert_allclose(lean_owned, owned, rtol=0, atol=1e-12)
            owned_norm += owned @ owned
        assert lean[norm_key] == pytest.approx(owned_norm, rel=1e-14)


@pytest.mark.parametrize("kind", ["energy-local", "energy-coarse"])
def test_mixed_energy_agrees_with_weighted_centered_observations(kind):
    fixture, full, _ = _mixed_case(kind)
    x = np.array([1, 2, -1, 2, 4, 3], dtype=np.float64)
    if kind == "energy-local":
        fixture.update(activeBlock=0, direction=[3, 0, 0, 9, 0, 5])
        direction = np.array([3, 0, 0, 0, 0, 0], dtype=np.float64)
    else:
        fixture.update(coarseCorrection=[1, 0, 1, 5])
        direction = np.array([2, 1, 0, 1, 2, 0], dtype=np.float64)
    lean = _lean(fixture)
    scale = lean["energyScale"]
    assert scale == 12**2
    np.testing.assert_array_equal(lean["direction"], direction)
    gain = direction @ _normal_residual(full, x)
    curvature = direction @ (_normal_residual(full, x) - _normal_residual(full, x + direction))
    assert lean["gain"] / scale == pytest.approx(gain, rel=1e-14)
    assert lean["curvature"] / scale == pytest.approx(curvature, rel=1e-14)
    # This local proposal needs damping. The coarse proposal has an interior constrained minimum.
    step_num, step_den = lean["step"]
    step = step_num / step_den
    assert 0 < step < 1
    assert step == pytest.approx(gain / curvature, rel=1e-14)
    before = full.weights @ full.residual(x) ** 2
    after = full.weights @ full.residual(x + step * direction) ** 2
    assert after < before
    assert lean["before"] / scale == pytest.approx(before, rel=1e-14)
    assert lean["afterNumerator"] / (scale * step_den**2) == pytest.approx(after, rel=1e-14)
