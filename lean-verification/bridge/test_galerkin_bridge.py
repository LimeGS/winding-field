"""Compare the raw block checkpoint with exact global and owned-row Galerkin sums in Lean."""

import json
import subprocess
from math import prod
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from block_solver import solve_blocks
from constraint_templates import StencilConstraints
from field_block_coarse import CoarseSpace

BRIDGE = Path(__file__).resolve().parents[1] / ".lake" / "build" / "bin" / "galerkin_bridge"
SHAPE = (2, 2, 6)  # ZYX; F=2 yields coarse x positions 0, 2, 4, 5 (short final interval).
FIXED_ZYX = (1, 1, 5)
ROW_SCALE = 8  # One fractional endpoint is at the centre of eight voxels.
P_SCALE = 2  # Interpolation along x is integral or half-integral here.


def _grid_edge_rows(nodes, nodal_weights, row_scale):
    index = {node: i for i, node in enumerate(nodes)}
    rows, row_weights = [], []
    for i, node in enumerate(nodes):
        for axis in range(3):
            neighbour = list(node)
            neighbour[axis] += 1
            j = index.get(tuple(neighbour))
            if j is not None:
                edge = [0] * len(nodes)
                edge[i], edge[j] = -row_scale, row_scale
                rows.append(edge)
                row_weights.append((nodal_weights[i] + nodal_weights[j]) // 2)

    return rows, row_weights


def _exact_fixture(chunk):
    """Encode node/edge topology, pair rows and interpolation independently of core stencils."""
    nodes = list(np.ndindex(SHAPE))  # C-order flat ZYX convention used by the checkpoint.
    index = {node: i for i, node in enumerate(nodes)}
    nodal_weights = [2 * (1 + z + 2 * y + 3 * x) for z, y, x in nodes]
    grid_rows, grid_weights = _grid_edge_rows(nodes, nodal_weights, ROW_SCALE)

    # a=(.5,.5,.5) has uniform octant weights, b is the exact, prescribed distant node.
    fixed_pair = [0] * len(nodes)
    for corner in np.ndindex((2, 2, 2)):
        fixed_pair[index[corner]] = 1
    fixed_pair[index[FIXED_ZYX]] = -ROW_SCALE
    # Second pair terminates halfway between two free exterior nodes along x.
    free_pair = [0] * len(nodes)
    free_pair[index[1, 0, 1]] = ROW_SCALE
    free_pair[index[0, 1, 4]] = free_pair[index[0, 1, 5]] = -ROW_SCALE // 2
    rows = [fixed_pair, free_pair]
    row_weights = [3, 5]

    x_interpolation = [[2, 0, 0, 0], [1, 1, 0, 0], [0, 2, 0, 0], [0, 1, 1, 0], [0, 0, 2, 0], [0, 0, 0, 2]]
    prolongation = []
    for z, y, x in nodes:
        row = [0] * 16  # Coarse shape 2 × 2 × 4, with whole z and y axes represented.
        start = (2 * z + y) * 4
        row[start : start + 4] = x_interpolation[x]
        prolongation.append(row)
    owned, crops = [], []
    for lo in range(0, SHAPE[2], chunk):
        hi = lo + chunk
        owned.append([i for i, (_, _, x) in enumerate(nodes) if lo <= x < hi])
        crops.append([i for i, (_, _, x) in enumerate(nodes) if lo - 1 <= x < hi + 1])  # halo of one
    return {
        "blocks": owned,
        "crops": crops,
        "free": [node != FIXED_ZYX for node in nodes],
        "grid_weights": grid_weights,
        "grid_rows": grid_rows,
        "weights": row_weights,
        "rows": rows,
        "prolongation": prolongation,
    }


def _lean_matrix(fixture, *, expect_crop_only=False):
    reply = subprocess.run(
        [str(BRIDGE)], input=json.dumps(fixture) + "\n", text=True, capture_output=True, check=True, timeout=90
    )
    expected = json.loads(reply.stdout)
    assert expected["assembled"] == expected["global"]
    if expect_crop_only:
        assert expected["cropOnly"] == expected["global"]
    return expected["global"]


def test_bridge_preserves_integer_weights_above_float_precision():
    weight = 2**53 + 1
    # The single signed row projects to [2, -1], using both owners in reverse order.
    fixture = {
        "blocks": [[1], [0]],
        "crops": [[1], [0]],
        "free": [True, True],
        "weights": [weight],
        "rows": [[1, -1]],
        "prolongation": [[2, 0], [0, 1]],
    }
    assert _lean_matrix(fixture) == [[4 * weight, -2 * weight], [-2 * weight, weight]]


@pytest.mark.parametrize("chunk", [2, 3])
def test_raw_block_galerkin_matches_lean_global_and_owned_rows(tmp_path, chunk):
    fixture = _exact_fixture(chunk)
    expected = _lean_matrix(fixture)

    z, y, x = np.indices(SHAPE)
    weights = (2 * (1 + z + 2 * y + 3 * x)).astype(np.float32)
    target = np.zeros((*SHAPE, 3), np.float32)
    target[..., 0] = 1.0
    prescribed = np.full(SHAPE, np.nan)
    prescribed[FIXED_ZYX] = 3.0

    def crop(lo, hi):
        return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))

    def observations(lo, hi):
        selection = crop(lo, hi)
        local_weights = weights[selection]
        return target[selection], local_weights, np.ones(local_weights.shape, bool), {}

    # Production takes physical XYZ endpoints; the Lean fixture uses explicit flat ZYX rows.
    constraints = StencilConstraints.pairs(
        [[0.5, 0.5, 0.5], [1, 0, 1]],
        [[5, 1, 1], [4.5, 1, 0]],
        (0, 0, 0),
        (1, 1, 1),
        SHAPE,
        weight=[3, 5],
    )
    root = tmp_path / "field"
    solve_blocks(
        root,
        SHAPE,
        chunk=chunk,
        identity={"case": "lean-galerkin-exterior-fixed"},
        load_observations=observations,
        origin_xyz=(0, 0, 0),
        spacing_xyz=(1, 1, 1),
        order=[(0, 0, k) for k in range(6 // chunk)],
        halo=1,
        coarse_factor=2,
        constraints=constraints,
        fixed=lambda lo, hi: prescribed[crop(lo, hi)],
        sweeps=1,
        dtype="float64",
        device="cpu",
    )
    # Raw assembly precedes coarse-solver symmetrization/support filtering and linear solves.
    raw = sp.load_npz(root / "COARSE_OPERATOR.npz").toarray()
    np.testing.assert_array_equal(raw * (ROW_SCALE * P_SCALE) ** 2, expected)


def test_trilinear_galerkin_matches_lean_on_all_eight_corners():
    shape = (3, 3, 3)
    nodes = list(np.ndindex(shape))
    corners = list(np.ndindex((2, 2, 2)))
    # Each 1-D tent has numerator 2, 1 or 0 at these fine nodes, with denominator 2.
    p = [[prod(2 - abs(i - 2 * k) for i, k in zip(node, corner)) for corner in corners] for node in nodes]
    assert p[nodes.index((1, 1, 1))] == [1] * 8
    weights = [2 * (1 + z + 3 * y + 5 * x) for z, y, x in nodes]
    grid_rows, grid_weights = _grid_edge_rows(nodes, weights, row_scale=1)
    free = [node != (0, 1, 2) for node in nodes]
    block = list(range(len(nodes)))
    expected = _lean_matrix(
        {
            "blocks": [block],
            "crops": [block],
            "free": free,
            "grid_weights": grid_weights,
            "grid_rows": grid_rows,
            "weights": [],
            "rows": [],
            "prolongation": p,
        },
        expect_crop_only=True,
    )
    space = CoarseSpace(shape, factor=2)
    lo = np.zeros(3, dtype=int)
    space.add_block(lo, lo, np.array(shape), np.reshape(weights, shape), np.reshape(free, shape), rows=None, slab=1)
    np.testing.assert_array_equal(space.matrix.toarray() * 8**2, expected)


def test_halo_zero_grid_edges_rejected_and_drop_coarse_couplings():
    minimal = {
        "blocks": [[0], [1]],
        "crops": [[0], [1]],
        "free": [True, True],
        "grid_weights": [1],
        "grid_rows": [[1, -1]],
        "weights": [],
        "rows": [],
        "prolongation": [[1, 0], [0, 1]],
    }
    rejected = subprocess.run(
        [str(BRIDGE)], input=json.dumps(minimal) + "\n", text=True, capture_output=True, check=False, timeout=90
    )
    assert rejected.returncode != 0
    assert "halo < 1" in rejected.stderr

    # Without halo >= 1 (or explicit exterior reads), cropOnly matches Lean's counterexample:
    # diagonal terms from owned rows stay, while cross-face coupling drops to 0.
    unsplit = dict(minimal, grid_weights=[], grid_rows=[], weights=[1], rows=[[1, -1]])
    reply = subprocess.run(
        [str(BRIDGE)], input=json.dumps(unsplit) + "\n", text=True, capture_output=True, check=True, timeout=90
    )
    out = json.loads(reply.stdout)
    assert out["global"] == [[1, -1], [-1, 1]]
    assert out["assembled"] == out["global"]
    assert out["cropOnly"] == [[1, 0], [0, 1]]

    # Same contrast on a 3D grid split across x=2 into [0,2) and [2,3):
    # halo >= 1 preserves cross-face coarse couplings; halo = 0 drops them in both Lean cropOnly and CoarseSpace.
    shape = (3, 3, 3)
    nodes = list(np.ndindex(shape))
    corners = list(np.ndindex((2, 2, 2)))
    nodal_weights = np.full(shape, 2, dtype=int)
    grid_rows, grid_weights = _grid_edge_rows(nodes, nodal_weights.ravel().tolist(), row_scale=1)
    free = np.ones(shape, dtype=bool)
    p = [[prod(2 - abs(i - 2 * k) for i, k in zip(node, corner)) for corner in corners] for node in nodes]
    splits = [(0, 2), (2, 3)]
    owned = [[i for i, (_, _, x) in enumerate(nodes) if lo <= x < hi] for lo, hi in splits]
    crops_h1 = [[i for i, (_, _, x) in enumerate(nodes) if lo - 1 <= x < hi + 1] for lo, hi in splits]
    halo1 = _lean_matrix(
        {
            "blocks": owned,
            "crops": crops_h1,
            "free": free.ravel().tolist(),
            "grid_weights": grid_weights,
            "grid_rows": grid_rows,
            "weights": [],
            "rows": [],
            "prolongation": p,
        },
        expect_crop_only=True,
    )
    halo0_drop = subprocess.run(
        [str(BRIDGE)],
        input=json.dumps(
            {
                "blocks": owned,
                "crops": owned,
                "free": free.ravel().tolist(),
                "weights": grid_weights,
                "rows": grid_rows,
                "prolongation": p,
            }
        )
        + "\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=90,
    )
    crop_only = json.loads(halo0_drop.stdout)["cropOnly"]
    assert crop_only != halo1

    space_h1 = CoarseSpace(shape, factor=2)
    space_h0 = CoarseSpace(shape, factor=2)
    for lo_x, hi_x in splits:
        low = np.array([0, 0, lo_x])
        high = np.array([3, 3, hi_x])
        clo = np.array([0, 0, max(0, lo_x - 1)])
        chi = np.array([3, 3, min(3, hi_x + 1)])
        space_h1.add_block(clo, low, high, nodal_weights[:, :, clo[2] : chi[2]], free[:, :, clo[2] : chi[2]], None, 1)
        space_h0.add_block(low, low, high, nodal_weights[:, :, lo_x:hi_x], free[:, :, lo_x:hi_x], None, 1)
    np.testing.assert_array_equal(space_h1.matrix.toarray() * 8**2, halo1)
    assert not np.array_equal(space_h0.matrix.toarray(), space_h1.matrix.toarray())


@pytest.mark.parametrize("invalid", ["duplicate_owner", "owned_outside_crop"])
def test_galerkin_bridge_rejects_invalid_geometry(invalid):
    fixture = _exact_fixture(chunk=2)
    first_node = fixture["blocks"][0][0]
    if invalid == "duplicate_owner":
        fixture["blocks"][1].append(first_node)
        fixture["crops"][1].append(first_node)
    else:
        fixture["crops"][0].remove(first_node)
    reply = subprocess.run(
        [str(BRIDGE)], input=json.dumps(fixture) + "\n", text=True, capture_output=True, check=False, timeout=90
    )
    assert reply.returncode != 0


@pytest.mark.parametrize("chunk", [2, 3])
def test_consensus_galerkin_matches_coarse_space(chunk):
    fixture = _exact_fixture(chunk)
    nodes = list(np.ndindex(SHAPE))
    index = {node: i for i, node in enumerate(nodes)}
    free = np.asarray(fixture["free"]).reshape(SHAPE)

    # Include fixed exterior endpoint, cross-block interpolated pair, and x=0 local-only sample.
    s0_nodes = [index[z, y, x] for z in (0, 1) for y in (0, 1) for x in (0, 1)] + [index[FIXED_ZYX]]
    s0_coeffs = [1.0 / ROW_SCALE] * 8 + [-1.0]
    s1_nodes = [index[1, 0, 1], index[0, 1, 4], index[0, 1, 5]]
    s1_coeffs = [1.0, -0.5, -0.5]
    s2_nodes = [index[0, 0, 0]]
    s2_coeffs = [1.0]

    def dense_row(nids, coeffs):
        row = [0] * len(nodes)
        for nid, coeff in zip(nids, coeffs, strict=True):
            row[nid] = int(round(coeff * ROW_SCALE))
        return row

    weights = [1, 3, 4]
    query = {
        "contract": "consensus-galerkin",
        "blocks": fixture["blocks"],
        "crops": fixture["crops"],
        "free": fixture["free"],
        "weights": weights,
        "rows": [
            dense_row(s0_nodes, s0_coeffs),
            dense_row(s1_nodes, s1_coeffs),
            dense_row(s2_nodes, s2_coeffs),
        ],
        "prolongation": fixture["prolongation"],
    }
    reply = subprocess.run([str(BRIDGE)], input=json.dumps(query) + "\n", text=True, capture_output=True, check=True)
    lean = json.loads(reply.stdout)
    assert lean["den"] == sum(weights)
    assert lean["assembled"] == lean["global"]
    assembled = np.asarray(lean["assembled"])
    np.testing.assert_array_equal(assembled, assembled.T)

    def pad(values, fill):
        return values + [fill] * (len(s0_nodes) - len(values))

    constraints = StencilConstraints(
        [s0_nodes, pad(s1_nodes, s1_nodes[0]), pad(s2_nodes, s2_nodes[0])],
        [s0_coeffs, pad(s1_coeffs, 0.0), pad(s2_coeffs, 0.0)],
        SHAPE,
        weights=weights,
        targets=[0.0, 0.0, 0.0],
        groups=[0, 0, 0],
    )
    space = CoarseSpace(SHAPE, factor=2)
    zero_values = np.zeros(len(nodes), dtype=np.float64)
    for lo_x in range(0, SHAPE[2], chunk):
        hi_x = lo_x + chunk
        low = np.array([0, 0, lo_x])
        high = np.array([SHAPE[0], SHAPE[1], hi_x])
        clo = np.array([0, 0, max(0, lo_x - 1)])
        chi = np.array([SHAPE[0], SHAPE[1], min(SHAPE[2], hi_x + 1)])
        template = constraints.prepare(clo, chi)
        assert template is not None
        ext_row, ext_node, ext_coeff = template.exterior()
        rows = template.restrict(lambda ids: zero_values[ids])
        crop_shape = tuple(int(b - a) for a, b in zip(clo, chi))
        space.add_block(
            clo,
            low,
            high,
            np.zeros(crop_shape),
            free[clo[0] : chi[0], clo[1] : chi[1], clo[2] : chi[2]],
            rows,
            slab=1,
            exterior=(ext_row, ext_node, free.ravel()[ext_node], ext_coeff),
        )
    raw = space.matrix.toarray()
    np.testing.assert_array_equal(raw, raw.T)
    np.testing.assert_array_equal(raw * (lean["den"] * (ROW_SCALE * P_SCALE) ** 2), assembled)

    zero_query = {**query, "weights": [0, 0, 0]}
    zero_reply = subprocess.run(
        [str(BRIDGE)], input=json.dumps(zero_query) + "\n", text=True, capture_output=True, check=True
    )
    zero_lean = json.loads(zero_reply.stdout)
    assert zero_lean["den"] == 1
    assert zero_lean["global"] == [[0] * 16 for _ in range(16)]
    assert zero_lean["assembled"] == zero_lean["global"]
