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
    rows, row_weights = _grid_edge_rows(nodes, nodal_weights, ROW_SCALE)

    # a=(.5,.5,.5) has uniform octant weights, b is the exact, prescribed distant node.
    fixed_pair = [0] * len(nodes)
    for corner in np.ndindex((2, 2, 2)):
        fixed_pair[index[corner]] = 1
    fixed_pair[index[FIXED_ZYX]] = -ROW_SCALE
    # Second pair terminates halfway between two free exterior nodes along x.
    free_pair = [0] * len(nodes)
    free_pair[index[1, 0, 1]] = ROW_SCALE
    free_pair[index[0, 1, 4]] = free_pair[index[0, 1, 5]] = -ROW_SCALE // 2
    rows.extend([fixed_pair, free_pair])
    row_weights.extend([3, 5])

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
        "weights": row_weights,
        "rows": rows,
        "prolongation": prolongation,
    }


def _lean_matrix(fixture):
    reply = subprocess.run(
        [str(BRIDGE)], input=json.dumps(fixture) + "\n", text=True, capture_output=True, check=True, timeout=90
    )
    expected = json.loads(reply.stdout)
    assert expected["assembled"] == expected["global"]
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
    rows, row_weights = _grid_edge_rows(nodes, weights, row_scale=1)
    free = [node != (0, 1, 2) for node in nodes]
    block = list(range(len(nodes)))
    expected = _lean_matrix(
        {"blocks": [block], "crops": [block], "free": free, "weights": row_weights, "rows": rows, "prolongation": p}
    )
    space = CoarseSpace(shape, factor=2)
    lo = np.zeros(3, dtype=int)
    space.add_block(lo, lo, np.array(shape), np.reshape(weights, shape), np.reshape(free, shape), rows=None, slab=1)
    np.testing.assert_array_equal(space.matrix.toarray() * 8**2, expected)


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
