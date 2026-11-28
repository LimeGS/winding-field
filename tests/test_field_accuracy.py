"""Outward residual enclosures against an exact rational row-by-row oracle."""

from fractions import Fraction

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from field_accuracy import flux_norm_bounds
from field_constraints import QuadraticConstraints
from field_solver import _FieldOperator


def fraction(value):
    return Fraction(float(value))


@pytest.mark.parametrize("offset", [0.0, float(2**54)])
def test_all_residual_terms_enclose_exact_represented_objective_and_owned_subset(offset):
    # Include a repeated pair, an absolute constraint, a positive-mass group,
    # a zero-mass group and anisotropic gradients with non-dyadic decimal inputs.
    rng = np.random.default_rng(90401)
    shape = (3, 2, 4)
    n = np.prod(shape)
    x = offset + rng.normal(size=shape) * 3
    g = rng.normal(size=(*shape, 3))
    weight = rng.uniform(0.01, 2.0, size=shape)
    spacing = [2.1, 0.8, 1.3]
    rw = rng.uniform(0, 2, size=shape)
    reference = offset + rng.normal(size=shape)
    pairs = [[1, 3], [1, 3], [2, n - 1]]
    lam = 1.3
    a = rng.normal(size=(7, n))
    a[np.abs(a) < 0.8] = 0.0
    groups = np.array([-1, 0, 0, 0, 1, 1, -1])
    c = QuadraticConstraints(csr_matrix(a), [1.3, 0.02, 2.23, 0, 0, 0, 1.7], rng.normal(size=7), groups)
    mask = rng.random(shape) < 0.4
    extra = rng.normal(size=shape)

    exact = [
        (fraction(t) - fraction(s)) * fraction(w) + fraction(z)
        for t, s, w, z in zip(reference.flat, x.flat, rw.flat, extra.flat)
    ]
    for index in np.ndindex(shape):
        i = np.ravel_multi_index(index, shape)
        for axis in range(3):
            if index[axis] + 1 >= shape[axis]:
                continue
            adj = list(index)
            adj[axis] += 1
            other = tuple(adj)
            j = np.ravel_multi_index(other, shape)
            h = fraction(spacing[2 - axis])
            goal = (fraction(g[index][2 - axis]) + fraction(g[other][2 - axis])) * h / 2
            flux = (
                (fraction(weight[index]) + fraction(weight[other]))
                * (goal - fraction(x[other]) + fraction(x[index]))
                / 2
            )
            exact[i] -= flux
            exact[j] += flux
    for i, j in pairs:
        correction = fraction(lam) * (fraction(x.flat[j]) - fraction(x.flat[i]))
        exact[i] += correction
        exact[j] -= correction
    z = [fraction(t) - sum(fraction(k) * fraction(v) for k, v in zip(row, x.flat)) for row, t in zip(a, c.targets)]
    for group in {0, 1}:
        selected = np.flatnonzero(groups == group)
        mass = sum(fraction(c.weights[i]) for i in selected)
        center = sum(fraction(c.weights[i]) * z[i] for i in selected) / mass if mass else 0
        for i in selected:
            z[i] -= center
    for row, w, r in zip(a, c.weights, z):
        for i, k in enumerate(row):
            exact[i] += fraction(k) * fraction(w) * r
    exact_squared = sum(value**2 for value, fixed in zip(exact, mask.flat) if not fixed)

    op = _FieldOperator(torch.from_numpy(weight), torch.tensor(pairs), lam)
    lower, upper = flux_norm_bounds(
        op,
        g,
        spacing,
        x,
        mask,
        reference=reference,
        reference_weight=rw,
        constraints=c,
        nodal_weights=weight,
        added_interval=(extra, extra),
    )
    assert fraction(lower) ** 2 <= exact_squared <= fraction(upper) ** 2
    assert 0 < lower <= upper <= lower * (1 + 1e-10)
