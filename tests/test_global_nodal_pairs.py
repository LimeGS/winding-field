"""The global reference samples uniformly from distinct undirected node pairs."""

import numpy as np
import pytest

from whole_reference import _sample_nodal_pairs


def dense(runs, fid):
    pairs = set()
    for nodes, s in runs:
        for j, right in enumerate(nodes):
            for i, left in enumerate(nodes[:j]):
                if left != right and s[j] - s[i] >= 0.3:
                    pairs.add(tuple(sorted((left, right))))
    population = np.array(sorted(pairs), np.int64).reshape(-1, 2)
    if len(population) > 8:
        population = population[np.sort(np.random.default_rng(fid).choice(len(population), 8, replace=False))]
    return population


@pytest.mark.parametrize("run_count", [1, 3])
def test_ranks_preserve_revisits_separate_runs_and_floating_span_boundary(run_count):
    for seed in range(40):
        rng = np.random.default_rng(seed)
        runs = [
            (rng.integers(0, 20, 40), np.cumsum(rng.choice([0.0, 0.1, 0.2, 0.3, 0.4], 40))) for _ in range(run_count)
        ]
        np.testing.assert_array_equal(_sample_nodal_pairs(runs, seed), dense(runs, seed))


def test_long_fibre_samples_the_same_eight_ranks_without_allocating_all_pairs():
    # This population has ~5 billion candidates. Every distinct pair passes the span test.
    n = 100_000
    keys = np.arange(n)
    pairs = _sample_nodal_pairs([(keys, keys.astype(float))], 14)
    i, j = pairs.T
    ranks = i * (2 * n - i - 1) // 2 + j - i - 1
    np.testing.assert_array_equal(ranks, np.sort(np.random.default_rng(14).choice(n * (n - 1) // 2, 8, replace=False)))
