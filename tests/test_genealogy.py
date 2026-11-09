"""Checks of simulate_genealogy: tree structure and uniform choice of merging pair."""

import numpy as np
import pytest

from coalescent.simulator import simulate_genealogy

SIZES = [2, 4, 10, 50]
SEEDS = range(20)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("seed", SEEDS)
def test_tree_has_n_minus_1_merges(n, seed):
    g = simulate_genealogy(n, rng=seed)

    internal_nodes = np.arange(n, 2 * n - 1)
    assert len(internal_nodes) == n - 1
    # every merge joins exactly two lineages, so each internal node has exactly two children
    children_per_node = np.bincount(g.parent[:-1], minlength=2 * n - 1)
    assert np.all(children_per_node[internal_nodes] == 2)
    assert np.all(children_per_node[:n] == 0)  # samples have no children
    # exactly one node (the root) has no parent
    assert np.sum(g.parent == -1) == 1


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("seed", SEEDS)
def test_root_has_all_samples_below_it(n, seed):
    g = simulate_genealogy(n, rng=seed)
    root = np.flatnonzero(g.parent == -1)[0]

    assert root == 2 * n - 2
    assert np.all(g.descendants[root])


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("seed", SEEDS)
def test_branch_lengths_add_up_to_total_branch_length(n, seed):
    g = simulate_genealogy(n, rng=seed)

    # independent calculation: between consecutive merges there are k lineages,
    # so that interval adds k * (interval length) to the total branch length
    merge_times = g.time[n:]
    intervals = np.diff(merge_times, prepend=0.0)
    k = np.arange(n, 1, -1)
    total_from_intervals = np.sum(k * intervals)

    assert np.all(g.branch_lengths >= 0)
    assert np.isclose(g.branch_lengths.sum(), total_from_intervals)


def test_samples_0_and_1_merge_first_with_probability_one_sixth():
    n, R = 4, 20_000
    p = 1 / 6  # 1 / C(4,2)
    rng = np.random.default_rng(2024)

    first_merge = n  # node n is created by the first merge
    target = np.array([True, True, False, False])
    hits = sum(
        np.array_equal(simulate_genealogy(n, rng=rng).descendants[first_merge], target)
        for _ in range(R)
    )

    p_hat = hits / R
    standard_error = np.sqrt(p * (1 - p) / R)
    z = (p_hat - p) / standard_error

    assert abs(z) < 3, f"observed {p_hat:.4f}, expected {p:.4f}, z={z:.2f}"
