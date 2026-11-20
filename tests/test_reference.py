"""Checks that msprime_replicate matches our model's format and units.

These test the unit conversion, not our simulator: if p*N or mu were wrong,
the means below would be off by a constant factor.

Exact constant-size results, with a1 = sum 1/i and a2 = sum 1/i^2 over i = 1..n-1:
    E[TMRCA] = 2(1 - 1/n),   V[TMRCA] = sum over k = 2..n of (2 / (k(k-1)))^2
    E[L]     = 2 a1,         V[L]     = 4 a2
    E[S]     = theta a1,     V[S]     = theta a1 + theta^2 a2
"""

import numpy as np
import pytest

from coalescent.reference import msprime_replicate

pytestmark = pytest.mark.slow  # msprime runs; skip with: pytest -m "not slow"

N, THETA, R = 10, 10.0, 5_000
I = np.arange(1, N)
A1 = np.sum(1 / I)
A2 = np.sum(1 / I**2)
K = np.arange(2, N + 1)


@pytest.mark.parametrize("n", [2, 4, 10, 50])
@pytest.mark.parametrize("seed", range(10))
def test_matrix_format_matches_ours(n, seed):
    tmrca, total_length, H = msprime_replicate(n, theta=10.0, rng=seed)

    assert H.ndim == 2 and H.shape[0] == n  # rows = samples
    assert set(np.unique(H)) <= {0, 1}
    derived_counts = H.sum(axis=0)
    assert np.all(derived_counts >= 1)
    assert np.all(derived_counts <= n - 1)
    assert 0 < tmrca < total_length or n == 2  # for n = 2, L = 2 * TMRCA
    if n == 2:
        assert total_length == pytest.approx(2 * tmrca)


def test_no_mutations_gives_n_by_0_matrix():
    _, _, H = msprime_replicate(5, theta=0.0, rng=1)
    assert H.shape == (5, 0)


def test_same_seed_same_result():
    a = msprime_replicate(10, 10.0, rng=7)
    b = msprime_replicate(10, 10.0, rng=7)
    assert a[0] == b[0] and a[1] == b[1]
    assert np.array_equal(a[2], b[2])


@pytest.fixture(scope="module")
def replicates():
    rng = np.random.default_rng(2026)
    runs = [msprime_replicate(N, THETA, rng=rng) for _ in range(R)]
    tmrca = np.array([r[0] for r in runs])
    total_length = np.array([r[1] for r in runs])
    S = np.array([r[2].shape[1] for r in runs])
    return tmrca, total_length, S


def z_score(values, expected, variance):
    return (values.mean() - expected) / np.sqrt(variance / len(values))


def test_mean_tmrca_in_coalescent_units(replicates):
    tmrca, _, _ = replicates
    variance = np.sum((2 / (K * (K - 1))) ** 2)
    assert abs(z_score(tmrca, 2 * (1 - 1 / N), variance)) < 3


def test_mean_tmrca_n2_is_one():
    """For n = 2 the TMRCA is Exponential(1): mean 1, variance 1."""
    rng = np.random.default_rng(11)
    tmrca = np.array([msprime_replicate(2, THETA, rng=rng)[0] for _ in range(10_000)])
    assert abs(z_score(tmrca, 1.0, 1.0)) < 3


def test_mean_total_branch_length_in_coalescent_units(replicates):
    _, total_length, _ = replicates
    assert abs(z_score(total_length, 2 * A1, 4 * A2)) < 3


def test_mean_S_matches_theta(replicates):
    _, _, S = replicates
    assert abs(z_score(S, THETA * A1, THETA * A1 + THETA**2 * A2)) < 3
