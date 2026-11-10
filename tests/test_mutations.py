"""Checks of place_mutations: matrix structure and the mean/variance of S.

Exact results for constant size (Watterson 1975), with a1 = sum 1/i and
a2 = sum 1/i^2 over i = 1..n-1:
    E[S] = theta * a1
    V[S] = theta * a1 + theta^2 * a2
"""

import numpy as np
import pytest

from coalescent.simulator import place_mutations, simulate

SIZES = [2, 4, 10, 50]
SEEDS = range(20)

N, THETA, R = 10, 10.0, 10_000
I = np.arange(1, N)
A1 = np.sum(1 / I)
A2 = np.sum(1 / I**2)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("seed", SEEDS)
def test_every_column_has_between_1_and_n_minus_1_ones(n, seed):
    H = simulate(n, theta=10.0, rng=seed)

    assert H.shape[0] == n
    assert set(np.unique(H)) <= {0, 1}
    derived_counts = H.sum(axis=0)  # number of samples carrying each mutation
    assert np.all(derived_counts >= 1)  # no all-0 column (every branch has a sample below it)
    assert np.all(derived_counts <= n - 1)  # no all-1 column (no branch above the root)


@pytest.fixture(scope="module")
def S_values():
    """S from R independent replicates with n = N, theta = THETA."""
    rng = np.random.default_rng(2025)
    return np.array([simulate(N, THETA, rng=rng).shape[1] for _ in range(R)])


def test_mean_S_matches_theta_a1(S_values):
    expected_mean = THETA * A1
    expected_var = THETA * A1 + THETA**2 * A2

    # the sample mean of R draws has variance V[S] / R; use the exact V[S]
    standard_error = np.sqrt(expected_var / R)
    z = (S_values.mean() - expected_mean) / standard_error

    assert abs(z) < 3, f"mean S {S_values.mean():.3f}, expected {expected_mean:.3f}, z={z:.2f}"


def test_variance_S_matches_theta_a1_plus_theta_squared_a2(S_values):
    expected_var = THETA * A1 + THETA**2 * A2

    sample_var = S_values.var(ddof=1)
    # V[sample variance] is about (m4 - s^4) / R, where m4 is the 4th central moment.
    # S is skewed (not normal), so we estimate m4 from the data instead of using 2 s^4 / (R-1).
    m4 = np.mean((S_values - S_values.mean()) ** 4)
    standard_error = np.sqrt((m4 - sample_var**2) / R)
    z = (sample_var - expected_var) / standard_error

    assert abs(z) < 3, f"var S {sample_var:.2f}, expected {expected_var:.2f}, z={z:.2f}"
