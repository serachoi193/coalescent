"""Checks of the summary statistics in coalescent/stats.py."""

import numpy as np
import pytest

from coalescent.stats import (
    nucleotide_diversity,
    segregating_sites,
    site_frequency_spectrum,
    tajimas_d,
    wattersons_theta,
)

# Rows are sequences, columns are sites. Column counts are [1, 1, 3].
EXAMPLE_4x3 = np.array(
    [
        [1, 0, 1],  # seq 1
        [0, 0, 1],  # seq 2
        [0, 1, 1],  # seq 3
        [0, 0, 0],  # seq 4
    ]
)


def test_hand_worked_4x3_example():
    """n = 4, worked by hand (exact fractions in the comments).

    SFS: two singletons (sites 1, 2) and one tripleton (site 3) -> [2, 0, 1]
    pi:  C(4,2) = 6 pairs; 1*3/6 + 1*3/6 + 3*1/6 = 9/6 = 1.5
    theta_W: a1 = 1 + 1/2 + 1/3 = 11/6, so 3 / (11/6) = 18/11
    D:   numerator 3/2 - 18/11 = -3/22
         e1 = 2/363, e2 = 83/30855
         variance e1*3 + e2*3*2 = 336/10285
         D = (-3/22) / sqrt(336/10285) = -0.75445...
    """
    np.testing.assert_array_equal(site_frequency_spectrum(EXAMPLE_4x3), [2, 0, 1])
    assert segregating_sites(EXAMPLE_4x3) == 3
    assert nucleotide_diversity(EXAMPLE_4x3) == pytest.approx(1.5)
    assert wattersons_theta(EXAMPLE_4x3) == pytest.approx(18 / 11)  # 1.636...
    assert tajimas_d(EXAMPLE_4x3) == pytest.approx((-3 / 22) / np.sqrt(336 / 10285))  # -0.754...


@pytest.mark.filterwarnings("error")  # NaN must come from the guard, not from a 0/0 RuntimeWarning
@pytest.mark.parametrize(
    "matrix",
    [
        [[1], [0], [0]],  # one singleton
        [[1], [1], [0]],  # one doubleton
        [[1, 0, 1], [0, 1, 1], [0, 0, 0]],  # singletons and a doubleton
    ],
)
def test_tajimas_d_is_nan_for_n_3(matrix):
    """For n = 3, D is 0/0 for every matrix.

    Every segregating site has count 1 or 2, and i(n-i) = 2 for both, so each
    site adds 2/3 to pi and pi = 2S/3. With a1 = 3/2, theta_W = 2S/3 too, so
    the numerator is 0. The constants are 0 as well: c1 = 2/3 - 2/3 = 0 and
    c2 = 5/9 - 10/9 + 5/9 = 0, so the denominator is 0.
    """
    matrix = np.array(matrix)
    assert nucleotide_diversity(matrix) == pytest.approx(wattersons_theta(matrix))
    assert np.isnan(tajimas_d(matrix))


# ---------------------------------------------------------------------------
# Simulation checks under constant size: n = 10, theta = 10, R = 10,000 replicates.
#   E[xi_i]    = theta / i              (each SFS class, i = 1..n-1)
#   E[pi]      = theta,  V[pi]      = b1*theta + b2*theta^2         (Tajima 1983)
#   E[theta_W] = theta,  V[theta_W] = (theta*a1 + theta^2*a2) / a1^2
# z = (simulated mean - expected) / SE, with SE = sqrt(variance / R).
# ---------------------------------------------------------------------------

from coalescent.simulator import simulate  # noqa: E402

N, THETA, R, SEED = 10, 10.0, 10_000, 2026
I = np.arange(1, N)
A1 = np.sum(1 / I)
A2 = np.sum(1 / I**2)
B1 = (N + 1) / (3 * (N - 1))
B2 = 2 * (N**2 + N + 3) / (9 * N * (N - 1))


@pytest.fixture(scope="module")
def replicates():
    """Statistics from R independent replicates with n = N, theta = THETA."""
    rng = np.random.default_rng(SEED)
    sfs, pi, theta_w, d = [], [], [], []
    for _ in range(R):
        H = simulate(N, THETA, rng=rng)
        sfs.append(site_frequency_spectrum(H))
        pi.append(nucleotide_diversity(H))
        theta_w.append(wattersons_theta(H))
        d.append(tajimas_d(H))
    return {
        "sfs": np.array(sfs),  # shape (R, N-1)
        "pi": np.array(pi),
        "theta_w": np.array(theta_w),
        "d": np.array(d),
    }


@pytest.mark.parametrize("i", range(1, N))
def test_mean_sfs_class_matches_theta_over_i(replicates, i):
    xi = replicates["sfs"][:, i - 1]
    expected = THETA / i
    # exact V[xi_i] (Fu 1995) is long; use the sample SD, which is accurate at R = 10,000
    standard_error = xi.std(ddof=1) / np.sqrt(R)
    z = (xi.mean() - expected) / standard_error
    assert abs(z) < 3, f"xi_{i}: mean {xi.mean():.4f}, expected {expected:.4f}, z={z:.2f}"


def test_mean_pi_matches_theta(replicates):
    pi = replicates["pi"]
    standard_error = np.sqrt((B1 * THETA + B2 * THETA**2) / R)
    z = (pi.mean() - THETA) / standard_error
    assert abs(z) < 3, f"pi: mean {pi.mean():.4f}, expected {THETA}, z={z:.2f}"


def test_mean_wattersons_theta_matches_theta(replicates):
    theta_w = replicates["theta_w"]
    standard_error = np.sqrt((THETA * A1 + THETA**2 * A2) / A1**2 / R)
    z = (theta_w.mean() - THETA) / standard_error
    assert abs(z) < 3, f"theta_W: mean {theta_w.mean():.4f}, expected {THETA}, z={z:.2f}"
