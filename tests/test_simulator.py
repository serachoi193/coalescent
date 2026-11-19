"""Checks of the simulator against exact constant-size coalescent results."""

import numpy as np
import pytest

from coalescent.simulator import simulate_waiting_times

R = 10_000


@pytest.mark.parametrize("n, expected_tmrca", [(2, 1.0), (10, 1.8), (50, 1.96)])
def test_mean_tmrca_matches_theory(n, expected_tmrca):
    rng = np.random.default_rng(n)
    tmrcas = np.array([simulate_waiting_times(n, rng=rng)[0] for _ in range(R)])

    standard_error = tmrcas.std(ddof=1) / np.sqrt(R)
    z = (tmrcas.mean() - expected_tmrca) / standard_error

    assert abs(z) < 3, f"n={n}: mean {tmrcas.mean():.4f}, expected {expected_tmrca}, z={z:.2f}"
