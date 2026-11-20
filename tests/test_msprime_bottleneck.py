"""Our simulator vs msprime with a bottleneck (n = 10, theta = 10, R = 10,000 each).

Conversion (coalescent/reference.py): msprime size N / lam from t_end * p*N to
(t_end + duration) * p*N generations. First checked on its own: msprime n = 2
mean T2 vs the exact E[T2] formula.

Comparison, same tests as the constant-size one (tests/test_msprime_comparison.py):
KS for TMRCA, total branch length and Tajima's D; chi-square on the pooled SFS with
a permutation p-value; two-sample z for S, pi, theta_W. Pass if p > 0.001.
Seeds are fixed, so each test either always passes or always fails.

Scenarios:
    mild:   t_end 0.1, d 0.05, lam 10   (about half of pairs pass through)
    severe: t_end 0.1, d 0.2,  lam 100  (lam d = 20: all lineages merge just after 0.1)
"""

import numpy as np
import pytest

from coalescent.compare import collect, compare, our_replicate
from coalescent.reference import msprime_replicate
from coalescent.simulator import Bottleneck
from tests.test_bottleneck import expected_t2, z_score

pytestmark = pytest.mark.slow  # msprime runs; skip with: pytest -m "not slow"

N, THETA, R = 10, 10.0, 10_000
ALPHA = 0.001
LABELS = ["TMRCA", "total branch length", "Tajima's D", "pooled SFS", "S", "pi", "theta_W"]

SCENARIOS = {
    "mild": Bottleneck(t_end=0.1, duration=0.05, lam=10.0),
    "severe": Bottleneck(t_end=0.1, duration=0.2, lam=100.0),
}


@pytest.mark.parametrize(
    "bottleneck",
    [
        SCENARIOS["mild"],
        SCENARIOS["severe"],
        Bottleneck(t_end=0.0, duration=0.5, lam=20.0),  # starts at the present
        Bottleneck(t_end=0.2, duration=0.5, lam=0.2),  # expansion
    ],
)
def test_msprime_n2_mean_t2_matches_exact_formula(bottleneck):
    """Checks the msprime conversion alone, without our simulator."""
    rng = np.random.default_rng(5)
    tmrcas = [msprime_replicate(2, 1.0, rng, bottleneck)[0] for _ in range(5_000)]
    expected = expected_t2(bottleneck)
    z = z_score(tmrcas, expected)
    assert abs(z) < 4, f"{bottleneck}: msprime mean T2 {np.mean(tmrcas):.4f}, expected {expected:.4f}, z={z:.2f}"


@pytest.fixture(scope="module", params=list(SCENARIOS))
def results(request):
    bottleneck = SCENARIOS[request.param]
    ours = collect(our_replicate, N, THETA, R, seed=101, bottleneck=bottleneck)
    ms = collect(msprime_replicate, N, THETA, R, seed=202, bottleneck=bottleneck)
    return request.param, {row[0]: row for row in compare(ours, ms)}


@pytest.mark.parametrize("label", LABELS)
def test_matches_msprime_with_bottleneck(results, label):
    scenario, rows = results
    _, test, mean_ours, mean_ms, stat, p = rows[label]
    assert p > ALPHA, f"{scenario}: {label} ({test}): ours {mean_ours:.3f}, msprime {mean_ms:.3f}, stat = {stat:.3f}, p = {p:.3g}"
