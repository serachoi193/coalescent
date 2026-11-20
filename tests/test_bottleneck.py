"""Checks of the Bottleneck parameters and the bottleneck simulators."""

import math

import numpy as np
import pytest
from scipy.stats import ks_2samp

from coalescent.simulator import Bottleneck, simulate, simulate_genealogy, simulate_waiting_times
from coalescent.stats import nucleotide_diversity, segregating_sites, site_frequency_spectrum, tajimas_d


@pytest.mark.parametrize(
    "t_end, duration, lam",
    [
        (0.1, 0.05, 100.0),  # severe bottleneck
        (0.0, 0.5, 10.0),  # ended at the present
        (0.3, 0.0, 10.0),  # zero duration (no effect)
        (0.3, 0.2, 1.0),  # lam 1 (no effect)
        (0.3, 0.2, 0.2),  # expansion
        (1, 2, 3),  # ints are fine
    ],
)
def test_valid_parameters_are_accepted(t_end, duration, lam):
    b = Bottleneck(t_end, duration, lam)
    assert (b.t_end, b.duration, b.lam) == (t_end, duration, lam)


@pytest.mark.parametrize(
    "t_end, duration, lam, bad",
    [
        (-0.1, 0.05, 0.1, "t_end"),
        (0.1, -0.05, 0.1, "duration"),
        (0.1, 0.05, 0.0, "lam"),
        (0.1, 0.05, -0.1, "lam"),
        (math.nan, 0.05, 0.1, "t_end"),
        (0.1, math.nan, 0.1, "duration"),
        (0.1, 0.05, math.nan, "lam"),
        (math.inf, 0.05, 0.1, "t_end"),
        (0.1, math.inf, 0.1, "duration"),
        (0.1, 0.05, math.inf, "lam"),
    ],
)
def test_invalid_parameters_raise(t_end, duration, lam, bad):
    with pytest.raises(ValueError, match=bad):
        Bottleneck(t_end, duration, lam)

# ---------------------------------------------------------------------------
# Coalescence times with a bottleneck
#
# Each test runs against both simulate_waiting_times (times only) and
# simulate_genealogy (full tree), which must give the same time distribution.
# ---------------------------------------------------------------------------

R = 20_000

# This file runs 52 z-checks. At |z| < 3 (0.27% false alarms each) about 13% of
# full runs would fail somewhere by chance (seen: z = -3.31 at seed 11, chance;
# 20 seeds gave mean z 0.07, SD 1.11). |z| < 4 is about 0.006% per check, about
# 0.3% for the file; every recorded mutant failed with |z| >= 5.7.
Z_MAX = 4


def run_waiting_times(n, bottleneck, rng):
    return simulate_waiting_times(n, bottleneck, rng)


def run_genealogy(n, bottleneck, rng):
    genealogy = simulate_genealogy(n, bottleneck, rng)
    return genealogy.tmrca, genealogy.branch_lengths.sum()


both_simulators = pytest.mark.parametrize(
    "simulate_times", [run_waiting_times, run_genealogy], ids=["waiting_times", "genealogy"]
)


def expected_t2(bottleneck):
    """Exact E[T2] for n = 2 (pair merge rate 1, or lam inside the bottleneck).

    With a = t_end, d = duration, E[T2] = integral of P(T2 > t):
        before:  integral_0^a e^(-t) dt                       = 1 - e^(-a)
        inside:  e^(-a) * integral_0^d e^(-lam u) du          = e^(-a) (1 - e^(-lam d)) / lam
        after:   e^(-a - lam d) * integral_0^inf e^(-u) du    = e^(-a - lam d)
    """
    a, d, lam = bottleneck.t_end, bottleneck.duration, bottleneck.lam
    return (1 - math.exp(-a)) + math.exp(-a) * (1 - math.exp(-lam * d)) / lam + math.exp(-a - lam * d)


def z_score(values, expected):
    values = np.asarray(values)
    return (values.mean() - expected) / (values.std(ddof=1) / np.sqrt(len(values)))


def test_expected_t2_formula_hand_value():
    """t_end = 0.1, d = 0.05, lam = 10, worked by hand:
    (1 - e^(-0.1)) + e^(-0.1)(1 - e^(-0.5))/10 + e^(-0.6) = 0.0952 + 0.0356 + 0.5488 = 0.6796
    """
    assert expected_t2(Bottleneck(t_end=0.1, duration=0.05, lam=10.0)) == pytest.approx(0.6796, abs=1e-4)
    assert expected_t2(Bottleneck(t_end=0.3, duration=0.4, lam=1.0)) == pytest.approx(1.0)  # no effect


@both_simulators
@pytest.mark.parametrize(
    "bottleneck",
    [
        Bottleneck(t_end=0.1, duration=0.05, lam=10.0),  # short: E[T2] = 0.68, most pairs pass through
        Bottleneck(t_end=0.2, duration=0.3, lam=10.0),  # typical bottleneck
        Bottleneck(t_end=0.0, duration=0.5, lam=20.0),  # starts at the present
        Bottleneck(t_end=0.3, duration=0.05, lam=2.0),  # mild and short: waits often cross both boundaries
        Bottleneck(t_end=0.5, duration=1.0, lam=100.0),  # severe: almost all pairs merge inside
        Bottleneck(t_end=0.2, duration=0.5, lam=0.2),  # expansion
    ],
)
def test_n2_mean_tmrca_matches_exact_formula(simulate_times, bottleneck):
    rng = np.random.default_rng(2026)
    tmrcas = [simulate_times(2, bottleneck, rng)[0] for _ in range(R)]
    expected = expected_t2(bottleneck)
    z = z_score(tmrcas, expected)
    assert abs(z) < Z_MAX, f"{bottleneck}: mean {np.mean(tmrcas):.4f}, expected {expected:.4f}, z={z:.2f}"


@both_simulators
@pytest.mark.parametrize(
    "bottleneck",
    [
        Bottleneck(t_end=0.2, duration=0.3, lam=1.0),  # lam 1
        Bottleneck(t_end=0.2, duration=0.0, lam=100.0),  # zero duration
    ],
)
def test_no_effect_bottleneck_matches_constant_size(simulate_times, bottleneck):
    """n = 10: E[TMRCA] = 2(1 - 1/n) = 1.8 and E[total branch length] = 2 a1."""
    n = 10
    rng = np.random.default_rng(7)
    results = np.array([simulate_times(n, bottleneck, rng) for _ in range(R)])
    a1 = np.sum(1 / np.arange(1, n))
    z_tmrca = z_score(results[:, 0], 2 * (1 - 1 / n))
    z_length = z_score(results[:, 1], 2 * a1)
    assert abs(z_tmrca) < Z_MAX, f"TMRCA mean {results[:, 0].mean():.4f}, z={z_tmrca:.2f}"
    assert abs(z_length) < Z_MAX, f"total branch length mean {results[:, 1].mean():.4f}, z={z_length:.2f}"


@both_simulators
@pytest.mark.parametrize(
    "bottleneck",
    [
        Bottleneck(t_end=0.1, duration=0.05, lam=10.0),  # short: 55% pass through
        Bottleneck(t_end=0.3, duration=0.05, lam=2.0),  # mild: 67% pass through
        Bottleneck(t_end=0.1, duration=0.5, lam=10.0),  # long: 0.6% pass through
    ],
)
def test_n2_pass_through_probability(simulate_times, bottleneck):
    """n = 2: where the pair merges, relative to the bottleneck.

    before (T2 < a):              1 - e^(-a)
    inside (a <= T2 < a + d):     e^(-a) (1 - e^(-lam d))
    after  (T2 >= a + d):         e^(-a - lam d)   <- passed through without merging

    Each fraction gets a binomial z-test, SE = sqrt(p(1 - p) / R).

    The fractions alone miss a bottleneck that never ends: if the rate stays
    lam after the exit, a pair still passes with probability e^(-lam d), so
    every fraction is unchanged. So we also check the pairs that passed: after
    the exit the rate is back to 1 and the clock restarts (memoryless), so
    T2 - (a + d) given T2 >= a + d is Exponential(1), mean 1 (1/lam if stuck).
    """
    a, d, lam = bottleneck.t_end, bottleneck.duration, bottleneck.lam
    rng = np.random.default_rng(11)
    tmrcas = np.array([simulate_times(2, bottleneck, rng)[0] for _ in range(R)])

    observed = {
        "before": np.mean(tmrcas < a),
        "inside": np.mean((tmrcas >= a) & (tmrcas < a + d)),
        "after": np.mean(tmrcas >= a + d),
    }
    expected = {
        "before": 1 - math.exp(-a),
        "inside": math.exp(-a) * (1 - math.exp(-lam * d)),
        "after": math.exp(-a - lam * d),
    }
    for region, p in expected.items():
        z = (observed[region] - p) / math.sqrt(p * (1 - p) / R)
        assert abs(z) < Z_MAX, f"{bottleneck} {region}: observed {observed[region]:.4f}, expected {p:.4f}, z={z:.2f}"

    extra = tmrcas[tmrcas >= a + d] - (a + d)
    assert len(extra) >= 50, f"only {len(extra)} pairs passed through"
    z = z_score(extra, 1.0)
    assert abs(z) < Z_MAX, f"{bottleneck}: mean time after exit {extra.mean():.4f} (n = {len(extra)}), expected 1, z={z:.2f}"


def test_no_bottleneck_keeps_constant_size_draws():
    """bottleneck=None must give exactly the same numbers as before (one draw per merge).

    The expected values were recorded from the constant-size-only code (commit b128a75).
    """
    result = simulate_waiting_times(10, rng=np.random.default_rng(1))
    assert result == (0.7261396258647869, 3.862863342662023)


# ---------------------------------------------------------------------------
# Full simulator (genealogy + mutations) with a bottleneck
# ---------------------------------------------------------------------------

THETA = 10.0


NO_EFFECT_N, NO_EFFECT_R = 10, 10_000


@pytest.fixture(scope="module")
def constant_size_d():
    """Tajima's D from R constant-size runs (n = 10, theta = 10), the baseline for D.

    Mean D is about -0.07, not 0, so D is compared to these runs, not to an exact value.
    Different seed from the no-effect runs: the boundary redraws use extra random
    numbers, so the two streams would not be paired anyway.
    """
    rng = np.random.default_rng(32)
    return np.array([tajimas_d(simulate(NO_EFFECT_N, THETA, rng=rng)) for _ in range(NO_EFFECT_R)])


@pytest.fixture(
    scope="module",
    params=[
        Bottleneck(t_end=0.2, duration=0.3, lam=1.0),  # lam 1: redraws at both boundaries
        Bottleneck(t_end=0.2, duration=0.0, lam=100.0),  # zero duration: redraws at t_end
    ],
    ids=["lam 1", "zero duration"],
)
def no_effect_runs(request):
    """Statistics from R runs (n = 10, theta = 10) with a bottleneck that should change nothing."""
    rng = np.random.default_rng(31)
    matrices = [simulate(NO_EFFECT_N, THETA, request.param, rng) for _ in range(NO_EFFECT_R)]
    return {
        "s": np.array([segregating_sites(m) for m in matrices]),
        "pi": np.array([nucleotide_diversity(m) for m in matrices]),
        "sfs": np.array([site_frequency_spectrum(m) for m in matrices]),  # shape (R, n-1)
        "d": np.array([tajimas_d(m) for m in matrices]),
    }


def test_no_effect_bottleneck_reproduces_constant_size_s_and_pi(no_effect_runs):
    """n = 10, theta = 10, R = 10,000: exact constant-size results, with exact SEs.

    E[S]  = theta a1,  V[S]  = theta a1 + theta^2 a2           (Watterson 1975)
    E[pi] = theta,     V[pi] = b1 theta + b2 theta^2           (Tajima 1983)
    """
    n, reps = NO_EFFECT_N, NO_EFFECT_R
    s_values, pi_values = no_effect_runs["s"], no_effect_runs["pi"]

    i = np.arange(1, n)
    a1, a2 = np.sum(1 / i), np.sum(1 / i**2)
    b1 = (n + 1) / (3 * (n - 1))
    b2 = 2 * (n**2 + n + 3) / (9 * n * (n - 1))

    z_s = (s_values.mean() - THETA * a1) / np.sqrt((THETA * a1 + THETA**2 * a2) / reps)
    z_pi = (pi_values.mean() - THETA) / np.sqrt((b1 * THETA + b2 * THETA**2) / reps)
    assert abs(z_s) < Z_MAX, f"mean S {s_values.mean():.3f}, expected {THETA * a1:.3f}, z={z_s:.2f}"
    assert abs(z_pi) < Z_MAX, f"mean pi {pi_values.mean():.3f}, expected {THETA:.3f}, z={z_pi:.2f}"


@pytest.mark.parametrize("i", range(1, NO_EFFECT_N))
def test_no_effect_bottleneck_reproduces_constant_size_sfs(no_effect_runs, i):
    """Mean SFS class i = theta / i (Fu 1995); SE from the sample SD, as in test_stats.py."""
    xi = no_effect_runs["sfs"][:, i - 1]
    expected = THETA / i
    z = (xi.mean() - expected) / (xi.std(ddof=1) / np.sqrt(NO_EFFECT_R))
    assert abs(z) < Z_MAX, f"xi_{i}: mean {xi.mean():.4f}, expected {expected:.4f}, z={z:.2f}"


def test_no_effect_bottleneck_reproduces_constant_size_d(no_effect_runs, constant_size_d):
    """Two-sample KS on D vs constant-size runs, pass if p > 0.001 (NaN when S = 0 dropped)."""
    d = no_effect_runs["d"]
    d, base = d[~np.isnan(d)], constant_size_d[~np.isnan(constant_size_d)]
    p = ks_2samp(d, base).pvalue
    assert p > 0.001, f"mean D {d.mean():.3f} vs constant size {base.mean():.3f}, KS p={p:.2g}"


@pytest.mark.parametrize(
    "bottleneck",
    [
        Bottleneck(t_end=0.1, duration=0.05, lam=10.0),  # short: E[T2] = 0.68
        Bottleneck(t_end=0.2, duration=0.3, lam=10.0),  # typical
        Bottleneck(t_end=0.5, duration=1.0, lam=100.0),  # severe
        Bottleneck(t_end=0.2, duration=0.5, lam=0.2),  # expansion
    ],
)
def test_n2_pi_matches_theta_times_expected_t2(bottleneck):
    """n = 2: both branches have length T2, so mutations ~ Poisson(theta/2 * 2 T2) and
    every site differs in the one pair: E[pi] = theta E[T2]. SE from the sample SD.
    """
    rng = np.random.default_rng(41)
    pi_values = np.array([nucleotide_diversity(simulate(2, THETA, bottleneck, rng)) for _ in range(R)])
    expected = THETA * expected_t2(bottleneck)
    z = z_score(pi_values, expected)
    assert abs(z) < Z_MAX, f"{bottleneck}: mean pi {pi_values.mean():.4f}, expected {expected:.4f}, z={z:.2f}"
