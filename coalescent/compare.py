"""Compare our simulator against msprime, under constant size or with a bottleneck.

Run as a script for a results table:
    .venv/bin/python -m coalescent.compare
"""

import numpy as np
from scipy import stats as sps

from coalescent.reference import msprime_replicate
from coalescent.simulator import place_mutations, simulate_genealogy
from coalescent.stats import (
    nucleotide_diversity,
    segregating_sites,
    site_frequency_spectrum,
    tajimas_d,
    wattersons_theta,
)


def our_replicate(n, theta, rng, bottleneck=None):
    """One run of our simulator, returned in the same form as msprime_replicate."""
    genealogy = simulate_genealogy(n, bottleneck, rng=rng)
    matrix = place_mutations(genealogy, theta, rng=rng)
    return genealogy.tmrca, genealogy.branch_lengths.sum(), matrix


def collect(replicate, n, theta, R, seed, bottleneck=None):
    """Run R replicates and return per-replicate summaries as arrays."""
    rng = np.random.default_rng(seed)
    out = {k: np.empty(R) for k in ("tmrca", "total_length", "S", "pi", "theta_w", "D")}
    out["sfs"] = np.empty((R, n - 1))
    for r in range(R):
        tmrca, total_length, matrix = replicate(n, theta, rng=rng, bottleneck=bottleneck)
        out["tmrca"][r] = tmrca
        out["total_length"][r] = total_length
        out["S"][r] = segregating_sites(matrix)
        out["pi"][r] = nucleotide_diversity(matrix)
        out["theta_w"][r] = wattersons_theta(matrix)
        out["D"][r] = tajimas_d(matrix)
        out["sfs"][r] = site_frequency_spectrum(matrix)
    return out


def two_sample_z(x, y):
    """z and two-sided p for a difference in means, SE from the sample SDs."""
    se = np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
    z = (x.mean() - y.mean()) / se
    return z, 2 * sps.norm.sf(abs(z))


def _pooled_chi2(sfs_a, sfs_b):
    table = np.vstack([sfs_a.sum(axis=0), sfs_b.sum(axis=0)])
    return sps.chi2_contingency(table)[0]


def sfs_permutation_test(sfs_a, sfs_b, permutations=4999, seed=0):
    """Chi-square statistic on pooled SFS counts, with a p-value from shuffling replicates.

    The textbook chi-square p-value assumes every site is an independent draw, but
    sites from the same replicate share one tree, so pooled counts vary much more
    than that (two batches from the same simulator 'fail' at p ~ 1e-10). Shuffling
    whole replicates (rows) between the two groups keeps each tree's sites together,
    so the null distribution includes that extra variation.
    """
    rng = np.random.default_rng(seed)
    observed = _pooled_chi2(sfs_a, sfs_b)
    both = np.vstack([sfs_a, sfs_b])
    m = len(sfs_a)
    exceed = 0
    for _ in range(permutations):
        order = rng.permutation(len(both))
        if _pooled_chi2(both[order[:m]], both[order[m:]]) >= observed:
            exceed += 1
    return observed, (exceed + 1) / (permutations + 1)


def compare(ours, ms):
    """Return a list of result rows: (statistic, test, mean_ours, mean_ms, test_stat, p)."""
    rows = []
    for key, label in [("tmrca", "TMRCA"), ("total_length", "total branch length"), ("D", "Tajima's D")]:
        x, y = ours[key], ms[key]
        x, y = x[~np.isnan(x)], y[~np.isnan(y)]  # D is NaN when S = 0
        result = sps.ks_2samp(x, y)
        rows.append((label, "KS", x.mean(), y.mean(), result.statistic, result.pvalue))

    chi2, p = sfs_permutation_test(ours["sfs"], ms["sfs"])
    rows.append(("pooled SFS", "chi-sq, perm.", np.nan, np.nan, chi2, p))

    for key, label in [("S", "S"), ("pi", "pi"), ("theta_w", "theta_W")]:
        z, p = two_sample_z(ours[key], ms[key])
        rows.append((label, "z", ours[key].mean(), ms[key].mean(), z, p))
    return rows


def print_table(rows):
    print(f"{'statistic':<22}{'test':<14}{'ours':>9}{'msprime':>9}{'stat':>10}{'p':>10}")
    for label, test, a, b, stat, p in rows:
        a_s = "" if np.isnan(a) else f"{a:.3f}"
        b_s = "" if np.isnan(b) else f"{b:.3f}"
        print(f"{label:<22}{test:<14}{a_s:>9}{b_s:>9}{stat:>10.3f}{p:>10.3g}")


if __name__ == "__main__":
    N, THETA, R = 10, 10.0, 10_000
    ours = collect(our_replicate, N, THETA, R, seed=101)
    ms = collect(msprime_replicate, N, THETA, R, seed=202)
    print(f"n = {N}, theta = {THETA}, R = {R} per simulator (seeds 101, 202)\n")
    print_table(compare(ours, ms))
