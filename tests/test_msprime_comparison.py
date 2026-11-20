"""Our simulator vs msprime under constant size (n = 10, theta = 10, R = 10,000 each).

Distributions: two-sample KS (TMRCA, total branch length, Tajima's D).
SFS: chi-square on pooled counts, p-value by shuffling whole replicates
(the textbook chi-square p-value is invalid here: sites in one replicate share a tree).
Means: two-sample z (S, pi, theta_W).

Pass if p > 0.001. Seeds are fixed, so each test either always passes or always fails.
Mutation tests (done by hand, see CLAUDE.md): waiting times x 1.05 failed TMRCA,
branch length, S, pi, theta_W; merging the two newest lineages failed D, SFS, pi.
"""

import pytest

from coalescent.compare import collect, compare, our_replicate
from coalescent.reference import msprime_replicate

pytestmark = pytest.mark.slow  # msprime runs; skip with: pytest -m "not slow"

N, THETA, R = 10, 10.0, 10_000
ALPHA = 0.001
LABELS = ["TMRCA", "total branch length", "Tajima's D", "pooled SFS", "S", "pi", "theta_W"]


@pytest.fixture(scope="module")
def results():
    ours = collect(our_replicate, N, THETA, R, seed=101)
    ms = collect(msprime_replicate, N, THETA, R, seed=202)
    return {row[0]: row for row in compare(ours, ms)}


@pytest.mark.parametrize("label", LABELS)
def test_matches_msprime(results, label):
    _, test, mean_ours, mean_ms, stat, p = results[label]
    assert p > ALPHA, f"{label} ({test}): stat = {stat:.3f}, p = {p:.3g}"
