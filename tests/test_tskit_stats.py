"""Our stats functions vs tskit's on the exact same msprime data.

Same data, so these should agree to floating-point precision (no statistics needed).
This checks coalescent/stats.py independently of either simulator.

tskit divides diversity by sequence length unless span_normalise=False. Our L = 1,
so it would make no difference here, but we turn it off so the test stays right
if L changes. Tajimas_D has no such option: it is a ratio, so L cancels.
"""

import numpy as np
import pytest

from coalescent.reference import msprime_tree_sequence
from coalescent.stats import nucleotide_diversity, site_frequency_spectrum, tajimas_d

TOL = 1e-10


def _replicate(n, seed):
    ts = msprime_tree_sequence(n, theta=10.0, rng=seed)
    matrix = ts.genotype_matrix().T.astype(int)  # seed 3 with n = 4 gives S = 0
    return ts, matrix


@pytest.mark.parametrize("n", [4, 10, 50])
@pytest.mark.parametrize("seed", range(10))
def test_tajimas_d_matches_tskit(n, seed):
    ts, matrix = _replicate(n, seed)
    assert tajimas_d(matrix) == pytest.approx(ts.Tajimas_D(), abs=TOL, nan_ok=True)  # both NaN if S = 0


@pytest.mark.parametrize("n", [4, 10, 50])
@pytest.mark.parametrize("seed", range(10))
def test_nucleotide_diversity_matches_tskit(n, seed):
    ts, matrix = _replicate(n, seed)
    assert nucleotide_diversity(matrix) == pytest.approx(ts.diversity(span_normalise=False), abs=TOL)


@pytest.mark.parametrize("n", [4, 10, 50])
@pytest.mark.parametrize("seed", range(10))
def test_sfs_matches_tskit(n, seed):
    ts, matrix = _replicate(n, seed)
    # tskit's unfolded AFS has n+1 entries (classes 0..n); ours keeps classes 1..n-1
    afs = ts.allele_frequency_spectrum(polarised=True, span_normalise=False)
    assert np.array_equal(site_frequency_spectrum(matrix), afs[1:n])
