"""Summary statistics computed from an (n, S) matrix of ancestral (0) / derived (1) states.

Rows are sequences, columns are sites. Everything is built from the derived
allele count of each column (how many sequences carry a 1 there). Columns with
count 0 or n are not segregating and are ignored.

Notation, with sums over i = 1..n-1:
    a1 = sum 1/i,  a2 = sum 1/i^2,  C(n,2) = n(n-1)/2
"""

import numpy as np


def _derived_counts(matrix):
    """Return (n, counts): the sample size and the number of 1s in each column."""
    matrix = np.asarray(matrix)
    n = matrix.shape[0]
    counts = matrix.sum(axis=0).astype(int)  # axis=0: add down each column
    return n, counts


def _harmonic_sums(n):
    """Return (a1, a2) for sample size n."""
    i = np.arange(1, n)
    return np.sum(1 / i), np.sum(1 / i**2)


def site_frequency_spectrum(matrix):
    """Return the unfolded SFS: entry i-1 counts sites where i of n sequences carry the derived allele (i = 1..n-1)."""
    n, counts = _derived_counts(matrix)
    # bincount gives the number of columns with count 0, 1, ..., n; keep classes 1..n-1
    return np.bincount(counts, minlength=n + 1)[1:n]


def segregating_sites(matrix):
    """Return S, the number of segregating sites (columns with between 1 and n-1 derived alleles)."""
    return int(site_frequency_spectrum(matrix).sum())


def nucleotide_diversity(matrix):
    """Return pi, the average number of pairwise differences between sequences.

    A site with count i differs in i(n-i) of the C(n,2) pairs, so it adds
    i(n-i) / C(n,2). Columns with count 0 or n add 0 automatically.
    """
    n, counts = _derived_counts(matrix)
    num_pairs = n * (n - 1) / 2
    return float(np.sum(counts * (n - counts)) / num_pairs)


def wattersons_theta(matrix):
    """Return Watterson's estimate theta_W = S / a1."""
    n = np.asarray(matrix).shape[0]
    a1, _ = _harmonic_sums(n)
    return segregating_sites(matrix) / a1


def tajimas_d(matrix):
    """Return Tajima's D (Tajima 1989), comparing pi with Watterson's estimate S / a1.

        D = (pi - theta_W) / sqrt(e1 * S + e2 * S(S-1))

    Returns NaN when S = 0 or n < 4, where D is 0/0. For n = 2 and n = 3, every
    segregating site adds the same amount to pi, so pi = theta_W exactly (both
    are S for n = 2, both 2S/3 for n = 3), and the constants c1, c2 are both 0.
    """
    n = np.asarray(matrix).shape[0]
    S = segregating_sites(matrix)
    if S == 0 or n < 4:
        return np.nan

    a1, a2 = _harmonic_sums(n)
    b1 = (n + 1) / (3 * (n - 1))
    b2 = 2 * (n**2 + n + 3) / (9 * n * (n - 1))
    c1 = b1 - 1 / a1
    c2 = b2 - (n + 2) / (a1 * n) + a2 / a1**2
    e1 = c1 / a1
    e2 = c2 / (a1**2 + a2)

    numerator = nucleotide_diversity(matrix) - wattersons_theta(matrix)
    return numerator / np.sqrt(e1 * S + e2 * S * (S - 1))
