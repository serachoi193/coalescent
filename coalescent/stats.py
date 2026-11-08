"""Summary statistics computed from an (n, S) matrix of ancestral (0) / derived (1) states."""

import numpy as np


def site_frequency_spectrum(matrix):
    """Return the unfolded SFS: entry i-1 counts sites where i of n sequences carry the derived allele (i = 1..n-1)."""
    raise NotImplementedError


def segregating_sites(matrix):
    """Return S, the number of segregating sites."""
    raise NotImplementedError


def nucleotide_diversity(matrix):
    """Return pi, the average number of pairwise differences between sequences."""
    raise NotImplementedError


def tajimas_d(matrix):
    """Return Tajima's D (Tajima 1989), comparing pi with Watterson's estimate S / a_n."""
    raise NotImplementedError
