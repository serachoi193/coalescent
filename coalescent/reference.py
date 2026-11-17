"""msprime reference simulator, set up to match our model and units.

Our simulator: time in coalescent units (each pair of lineages merges at rate 1),
mutations at rate theta/2 per unit of branch length, infinite sites, one tree.

msprime: time in generations. With ploidy p and population size N, each pair
merges at rate 1/(p*N) per generation, and mutations fall at rate mu per base
per generation along a sequence of length L. So

    t_ours = t_generations / (p * N)
    theta  = 2 * p * N * mu * L,  i.e.  mu = theta / (2 * p * N * L)

We pick p = 1, N = 1, L = 1, which makes p * N = 1 (msprime time = our time)
and mu = theta / 2 (our mutation rate). The constants below keep the general
formulas visible so a different choice (e.g. p = 2, N = 10_000) still works.
"""

import msprime
import numpy as np

PLOIDY = 1  # p: gene copies per individual, so samples=n gives n gene copies
POPULATION_SIZE = 1  # N: with p = 1, one msprime generation = one coalescent unit
SEQUENCE_LENGTH = 1  # L: theta is per locus, so one unit-length locus

TIME_SCALE = PLOIDY * POPULATION_SIZE  # generations per coalescent unit


def mutation_rate(theta):
    """msprime per-base, per-generation rate mu that gives our theta."""
    return theta / (2 * PLOIDY * POPULATION_SIZE * SEQUENCE_LENGTH)


def msprime_tree_sequence(n, theta, rng=None):
    """Simulate one msprime tree sequence matching simulate(n, theta).

    Times in the tree sequence are in generations (divide by TIME_SCALE for ours).
    """
    rng = np.random.default_rng(rng)
    # msprime wants integer seeds in 1 .. 2^32 - 1; draw them from our rng so
    # one seed reproduces the whole run.
    ancestry_seed, mutation_seed = rng.integers(1, 2**32 - 1, size=2)

    ts = msprime.sim_ancestry(
        samples=n,
        ploidy=PLOIDY,
        population_size=POPULATION_SIZE,
        sequence_length=SEQUENCE_LENGTH,
        recombination_rate=0,  # one tree for the whole locus, like ours
        random_seed=int(ancestry_seed),
    )
    ts = msprime.sim_mutations(
        ts,
        rate=mutation_rate(theta),
        discrete_genome=False,  # continuous positions: every mutation at a new site
        model=msprime.BinaryMutationModel(),  # alleles 0 (ancestral) and 1 (derived)
        random_seed=int(mutation_seed),
    )
    return ts


def msprime_replicate(n, theta, rng=None):
    """Run one msprime replicate matching simulate(n, theta).

    Returns (tmrca, total_branch_length, matrix): times in coalescent units and
    an (n, S) 0/1 array (rows = samples, columns = sites), like ours.
    """
    ts = msprime_tree_sequence(n, theta, rng)
    tree = ts.first()
    tmrca = tree.time(tree.root) / TIME_SCALE
    total_branch_length = tree.total_branch_length / TIME_SCALE
    matrix = ts.genotype_matrix().T.astype(int)  # (sites, samples) -> (samples, sites)
    return tmrca, total_branch_length, matrix
