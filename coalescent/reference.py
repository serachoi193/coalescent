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

Bottleneck (lam = N0 / N_b, times in our units): msprime takes population sizes
at times in generations, so the size is N / lam from t_end * p*N to
(t_end + duration) * p*N generations, and N before and after. Inside, a pair
merges at rate 1/(p * N/lam) = lam / (p*N) per generation, i.e. lam per
coalescent unit, as in ours. theta (and so mu) refers to the normal size N.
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


def msprime_demography(bottleneck=None):
    """One population of size N, with size N / lam during the bottleneck."""
    demography = msprime.Demography()
    demography.add_population(name="pop", initial_size=POPULATION_SIZE)
    if bottleneck is None:
        return demography
    start = bottleneck.t_end * TIME_SCALE  # generations
    end = (bottleneck.t_end + bottleneck.duration) * TIME_SCALE
    if bottleneck.duration > 0:
        demography.add_population_parameters_change(
            time=start, initial_size=POPULATION_SIZE / bottleneck.lam, population="pop"
        )
        demography.add_population_parameters_change(time=end, initial_size=POPULATION_SIZE, population="pop")
    return demography


def msprime_tree_sequence(n, theta, rng=None, bottleneck=None):
    """Simulate one msprime tree sequence matching simulate(n, theta, bottleneck).

    Times in the tree sequence are in generations (divide by TIME_SCALE for ours).
    """
    rng = np.random.default_rng(rng)
    # msprime wants integer seeds in 1 .. 2^32 - 1; draw them from our rng so
    # one seed reproduces the whole run.
    ancestry_seed, mutation_seed = rng.integers(1, 2**32 - 1, size=2)

    ts = msprime.sim_ancestry(
        samples=n,
        ploidy=PLOIDY,
        demography=msprime_demography(bottleneck),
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


def msprime_replicate(n, theta, rng=None, bottleneck=None):
    """Run one msprime replicate matching simulate(n, theta, bottleneck).

    Returns (tmrca, total_branch_length, matrix): times in coalescent units and
    an (n, S) 0/1 array (rows = samples, columns = sites), like ours.
    """
    ts = msprime_tree_sequence(n, theta, rng, bottleneck)
    tree = ts.first()
    tmrca = tree.time(tree.root) / TIME_SCALE
    total_branch_length = tree.total_branch_length / TIME_SCALE
    matrix = ts.genotype_matrix().T.astype(int)  # (sites, samples) -> (samples, sites)
    return tmrca, total_branch_length, matrix
