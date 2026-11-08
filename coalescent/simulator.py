"""Backward-in-time coalescent simulator with an optional population bottleneck.

Time is measured in coalescent units (2N generations), so with k lineages in a
population of relative size 1 the waiting time to the next coalescence is
Exponential(k(k-1)/2). Inside the bottleneck the population has relative size
`strength`, so the coalescence rate becomes k(k-1)/2 / strength.

Mutations are placed on branches by a Poisson process with rate theta/2 per
unit branch length (infinite-sites model, theta = 4*N*mu held fixed).
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Bottleneck:
    """A period of reduced population size, measured backward from the present.

    t_end:    time (backward) when the bottleneck ended, i.e. how recent it was
    duration: how long the bottleneck lasted
    strength: population size during the bottleneck relative to normal (0 < strength <= 1)
    """

    t_end: float
    duration: float
    strength: float


def simulate_waiting_times(n, rng=None):
    """Simulate coalescent waiting times for n sequences under constant population size.

    Returns (tmrca, total_branch_length) in coalescent units.
    """
    rng = np.random.default_rng(rng)
    tmrca = 0.0
    total_branch_length = 0.0
    for k in range(n, 1, -1):
        rate = k * (k - 1) / 2
        wait = rng.exponential(1 / rate)
        tmrca += wait
        total_branch_length += k * wait
    return tmrca, total_branch_length


def simulate_genealogy(n, bottleneck=None, rng=None):
    """Simulate the genealogy of n sampled sequences.

    Returns a representation of the tree (e.g. coalescence times and which
    lineages merged) that `place_mutations` can use.
    """
    raise NotImplementedError


def place_mutations(genealogy, theta, rng=None):
    """Drop Poisson(theta/2 * branch_length) mutations on each branch.

    Returns an (n, S) array of 0s (ancestral) and 1s (derived), one column per
    segregating site.
    """
    raise NotImplementedError


def simulate(n, theta, bottleneck=None, rng=None):
    """Run one full replicate: genealogy, then mutations. Returns the (n, S) matrix."""
    rng = np.random.default_rng(rng)
    genealogy = simulate_genealogy(n, bottleneck, rng)
    return place_mutations(genealogy, theta, rng)
