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


@dataclass
class Genealogy:
    """A coalescent tree for n samples, stored node by node (2n-1 nodes).

    Nodes 0..n-1 are the samples (time 0); nodes n..2n-2 are created in merge
    order, so the root is node 2n-2. Branch v is the branch above node v, so
    there are 2n-2 branches (v = 0..2n-3); the root has none.

    time:        shape (2n-1,), time each node was created
    parent:      shape (2n-1,), parent of each node (-1 for the root)
    descendants: shape (2n-1, n), descendants[v, i] is True if sample i is below node v
    """

    time: np.ndarray
    parent: np.ndarray
    descendants: np.ndarray

    @property
    def tmrca(self):
        return self.time[-1]

    @property
    def branch_lengths(self):
        """Shape (2n-2,): time[parent[v]] - time[v] for every non-root node v."""
        return self.time[self.parent[:-1]] - self.time[:-1]

    @property
    def branch_descendants(self):
        """Shape (2n-2, n): samples below each branch (the haplotype column for a mutation there)."""
        return self.descendants[:-1]


def _coalescence_wait(k, rng):
    """Waiting time until the next merge among k lineages (constant size)."""
    rate = k * (k - 1) / 2
    return rng.exponential(1 / rate)


def simulate_waiting_times(n, rng=None):
    """Simulate coalescent waiting times for n sequences under constant population size.

    Returns (tmrca, total_branch_length) in coalescent units.
    """
    rng = np.random.default_rng(rng)
    tmrca = 0.0
    total_branch_length = 0.0
    for k in range(n, 1, -1):
        wait = _coalescence_wait(k, rng)
        tmrca += wait
        total_branch_length += k * wait
    return tmrca, total_branch_length


def simulate_genealogy(n, bottleneck=None, rng=None):
    """Simulate the genealogy of n sampled sequences under constant population size.

    At each step a uniformly random pair of active lineages merges into a new node.
    Returns a Genealogy (branch lengths and the samples below each branch).
    """
    if bottleneck is not None:
        raise NotImplementedError("bottleneck not supported yet")
    rng = np.random.default_rng(rng)

    num_nodes = 2 * n - 1
    time = np.zeros(num_nodes)
    parent = np.full(num_nodes, -1)
    descendants = np.zeros((num_nodes, n), dtype=bool)
    descendants[:n] = np.eye(n, dtype=bool)

    active = list(range(n))
    t = 0.0
    for new_node in range(n, num_nodes):
        k = len(active)
        t += _coalescence_wait(k, rng)

        i, j = rng.choice(k, size=2, replace=False)
        a, b = active[i], active[j]

        time[new_node] = t
        parent[a] = new_node
        parent[b] = new_node
        descendants[new_node] = descendants[a] | descendants[b]

        active.remove(a)
        active.remove(b)
        active.append(new_node)

    return Genealogy(time, parent, descendants)


def place_mutations(genealogy, theta, rng=None):
    """Drop Poisson(theta/2 * branch_length) mutations on each branch.

    Returns an (n, S) array of 0s (ancestral) and 1s (derived), one column per
    segregating site.
    """
    rng = np.random.default_rng(rng)
    lengths = genealogy.branch_lengths
    counts = rng.poisson(theta / 2 * lengths)
    columns = np.repeat(genealogy.branch_descendants, counts, axis=0)
    return columns.T.astype(int)


def simulate(n, theta, bottleneck=None, rng=None):
    """Run one full replicate: genealogy, then mutations. Returns the (n, S) matrix."""
    rng = np.random.default_rng(rng)
    genealogy = simulate_genealogy(n, bottleneck, rng)
    return place_mutations(genealogy, theta, rng)
