"""Backward-in-time coalescent simulator with an optional population bottleneck.

Time is measured in coalescent units (2N generations), so with k lineages in a
population of relative size 1 the waiting time to the next coalescence is
Exponential(k(k-1)/2). Inside the bottleneck the population is lam times
smaller (lam = N0 / N_b), so the coalescence rate becomes lam * k(k-1)/2.

Mutations are placed on branches by a Poisson process with rate theta/2 per
unit branch length (infinite-sites model, theta = 4*N*mu held fixed).
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Bottleneck:
    """A period of changed population size, measured backward from the present.

    Times are in coalescent units of the normal population (2*N0 generations).
    The size change covers backward times t_end <= t < t_end + duration; the
    population has its normal size N0 before and after.

    t_end:    time (backward) when the size change ended, i.e. how recent it was (>= 0)
    duration: how long it lasted (>= 0)
    lam:      lambda in the proposal: N0 / N_b, the normal population size
              divided by the size during the period (> 0). Larger means more severe:
                lam > 1   bottleneck (e.g. 100 = shrank to 1% of N0)
                lam = 1   no change
                lam < 1   expansion
              Coalescence with k lineages has rate lam * k(k-1)/2 during the
              period, so merges happen lam times faster. (Named lam because
              lambda is a Python keyword.)

    theta = 4*N0*mu always refers to the normal size N0, not N_b.
    """

    t_end: float
    duration: float
    lam: float

    def __post_init__(self):
        for name in ("t_end", "duration", "lam"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}")
        if self.t_end < 0:
            raise ValueError(f"t_end must be >= 0, got {self.t_end}")
        if self.duration < 0:
            raise ValueError(f"duration must be >= 0, got {self.duration}")
        if self.lam <= 0:
            raise ValueError(f"lam must be > 0, got {self.lam}")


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


def _coalescence_wait(k, rng, t=0.0, bottleneck=None):
    """Waiting time from time t until the next merge among k lineages.

    The rate is k(k-1)/2, multiplied by bottleneck.lam for
    t_end <= time < t_end + duration. The rate is constant between boundaries,
    so we draw an exponential at the current rate; if it would cross the next
    boundary, we move to the boundary and draw again at the new rate. This is
    exact because the exponential is memoryless: having waited until the
    boundary without a merge, the remaining wait is a fresh exponential.
    """
    base_rate = k * (k - 1) / 2
    if bottleneck is None:
        return rng.exponential(1 / base_rate)

    start = bottleneck.t_end
    end = bottleneck.t_end + bottleneck.duration
    now = t
    while True:
        if start <= now < end:
            rate = base_rate * bottleneck.lam
            boundary = end
        elif now < start:
            rate = base_rate
            boundary = start
        else:
            rate = base_rate
            boundary = math.inf
        merge_time = now + rng.exponential(1 / rate)
        if merge_time < boundary:
            return merge_time - t
        now = boundary


def simulate_waiting_times(n, bottleneck=None, rng=None):
    """Simulate coalescent waiting times for n sequences, with an optional bottleneck.

    Returns (tmrca, total_branch_length) in coalescent units.
    """
    rng = np.random.default_rng(rng)
    tmrca = 0.0
    total_branch_length = 0.0
    for k in range(n, 1, -1):
        wait = _coalescence_wait(k, rng, tmrca, bottleneck)
        tmrca += wait
        total_branch_length += k * wait
    return tmrca, total_branch_length


def simulate_genealogy(n, bottleneck=None, rng=None):
    """Simulate the genealogy of n sampled sequences, with an optional bottleneck.

    At each step a uniformly random pair of active lineages merges into a new node.
    The bottleneck changes only the waiting times (via _coalescence_wait, starting
    from the current time t), not which pair merges.
    Returns a Genealogy (branch lengths and the samples below each branch).
    """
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
        t += _coalescence_wait(k, rng, t, bottleneck)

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
    # rng.poisson returns int64, but np.repeat needs np.intp (int32 on 32-bit
    # platforms such as Pyodide/wasm32, where int64 -> int32 is refused).
    # Counts are small, so the cast loses nothing; on 64-bit it is a no-op.
    counts = rng.poisson(theta / 2 * lengths).astype(np.intp)
    columns = np.repeat(genealogy.branch_descendants, counts, axis=0)
    return columns.T.astype(int)


def simulate(n, theta, bottleneck=None, rng=None):
    """Run one full replicate: genealogy, then mutations. Returns the (n, S) matrix."""
    rng = np.random.default_rng(rng)
    genealogy = simulate_genealogy(n, bottleneck, rng)
    return place_mutations(genealogy, theta, rng)
