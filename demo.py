"""Check-in demo: run the constant-size simulator and compare to expected values.

Run from the repo root:
    .venv/bin/python demo.py                          # n = 10, theta = 10, 2000 replicates
    .venv/bin/python demo.py --n 20 --theta 5 --reps 5000
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from coalescent.simulator import simulate
from coalescent.stats import (
    nucleotide_diversity,
    segregating_sites,
    site_frequency_spectrum,
    tajimas_d,
    wattersons_theta,
)


def main():
    parser = argparse.ArgumentParser(description="Coalescent simulator demo")
    parser.add_argument("--n", type=int, default=10, help="sample size (default 10)")
    parser.add_argument("--theta", type=float, default=10, help="theta = 4N*mu (default 10)")
    parser.add_argument("--reps", type=int, default=2000, help="number of replicates (default 2000)")
    parser.add_argument("--seed", type=int, default=2026, help="random seed (default 2026)")
    args = parser.parse_args()
    n, theta, reps = args.n, args.theta, args.reps

    rng = np.random.default_rng(args.seed)
    sfs = np.zeros((reps, n - 1))
    S = np.zeros(reps)
    pi = np.zeros(reps)
    theta_w = np.zeros(reps)
    D = np.zeros(reps)
    for r in range(reps):
        matrix = simulate(n, theta, rng=rng)
        sfs[r] = site_frequency_spectrum(matrix)
        S[r] = segregating_sites(matrix)
        pi[r] = nucleotide_diversity(matrix)
        theta_w[r] = wattersons_theta(matrix)
        D[r] = tajimas_d(matrix)

    a1 = np.sum(1 / np.arange(1, n))
    D = D[~np.isnan(D)]  # D is undefined when S = 0

    print(f"n = {n}, theta = {theta}, replicates = {reps}\n")
    print(f"  {'statistic':<12} {'simulated':>10} {'expected':>10}")
    print(f"  {'S':<12} {S.mean():>10.3f} {theta * a1:>10.3f}")
    print(f"  {'pi':<12} {pi.mean():>10.3f} {theta:>10.3f}")
    print(f"  {'theta_W':<12} {theta_w.mean():>10.3f} {theta:>10.3f}")
    print(f"  {'Tajima D':<12} {D.mean():>10.3f} {0:>10.3f}   (approx.; slightly negative in practice)")

    i = np.arange(1, n)
    fig, (ax_sfs, ax_d) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax_sfs.bar(i, sfs.mean(axis=0), color="tab:blue", label="simulated mean")
    ax_sfs.plot(i, theta / i, "o-", color="black", label="expected theta / i")
    ax_sfs.set_xticks(i)
    ax_sfs.set_xlabel("derived allele count i")
    ax_sfs.set_ylabel("mean number of sites")
    ax_sfs.set_title("Average site frequency spectrum")
    ax_sfs.legend()

    ax_d.hist(D, bins=40, color="tab:orange", edgecolor="white")
    ax_d.axvline(D.mean(), color="black", linestyle="--", label=f"mean = {D.mean():.3f}")
    ax_d.set_xlabel("Tajima's D")
    ax_d.set_ylabel("number of replicates")
    ax_d.set_title("Distribution of Tajima's D")
    ax_d.legend()

    fig.suptitle(f"Constant population size: n = {n}, theta = {theta}, {reps} replicates")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
