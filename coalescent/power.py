"""Detection power: how many independent loci are needed to detect a bottleneck with Tajima's D?

A dataset is L independent loci (each its own genealogy: free recombination between loci,
none within), all with the same n and theta. Its statistic is the mean of Tajima's D over
the loci with S > 0 (D is NaN when S = 0). If every locus has S = 0 the dataset's mean is
NaN, and it never rejects.

Test (two-sided, level alpha):
    1. null: simulate constant-size datasets with the SAME n, theta and L, take the
       alpha/2 and 1 - alpha/2 quantiles of their means as cutoffs (lo, hi);
    2. a dataset rejects "constant size" if its mean is < lo or > hi;
    3. power = fraction of bottleneck datasets that reject.
The null and the tested datasets use separate random streams, so the cutoffs are not
estimated from the same runs they are applied to.

Calibration: a no-effect bottleneck (lam = 1, d = 0) is the constant-size model, so it
should reject in about alpha of datasets, about alpha/2 in EACH tail.

Grid run (`run_grid`, command line below): 8 settings x 9 values of L. For each L, ONE null
(constant size, `null_reps` datasets) is shared by all settings, as the sweep's baseline is.
Every (L, null or setting) gets its own stream from SeedSequence(seed), so results do not
depend on the order of the grid. Cost: 888 x (8 reps + null_reps) locus runs, about
0.057 ms each (pilot), so the defaults (2,000 / 5,000) take about 18 min.

Usage:
    .venv/bin/python -m coalescent.power --reps 100 --null-reps 100 --out results/power_pilot.csv
    .venv/bin/python -m coalescent.power        # full run -> results/power.csv
"""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

from coalescent.simulator import Bottleneck, simulate
from coalescent.stats import tajimas_d

ALPHA = 0.05
N_LOCI = [1, 2, 5, 10, 20, 50, 100, 200, 500]
# (label, bottleneck); shifts in mean D from the main sweep (results/sweep.csv) in comments
SETTINGS = [
    ("no effect", Bottleneck(0.1, 0.0, 1.0)),          # calibration: power should be alpha at every L
    ("severe", Bottleneck(0.1, 0.05, 100.0)),          # -1.14
    ("old moderate", Bottleneck(1.0, 0.1, 100.0)),     # -0.23
    ("weak negative", Bottleneck(1.0, 0.1, 5.0)),      # -0.06
    ("most positive", Bottleneck(0.01, 0.01, 50.0)),   # +0.43
    ("moderate positive", Bottleneck(0.01, 0.01, 5.0)),  # +0.12
    ("weak positive", Bottleneck(0.1, 0.1, 2.0)),      # +0.04
    ("ancient", Bottleneck(10.0, 0.1, 50.0)),          # about 0 (control)
]
DEFAULT_SEED = 2029  # sweep grids use 2026-2028
DEFAULT_OUT = "results/power.csv"


def locus_d(n, theta, bottleneck, n_values, rng):
    """Tajima's D for `n_values` independent loci (NaN where S = 0)."""
    return np.array([tajimas_d(simulate(n, theta, bottleneck, rng)) for _ in range(n_values)])


def mean_over_loci(d_matrix):
    """Row means of a (datasets, L) array of per-locus D, skipping NaN; NaN if a row is all NaN.

    Written out instead of np.nanmean, which warns on all-NaN rows.
    """
    valid = ~np.isnan(d_matrix)
    counts = valid.sum(axis=1)
    sums = np.where(valid, d_matrix, 0.0).sum(axis=1)
    means = np.full(len(d_matrix), np.nan)
    means[counts > 0] = sums[counts > 0] / counts[counts > 0]
    return means


def dataset_means(n, theta, bottleneck, n_loci, n_datasets, rng):
    """Mean D (over loci with S > 0) for each of `n_datasets` datasets of `n_loci` loci."""
    d = locus_d(n, theta, bottleneck, n_datasets * n_loci, rng)
    return mean_over_loci(d.reshape(n_datasets, n_loci))


def cutoffs(null_means, alpha=ALPHA):
    """Two-sided cutoffs: the alpha/2 and 1 - alpha/2 quantiles of the null means (NaN dropped)."""
    finite = null_means[~np.isnan(null_means)]
    lo, hi = np.quantile(finite, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def rejection_rates(means, lo, hi):
    """Fractions of datasets below lo, above hi, and total (NaN means count as no rejection)."""
    low = float(np.mean(means < lo))  # comparisons with NaN are False
    high = float(np.mean(means > hi))
    return {"frac_low": low, "frac_high": high, "power": low + high}


def power_one(n, theta, bottleneck, n_loci, n_datasets, null_datasets, seed, alpha=ALPHA):
    """Power of the mean-D test for one bottleneck setting and one number of loci.

    Stream 0 of SeedSequence(seed) builds the null, stream 1 the bottleneck datasets.
    Returns cutoffs, rejection fractions (each tail and total), mean of the dataset means,
    and the fraction of datasets whose mean is NaN (every locus S = 0).
    """
    null_stream, test_stream = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    null = dataset_means(n, theta, None, n_loci, null_datasets, null_stream)
    lo, hi = cutoffs(null, alpha)
    test = dataset_means(n, theta, bottleneck, n_loci, n_datasets, test_stream)
    finite = test[~np.isnan(test)]
    return {
        "n_loci": n_loci,
        "n_datasets": n_datasets,
        "null_datasets": null_datasets,
        "lo": lo,
        "hi": hi,
        **rejection_rates(test, lo, hi),
        "mean_of_means": float(finite.mean()) if len(finite) else math.nan,
        "frac_nan": float(np.mean(np.isnan(test))),
    }


def run_grid(n, theta, reps, null_reps, seed, settings=SETTINGS, n_loci_values=N_LOCI, alpha=ALPHA, progress=True):
    """Power for every (setting, L). Returns one row dict per pair, grouped by L."""
    per_l = np.random.SeedSequence(seed).spawn(len(n_loci_values))
    rows = []
    for n_loci, l_seed in zip(n_loci_values, per_l):
        null_seed, *setting_seeds = l_seed.spawn(1 + len(settings))
        start = time.perf_counter()
        null = dataset_means(n, theta, None, n_loci, null_reps, np.random.default_rng(null_seed))
        lo, hi = cutoffs(null, alpha)
        for (label, b), s in zip(settings, setting_seeds):
            test = dataset_means(n, theta, b, n_loci, reps, np.random.default_rng(s))
            rates = rejection_rates(test, lo, hi)
            finite = test[~np.isnan(test)]
            rows.append({
                "setting": label, "t_end": b.t_end, "duration": b.duration, "lam": b.lam,
                "n_loci": n_loci, "reps": reps, "null_reps": null_reps, "lo": lo, "hi": hi,
                **rates,
                "se_power": math.sqrt(rates["power"] * (1 - rates["power"]) / reps),
                "mean_of_means": float(finite.mean()) if len(finite) else math.nan,
                "frac_nan": float(np.mean(np.isnan(test))),
                "null_frac_nan": float(np.mean(np.isnan(null))),
            })
        if progress:
            print(f"L = {n_loci}: {time.perf_counter() - start:.1f} s", flush=True)
    return rows


CSV_FIELDS = ["n", "theta", "seed", "alpha", "setting", "t_end", "duration", "lam", "n_loci", "reps", "null_reps",
              "lo", "hi", "frac_low", "frac_high", "power", "se_power", "mean_of_means", "frac_nan", "null_frac_nan"]


def write_csv(rows, path, n, theta, seed, alpha=ALPHA):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({"n": n, "theta": theta, "seed": seed, "alpha": alpha, **row})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--theta", type=float, default=10.0)
    parser.add_argument("--reps", type=int, default=2000, help="datasets per setting and L")
    parser.add_argument("--null-reps", type=int, default=5000, help="null datasets per L (shared by all settings)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    runs = sum(N_LOCI) * (len(SETTINGS) * args.reps + args.null_reps)
    print(f"{len(SETTINGS)} settings x L {N_LOCI}, {args.reps} datasets each, null {args.null_reps}, "
          f"seed {args.seed}: {runs:,} locus runs (about {runs * 0.057e-3 / 60:.0f} min)")
    start = time.perf_counter()
    rows = run_grid(args.n, args.theta, args.reps, args.null_reps, args.seed)
    elapsed = time.perf_counter() - start
    write_csv(rows, args.out, args.n, args.theta, args.seed)
    print(f"done in {elapsed / 60:.1f} min ({1e3 * elapsed / runs:.4f} ms per run); wrote {args.out}")
    calib = [r for r in rows if r["setting"] == "no effect"]
    print("no-effect power by L:", ", ".join(f"{r['n_loci']}: {r['power']:.3f}" for r in calib))


if __name__ == "__main__":
    main()
