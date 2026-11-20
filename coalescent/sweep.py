"""Parameter sweep: how bottleneck timing, duration and severity change Tajima's D and the SFS.

For each setting (t_end, duration, lam) on the grid, simulate `reps` replicates at fixed
n and theta and record:
    mean and SE of Tajima's D (runs with S = 0 dropped, since D is NaN there),
    the fraction of runs with S = 0,
    the mean SFS (all runs; a run with S = 0 contributes all zeros),
    z = (mean D - baseline mean D) / sqrt(SE^2 + SE_baseline^2).

The baseline is constant size at the same n and theta (mean D is about -0.07, not 0, and
shifts with theta). It gets more replicates (5 x reps by default) because every setting is
compared to it, so a chance error in the baseline would shift every z the same way.

Each setting gets its own random stream from one SeedSequence, so the runs are independent
across settings and results do not depend on the order the grid is run in.

Usage:
    .venv/bin/python -m coalescent.sweep --reps 100 --out results/sweep_pilot.csv   # pilot
    .venv/bin/python -m coalescent.sweep                                            # full

Every CSV row records n, theta, seed and reps, so the file says how it was made.
"""

import argparse
import csv
import itertools
import math
import time
from pathlib import Path

import numpy as np

from coalescent.simulator import Bottleneck, simulate
from coalescent.stats import segregating_sites, site_frequency_spectrum, tajimas_d

# Grid from the proposal: timing, severity, duration
T_ENDS = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 10.0]  # 10: should match baseline (sanity check)
LAMS = [2.0, 5.0, 10.0, 50.0, 100.0]
DURATIONS = [0.01, 0.05, 0.1]


def grid():
    """All (t_end, duration, lam) settings: 8 x 3 x 5 = 120 bottlenecks."""
    return [
        Bottleneck(t_end=t_end, duration=d, lam=lam)
        for t_end, d, lam in itertools.product(T_ENDS, DURATIONS, LAMS)
    ]


def run_setting(n, theta, bottleneck, reps, rng):
    """Simulate `reps` replicates and summarise D, S = 0 and the SFS (one dict)."""
    d = np.empty(reps)
    s = np.empty(reps, dtype=int)
    sfs = np.empty((reps, n - 1))
    for r in range(reps):
        matrix = simulate(n, theta, bottleneck, rng)
        d[r] = tajimas_d(matrix)
        s[r] = segregating_sites(matrix)
        sfs[r] = site_frequency_spectrum(matrix)

    d_valid = d[~np.isnan(d)]
    n_valid = len(d_valid)
    return {
        "reps": reps,
        "n_valid_d": n_valid,
        "frac_s0": float(np.mean(s == 0)),
        "mean_d": float(d_valid.mean()) if n_valid > 0 else math.nan,
        "se_d": float(d_valid.std(ddof=1) / math.sqrt(n_valid)) if n_valid > 1 else math.nan,
        "mean_s": float(s.mean()),
        "sfs": sfs.mean(axis=0),
    }


def z_vs_baseline(mean, se, base_mean, base_se):
    """Two-sample z for independent runs: the variances add, so SE_diff = sqrt(se^2 + base_se^2)."""
    return (mean - base_mean) / math.sqrt(se**2 + base_se**2)


def run_sweep(n, theta, reps, baseline_reps, seed, bottlenecks=None, progress=True):
    """Baseline first, then every bottleneck. Returns a list of row dicts (baseline is row 0)."""
    bottlenecks = grid() if bottlenecks is None else bottlenecks
    streams = np.random.SeedSequence(seed).spawn(len(bottlenecks) + 1)

    base = run_setting(n, theta, None, baseline_reps, np.random.default_rng(streams[0]))
    rows = [{"setting": "baseline", "t_end": "", "duration": "", "lam": "", "lam_d": "",
             **base, "z_vs_baseline": ""}]

    start = time.perf_counter()
    for i, (b, stream) in enumerate(zip(bottlenecks, streams[1:]), start=1):
        result = run_setting(n, theta, b, reps, np.random.default_rng(stream))
        z = z_vs_baseline(result["mean_d"], result["se_d"], base["mean_d"], base["se_d"])
        rows.append({"setting": "bottleneck", "t_end": b.t_end, "duration": b.duration,
                     "lam": b.lam, "lam_d": b.lam * b.duration, **result, "z_vs_baseline": z})
        if progress and (i % 15 == 0 or i == len(bottlenecks)):
            print(f"  {i}/{len(bottlenecks)} settings, {time.perf_counter() - start:.1f} s")
    return rows


def write_csv(rows, path, n, theta, seed):
    """One row per setting; the mean SFS is spread over columns sfs_1 .. sfs_{n-1}."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["n", "theta", "seed", "setting", "t_end", "duration", "lam", "lam_d", "reps", "n_valid_d", "frac_s0",
              "mean_s", "mean_d", "se_d", "z_vs_baseline"] + [f"sfs_{i}" for i in range(1, n)]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {"n": n, "theta": theta, "seed": seed}
            out.update({k: v for k, v in row.items() if k != "sfs"})
            out.update({f"sfs_{i}": x for i, x in enumerate(row["sfs"], start=1)})
            writer.writerow(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--theta", type=float, default=10.0)
    parser.add_argument("--reps", type=int, default=10_000, help="replicates per bottleneck setting")
    parser.add_argument("--baseline-reps", type=int, default=None, help="default: 5 x reps")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", default="results/sweep.csv")
    args = parser.parse_args()
    baseline_reps = args.baseline_reps or 5 * args.reps

    n_settings = len(grid())
    print(f"n = {args.n}, theta = {args.theta}, {n_settings} settings x {args.reps} reps, "
          f"baseline {baseline_reps} reps, seed {args.seed}")
    start = time.perf_counter()
    rows = run_sweep(args.n, args.theta, args.reps, baseline_reps, args.seed)
    elapsed = time.perf_counter() - start
    write_csv(rows, args.out, args.n, args.theta, args.seed)

    total_runs = n_settings * args.reps + baseline_reps
    print(f"done: {total_runs} runs in {elapsed:.1f} s ({1e3 * elapsed / total_runs:.2f} ms per run)")
    print(f"wrote {args.out}")
    base = rows[0]
    print(f"baseline mean D {base['mean_d']:.3f} (SE {base['se_d']:.3f})")
    flagged = [r for r in rows[1:] if abs(r["z_vs_baseline"]) > 3]
    print(f"{len(flagged)} of {n_settings} settings with |z| > 3")


if __name__ == "__main__":
    main()
