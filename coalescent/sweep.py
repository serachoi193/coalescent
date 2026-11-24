"""Parameter sweep: how bottleneck timing, duration and severity change Tajima's D and the SFS.

For each setting (t_end, duration, lam) on the grid, simulate `reps` replicates at fixed
n and theta and record:
    mean and SE of Tajima's D (runs with S = 0 dropped, since D is NaN there),
    the fraction of runs with S = 0,
    the mean SFS and its SE per class (all runs; a run with S = 0 contributes all zeros),
    z = (mean D - baseline mean D) / sqrt(SE^2 + SE_baseline^2).

The baseline is constant size at the same n and theta (mean D is about -0.07, not 0, and
shifts with theta). It gets more replicates (5 x reps by default) because every setting is
compared to it, so a chance error in the baseline would shift every z the same way.

Each setting gets its own random stream from one SeedSequence, so the runs are independent
across settings and results do not depend on the order the grid is run in.

Grids (--grid; each has its own default seed and output file):
    main       the proposal grid, 120 settings (seed 2026, results/sweep.csv)
    replicate  9 borderline settings from the main run, rerun with a new seed to check
               they hold up (seed 2027, results/sweep_replicate.csv)
    fine       finer t_end and lam around where D changes sign, 264 settings
               (seed 2028, results/sweep_fine.csv)
Each grid run has its own baseline from its own seed, so the three files are independent.

Usage:
    .venv/bin/python -m coalescent.sweep --reps 100 --out results/sweep_pilot.csv   # pilot
    .venv/bin/python -m coalescent.sweep                                            # main
    .venv/bin/python -m coalescent.sweep --grid replicate
    .venv/bin/python -m coalescent.sweep --grid fine

Every CSV row records the grid, n, theta, seed and reps, so the file says how it was made.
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


# Fine grid: recent bottlenecks, where D changes sign in the main run
T_ENDS_FINE = [0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25]
LAMS_FINE = [2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 70.0, 100.0]

# Borderline settings from the main run (seed 2026): |mean D| < 0.03 (D near its sign change)
# or mean D above baseline with 3 < z < 10. (t_end, duration, lam)
REPLICATE_SETTINGS = [
    (0.01, 0.01, 2.0),
    (0.05, 0.01, 5.0),
    (0.05, 0.05, 2.0),
    (0.1, 0.01, 5.0),
    (0.1, 0.01, 10.0),
    (0.1, 0.05, 2.0),
    (0.1, 0.05, 5.0),
    (0.1, 0.1, 2.0),
    (10.0, 0.1, 50.0),  # probably chance (t_end 10 pooled z = 1.72); the replicate will tell
]

GRID_DEFAULTS = {  # grid name: (default seed, default output)
    "main": (2026, "results/sweep.csv"),
    "replicate": (2027, "results/sweep_replicate.csv"),
    "fine": (2028, "results/sweep_fine.csv"),
}


def _product(t_ends, durations, lams):
    return [
        Bottleneck(t_end=t_end, duration=d, lam=lam)
        for t_end, d, lam in itertools.product(t_ends, durations, lams)
    ]


def grid(name="main"):
    """Bottleneck settings for a grid: main 8 x 3 x 5 = 120, fine 8 x 3 x 11 = 264, replicate 9."""
    if name == "main":
        return _product(T_ENDS, DURATIONS, LAMS)
    if name == "fine":
        return _product(T_ENDS_FINE, DURATIONS, LAMS_FINE)
    if name == "replicate":
        return [Bottleneck(*setting) for setting in REPLICATE_SETTINGS]
    raise ValueError(f"unknown grid {name!r}; choose from {sorted(GRID_DEFAULTS)}")


def run_setting(n, theta, bottleneck, reps, rng, return_d=False):
    """Simulate `reps` replicates and summarise D, S = 0 and the SFS (one dict).

    return_d=True also returns the per-run D values (S = 0 runs dropped) under "d", for
    the web page's histogram. Off by default: write_csv rejects unknown keys.
    """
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
    summary = {
        "reps": reps,
        "n_valid_d": n_valid,
        "frac_s0": float(np.mean(s == 0)),
        "mean_d": float(d_valid.mean()) if n_valid > 0 else math.nan,
        "se_d": float(d_valid.std(ddof=1) / math.sqrt(n_valid)) if n_valid > 1 else math.nan,
        "mean_s": float(s.mean()),
        "sfs": sfs.mean(axis=0),
        "se_sfs": sfs.std(axis=0, ddof=1) / math.sqrt(reps),  # SE of each class mean, over runs
    }
    if return_d:
        summary["d"] = d_valid
    return summary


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
        if progress and (i % 30 == 0 or i == len(bottlenecks)):
            print(f"  {i}/{len(bottlenecks)} settings, {time.perf_counter() - start:.1f} s")
    return rows


def write_csv(rows, path, n, theta, seed, grid_name="main"):
    """One row per setting; the mean SFS is spread over columns sfs_1 .. sfs_{n-1}."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["grid", "n", "theta", "seed", "setting", "t_end", "duration", "lam", "lam_d", "reps", "n_valid_d", "frac_s0",
              "mean_s", "mean_d", "se_d", "z_vs_baseline"] + [f"sfs_{i}" for i in range(1, n)] + [f"se_sfs_{i}" for i in range(1, n)]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {"grid": grid_name, "n": n, "theta": theta, "seed": seed}
            out.update({k: v for k, v in row.items() if k not in ("sfs", "se_sfs")})
            out.update({f"sfs_{i}": x for i, x in enumerate(row["sfs"], start=1)})
            out.update({f"se_sfs_{i}": x for i, x in enumerate(row["se_sfs"], start=1)})
            writer.writerow(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--theta", type=float, default=10.0)
    parser.add_argument("--reps", type=int, default=10_000, help="replicates per bottleneck setting")
    parser.add_argument("--baseline-reps", type=int, default=None, help="default: 5 x reps")
    parser.add_argument("--grid", choices=sorted(GRID_DEFAULTS), default="main")
    parser.add_argument("--seed", type=int, default=None, help="default depends on --grid")
    parser.add_argument("--out", default=None, help="default depends on --grid")
    args = parser.parse_args()
    baseline_reps = args.baseline_reps or 5 * args.reps
    default_seed, default_out = GRID_DEFAULTS[args.grid]
    seed = default_seed if args.seed is None else args.seed
    out = default_out if args.out is None else args.out

    bottlenecks = grid(args.grid)
    n_settings = len(bottlenecks)
    print(f"grid {args.grid}: n = {args.n}, theta = {args.theta}, {n_settings} settings x {args.reps} reps, "
          f"baseline {baseline_reps} reps, seed {seed}")
    start = time.perf_counter()
    rows = run_sweep(args.n, args.theta, args.reps, baseline_reps, seed, bottlenecks)
    elapsed = time.perf_counter() - start
    write_csv(rows, out, args.n, args.theta, seed, args.grid)

    total_runs = n_settings * args.reps + baseline_reps
    print(f"done: {total_runs} runs in {elapsed:.1f} s ({1e3 * elapsed / total_runs:.2f} ms per run)")
    print(f"wrote {out}")
    base = rows[0]
    print(f"baseline mean D {base['mean_d']:.3f} (SE {base['se_d']:.3f})")
    flagged = [r for r in rows[1:] if abs(r["z_vs_baseline"]) > 3]
    print(f"{len(flagged)} of {n_settings} settings with |z| > 3")


if __name__ == "__main__":
    main()
