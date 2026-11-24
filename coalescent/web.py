"""What the web page calls: one bottleneck setting vs a constant-size baseline.

The page passes the raw input values (JS numbers, NaN if a box is empty) to `compare`.
Bad inputs raise ValueError; `compare_or_error` turns that into {"error": message} so the
page can show the message instead of a traceback.

Uses only numpy and the standard library (and sweep.py, which does too), so it runs in
Pyodide. Do not import reference.py here (it needs msprime).
"""

import math
import time

import numpy as np

from coalescent.simulator import Bottleneck
from coalescent.sweep import run_setting, z_vs_baseline

MAX_REPS = 5000
MAX_N = 100  # each run is O(n^2); keeps the page responsive
HIST_BINS = 30


def _whole_number(name, value, low, high):
    """Check an input that must be a whole number in [low, high]; return it as int."""
    if not math.isfinite(value) or value != int(value):
        raise ValueError(f"{name} must be a whole number, got {value}")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}, got {int(value)}")
    return int(value)


def compare(n, theta, t_end, duration, lam, reps, seed):
    """Run `reps` bottleneck runs and `reps` constant-size runs; summarise D for both.

    Returns a dict:
        "bottleneck", "baseline": reps, n_valid_d, frac_s0, mean_d, se_d, mean_s, plus for the plots
            "hist" (density of D in each bin; integrates to 1, so groups with different numbers of
            valid runs compare), "sfs_ratio" (mean SFS / (theta/i), i = 1..n-1) and
            "sfs_ratio_2se" (2 SE of that ratio); all plain lists so the page gets JS arrays.
        "hist_edges": bin edges shared by both histograms (empty if no run has S > 0),
        "z": (mean D bottleneck - mean D baseline) / SE of the difference,
        "seconds": run time.
    """
    # n >= 4: D is NaN (0/0) for n = 2 and 3, so there would be nothing to compare.
    n = _whole_number("n", n, 4, MAX_N)
    reps = _whole_number("reps", reps, 2, MAX_REPS)  # SE needs at least 2 runs
    seed = _whole_number("seed", seed, 0, 2**32 - 1)
    if not (math.isfinite(theta) and theta >= 0):
        raise ValueError(f"theta must be >= 0, got {theta}")
    bottleneck = Bottleneck(t_end, duration, lam)  # raises ValueError on bad values

    start = time.perf_counter()
    # Independent streams, as in sweep.py: stream 0 baseline, stream 1 bottleneck.
    base_stream, bott_stream = np.random.SeedSequence(seed).spawn(2)
    base = run_setting(n, theta, None, reps, np.random.default_rng(base_stream), return_d=True)
    bott = run_setting(n, theta, bottleneck, reps, np.random.default_rng(bott_stream), return_d=True)

    # One set of bins for both groups, so the bars line up.
    all_d = np.concatenate([base["d"], bott["d"]])
    edges = np.histogram_bin_edges(all_d, bins=HIST_BINS) if len(all_d) > 0 else np.array([])

    # Expected SFS at constant size is theta / i, so the ratio is 1 for every class there.
    # theta = 0: no mutations, ratio undefined (NaN).
    expected = theta / np.arange(1, n) if theta > 0 else np.full(n - 1, np.nan)

    def keep(summary):
        out = {k: summary[k] for k in ("reps", "n_valid_d", "frac_s0", "mean_d", "se_d", "mean_s")}
        out["hist"] = np.histogram(summary["d"], bins=edges, density=True)[0].tolist() if len(summary["d"]) > 0 \
            else [0.0] * (len(edges) - 1 if len(edges) else 0)
        out["sfs_ratio"] = (summary["sfs"] / expected).tolist()
        out["sfs_ratio_2se"] = (2 * summary["se_sfs"] / expected).tolist()
        return out

    return {
        "bottleneck": keep(bott),
        "baseline": keep(base),
        "hist_edges": edges.tolist(),
        "z": z_vs_baseline(bott["mean_d"], bott["se_d"], base["mean_d"], base["se_d"]),
        "seconds": time.perf_counter() - start,
    }


def compare_or_error(*args):
    """compare(...), but a ValueError comes back as {"error": message} for the page."""
    try:
        return compare(*args)
    except ValueError as err:
        return {"error": str(err)}
