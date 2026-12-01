"""Checks of the detection-power machinery (coalescent/power.py)."""

import math

import numpy as np
import pytest

from coalescent.power import cutoffs, mean_over_loci, power_one, rejection_rates
from coalescent.simulator import Bottleneck

NO_EFFECT = Bottleneck(0.1, 0.0, 1.0)  # lam = 1, d = 0: the constant-size model


def test_mean_over_loci_hand_example():
    """Rows: (1, NaN, 3) -> 2; all NaN -> NaN; (-0.5, 0.5, 0) -> 0."""
    d = np.array([[1.0, np.nan, 3.0], [np.nan, np.nan, np.nan], [-0.5, 0.5, 0.0]])
    means = mean_over_loci(d)
    assert means[0] == 2.0
    assert math.isnan(means[1])
    assert means[2] == 0.0


def test_cutoffs_and_rejection_hand_example():
    """Null 0, 1, ..., 100: quantiles 2.5 and 97.5. Tested values -1 (low), 50, 99 (high), NaN."""
    lo, hi = cutoffs(np.arange(101.0))
    assert (lo, hi) == (2.5, 97.5)
    rates = rejection_rates(np.array([-1.0, 50.0, 99.0, np.nan]), lo, hi)
    assert rates == {"frac_low": 0.25, "frac_high": 0.25, "power": 0.5}


def test_cutoffs_ignore_nan_null_datasets():
    assert cutoffs(np.array([np.nan, *np.arange(101.0)])) == (2.5, 97.5)


def test_calibration_no_effect_rejects_about_alpha_in_each_tail():
    """lam = 1, d = 0 is the null model, so each tail should reject about 2.5%.

    SE of a tail fraction p: sqrt(p(1-p)(1/R + 1/R_null)); the 1/R_null term is the noise
    in the estimated cutoff. Checking each tail separately also catches a one-sided cutoff
    (5% in one tail, 0% in the other), which a check on the total alone would pass.
    """
    reps, null_reps = 2000, 2000
    out = power_one(10, 10.0, NO_EFFECT, n_loci=10, n_datasets=reps, null_datasets=null_reps, seed=2026)
    for key, p in [("frac_low", 0.025), ("frac_high", 0.025), ("power", 0.05)]:
        se = math.sqrt(p * (1 - p) * (1 / reps + 1 / null_reps))
        z = (out[key] - p) / se
        assert abs(z) < 4, f"{key} = {out[key]:.4f}, z = {z:.2f}"


def test_severe_bottleneck_has_high_power():
    """(0.1, 0.05, 100): D about -1.2 vs -0.08, SD about 0.9 per locus, so 10 loci detect it."""
    out = power_one(10, 10.0, Bottleneck(0.1, 0.05, 100.0), n_loci=10, n_datasets=200, null_datasets=500, seed=1)
    assert out["power"] > 0.95
    assert out["frac_low"] == out["power"]  # all rejections in the low tail


def test_power_one_is_reproducible():
    args = (10, 10.0, Bottleneck(0.01, 0.01, 50.0), 5, 50, 100, 7)
    assert power_one(*args) == power_one(*args)


def test_settings_and_loci_grid():
    from coalescent.power import N_LOCI, SETTINGS
    assert N_LOCI == sorted(set(N_LOCI))
    labels = [label for label, _ in SETTINGS]
    assert len(labels) == len(set(labels)) == 8
    assert ("no effect", NO_EFFECT) in SETTINGS


def test_run_grid_format_reproducible_and_csv(tmp_path):
    from coalescent.power import CSV_FIELDS, run_grid, write_csv
    settings = [("no effect", NO_EFFECT), ("severe", Bottleneck(0.1, 0.05, 100.0))]
    kwargs = dict(settings=settings, n_loci_values=[1, 3], progress=False)
    rows = run_grid(10, 10.0, 20, 40, 5, **kwargs)
    assert rows == run_grid(10, 10.0, 20, 40, 5, **kwargs)
    assert [(r["n_loci"], r["setting"]) for r in rows] == [(1, "no effect"), (1, "severe"), (3, "no effect"), (3, "severe")]
    assert rows[0]["lo"] == rows[1]["lo"] and rows[0]["hi"] == rows[1]["hi"]  # one null per L, shared
    for r in rows:
        assert r["power"] == r["frac_low"] + r["frac_high"]
    path = tmp_path / "power.csv"
    write_csv(rows, path, 10, 10.0, 5)
    import csv
    written = list(csv.DictReader(open(path)))
    assert list(written[0]) == CSV_FIELDS and len(written) == 4
    assert written[0]["seed"] == "5" and written[0]["setting"] == "no effect"


def test_saved_power_csv_matches_what_the_detect_tab_reads():
    """web/index.html (Detect tab) reads results/power.csv: its setting labels and columns must match.

    Guards the page against a rerun of coalescent.power with renamed settings or columns.
    """
    import csv
    import re
    from pathlib import Path

    from coalescent.power import N_LOCI, SETTINGS
    rows = list(csv.DictReader(open(Path("results/power.csv"))))
    used = {"setting", "t_end", "duration", "lam", "n_loci", "power", "se_power", "frac_low", "frac_high"}
    assert used <= set(rows[0])
    assert len(rows) == len(SETTINGS) * len(N_LOCI)
    csv_labels = list(dict.fromkeys(r["setting"] for r in rows))
    page = Path("web/index.html").read_text()
    page_labels = re.findall(r'\["([a-z ]+)", "(?:Lower D|Raise D|Controls)"', page)
    assert sorted(page_labels) == sorted(csv_labels) == sorted(label for label, _ in SETTINGS)
    for r in rows:
        p, se = float(r["power"]), float(r["se_power"])
        assert 0 <= p <= 1 and abs(p - float(r["frac_low"]) - float(r["frac_high"])) < 1e-12
        assert abs(se - (p * (1 - p) / int(r["reps"])) ** 0.5) < 1e-12
