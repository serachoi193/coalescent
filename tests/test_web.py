"""Tests for coalescent/web.py, the function the web page calls."""

import math
import subprocess
import sys

import numpy as np
import pytest

from coalescent.simulator import Bottleneck
from coalescent.sweep import run_setting
from coalescent.web import MAX_REPS, compare, compare_or_error

GOOD = dict(n=10, theta=10.0, t_end=0.1, duration=0.05, lam=10.0, reps=200, seed=2026)


def call(**changes):
    args = {**GOOD, **changes}
    return compare_or_error(*args.values())


def test_format_and_ranges():
    out = call()
    assert set(out) == {"bottleneck", "baseline", "hist_edges", "z", "seconds"}
    assert len(out["hist_edges"]) == 31
    for side in ("bottleneck", "baseline"):
        s = out[side]
        assert len(s["hist"]) == 30 and len(s["sfs_ratio"]) == len(s["sfs_ratio_2se"]) == 9
        assert all(isinstance(v, list) for v in (s["hist"], s["sfs_ratio"], s["sfs_ratio_2se"]))
        assert s["reps"] == 200
        assert 0 <= s["frac_s0"] <= 1
        assert s["n_valid_d"] == round(200 * (1 - s["frac_s0"]))  # n >= 4: D NaN only when S = 0
        assert s["se_d"] > 0


def test_z_is_difference_over_combined_se():
    out = call()
    b, c = out["bottleneck"], out["baseline"]
    assert out["z"] == pytest.approx((b["mean_d"] - c["mean_d"]) / math.sqrt(b["se_d"] ** 2 + c["se_d"] ** 2))


def test_same_numbers_as_run_setting_with_spawned_streams():
    """compare is only a wrapper: stream 0 = baseline, stream 1 = bottleneck."""
    out = call()
    base_stream, bott_stream = np.random.SeedSequence(2026).spawn(2)
    base = run_setting(10, 10.0, None, 200, np.random.default_rng(base_stream))
    bott = run_setting(10, 10.0, Bottleneck(0.1, 0.05, 10.0), 200, np.random.default_rng(bott_stream))
    assert out["baseline"]["mean_d"] == base["mean_d"]
    assert out["bottleneck"]["mean_d"] == bott["mean_d"]
    expected = 10.0 / np.arange(1, 10)
    assert out["bottleneck"]["sfs_ratio"] == pytest.approx(bott["sfs"] / expected, rel=1e-12)
    assert out["baseline"]["sfs_ratio_2se"] == pytest.approx(2 * base["se_sfs"] / expected, rel=1e-12)


def test_histograms_share_bins_cover_all_d_and_integrate_to_1():
    out = call()
    edges = np.array(out["hist_edges"])
    base_stream, bott_stream = np.random.SeedSequence(2026).spawn(2)
    d_base = run_setting(10, 10.0, None, 200, np.random.default_rng(base_stream), return_d=True)["d"]
    d_bott = run_setting(10, 10.0, Bottleneck(0.1, 0.05, 10.0), 200, np.random.default_rng(bott_stream), return_d=True)["d"]
    assert edges[0] == min(d_base.min(), d_bott.min()) and edges[-1] == max(d_base.max(), d_bott.max())
    for side, d in (("baseline", d_base), ("bottleneck", d_bott)):
        hist = np.array(out[side]["hist"])
        assert np.sum(hist * np.diff(edges)) == pytest.approx(1.0)
        # density x width x (number of runs) = run counts per bin
        assert np.allclose(hist * np.diff(edges) * len(d), np.histogram(d, bins=edges)[0])


def test_baseline_sfs_ratio_is_1():
    """Constant size: E[SFS_i] = theta / i, so every ratio should be 1 within its SE (|z| < 4, 9 classes)."""
    out = call(reps=5000)
    ratio = np.array(out["baseline"]["sfs_ratio"])
    se = np.array(out["baseline"]["sfs_ratio_2se"]) / 2
    assert np.all(np.abs(ratio - 1) / se < 4)


def test_recent_bottleneck_cuts_singletons():
    """(0.01, 0.01, 50): singletons about 0.30 of theta/i in the sweep (shortage of rare variants)."""
    ratio = call(t_end=0.01, duration=0.01, lam=50.0, reps=1000)["bottleneck"]["sfs_ratio"]
    assert 0.2 < ratio[0] < 0.4
    assert ratio[0] < ratio[-1]


def test_reproducible_and_seed_matters():
    a, b, c = call(), call(), call(seed=2027)
    assert a["bottleneck"] == b["bottleneck"] and a["baseline"] == b["baseline"]
    assert a["bottleneck"]["mean_d"] != c["bottleneck"]["mean_d"]


def test_whole_number_floats_accepted():
    """JS sends every number as a double; 10.0 must work like 10."""
    assert "error" not in call(n=10.0, reps=200.0, seed=2026.0)


def test_severe_bottleneck_detected():
    """(0.1, 0.05, 100) gave D = -1.22 in the sweep; 500 runs each is plenty."""
    out = call(lam=100.0, reps=500)
    assert out["bottleneck"]["mean_d"] < -0.8
    assert out["z"] < -10


def test_theta_zero_gives_nan_not_crash():
    out = call(theta=0.0, reps=20)
    assert out["bottleneck"]["frac_s0"] == 1 and out["bottleneck"]["n_valid_d"] == 0
    assert math.isnan(out["bottleneck"]["mean_d"]) and math.isnan(out["z"])
    assert out["hist_edges"] == [] and out["bottleneck"]["hist"] == []
    assert all(math.isnan(x) for x in out["bottleneck"]["sfs_ratio"])


@pytest.mark.parametrize("changes, words", [
    (dict(n=3), "n must be between 4"),
    (dict(n=10.5), "n must be a whole number"),
    (dict(n=math.nan), "n must be a whole number"),  # empty input box
    (dict(n=101), "n must be between"),
    (dict(reps=MAX_REPS + 1), "reps must be between 2 and 5000"),
    (dict(reps=1), "reps must be between"),
    (dict(seed=-1), "seed must be between"),
    (dict(theta=-1.0), "theta must be >= 0"),
    (dict(theta=math.nan), "theta must be >= 0"),
    (dict(lam=0.0), "lam must be > 0"),
    (dict(t_end=-0.1), "t_end must be >= 0"),
    (dict(duration=math.nan), "duration must be finite"),
    (dict(lam=math.inf), "lam must be finite"),
])
def test_bad_inputs_come_back_as_messages(changes, words):
    out = call(**changes)
    assert set(out) == {"error"}
    assert words in out["error"]


def test_compare_itself_raises():
    with pytest.raises(ValueError):
        compare(**{**GOOD, "lam": -1.0})


def test_web_does_not_import_msprime():
    """The page only loads numpy; importing msprime (via reference.py) would break it."""
    code = "import sys, coalescent.web; assert 'msprime' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
