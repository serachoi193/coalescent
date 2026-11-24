"""Checks of the sweep machinery (coalescent/sweep.py), not of the sweep's results."""

import csv
import math

import numpy as np
import pytest

from coalescent.simulator import Bottleneck
from coalescent.sweep import grid, run_setting, run_sweep, write_csv, z_vs_baseline


def test_grid_is_the_proposal_grid():
    bottlenecks = grid()
    assert len(bottlenecks) == 8 * 3 * 5
    assert len({(b.t_end, b.duration, b.lam) for b in bottlenecks}) == 120


def test_fine_grid_size_and_replicate_settings_come_from_main_grid():
    fine = grid("fine")
    assert len({(b.t_end, b.duration, b.lam) for b in fine}) == len(fine) == 8 * 3 * 11
    main = {(b.t_end, b.duration, b.lam) for b in grid("main")}
    replicate = [(b.t_end, b.duration, b.lam) for b in grid("replicate")]
    assert len(replicate) == len(set(replicate)) == 9
    assert set(replicate) <= main


def test_unknown_grid_raises():
    with pytest.raises(ValueError, match="unknown grid"):
        grid("coarse")


def test_z_vs_baseline_hand_example():
    """Quiz example: (-0.20 - -0.07) / sqrt(0.02^2 + 0.009^2) = -0.13 / 0.02193 = -5.93."""
    assert z_vs_baseline(-0.20, 0.02, -0.07, 0.009) == pytest.approx(-5.928, abs=1e-3)


def test_run_setting_format():
    result = run_setting(10, 10.0, Bottleneck(0.1, 0.05, 10.0), 50, np.random.default_rng(0))
    assert result["reps"] == 50
    assert result["sfs"].shape == (9,)
    assert 0 <= result["frac_s0"] <= 1
    assert result["n_valid_d"] == round(50 * (1 - result["frac_s0"]))  # n >= 4: D is NaN only when S = 0


def test_theta_0_gives_all_s0_and_nan_d():
    result = run_setting(10, 0.0, None, 20, np.random.default_rng(0))
    assert result["frac_s0"] == 1.0
    assert result["n_valid_d"] == 0
    assert math.isnan(result["mean_d"])
    assert np.all(result["sfs"] == 0)


def test_sweep_is_reproducible_and_streams_differ():
    bottlenecks = [Bottleneck(0.1, 0.05, 10.0), Bottleneck(0.1, 0.05, 10.0)]
    a = run_sweep(10, 10.0, 30, 30, seed=1, bottlenecks=bottlenecks, progress=False)
    b = run_sweep(10, 10.0, 30, 30, seed=1, bottlenecks=bottlenecks, progress=False)
    assert [r["mean_d"] for r in a] == [r["mean_d"] for r in b]  # same seed, same results
    assert a[1]["mean_d"] != a[2]["mean_d"]  # same setting, different stream: independent runs


def test_csv_records_how_it_was_made(tmp_path):
    rows = run_sweep(10, 10.0, 20, 20, seed=7, bottlenecks=[Bottleneck(0.1, 0.05, 10.0)], progress=False)
    path = tmp_path / "sweep.csv"
    write_csv(rows, path, 10, 10.0, 7, "replicate")
    written = list(csv.DictReader(open(path)))
    assert [r["setting"] for r in written] == ["baseline", "bottleneck"]
    for r in written:
        assert (r["grid"], r["n"], r["theta"], r["seed"], r["reps"]) == ("replicate", "10", "10.0", "7", "20")
    assert float(written[1]["lam_d"]) == pytest.approx(0.5)
    assert len([k for k in written[0] if k.startswith("sfs_")]) == 9
    assert len([k for k in written[0] if k.startswith("se_sfs_")]) == 9


def test_se_sfs_is_sd_over_runs_divided_by_sqrt_reps():
    """se_sfs must match the SFS of the same runs recomputed by hand (same seed)."""
    from coalescent.simulator import simulate
    from coalescent.stats import site_frequency_spectrum

    b, reps = Bottleneck(0.1, 0.05, 10.0), 200
    result = run_setting(10, 10.0, b, reps, np.random.default_rng(3))
    rng = np.random.default_rng(3)
    sfs = np.array([site_frequency_spectrum(simulate(10, 10.0, b, rng)) for _ in range(reps)])
    np.testing.assert_allclose(result["sfs"], sfs.mean(axis=0))
    np.testing.assert_allclose(result["se_sfs"], sfs.std(axis=0, ddof=1) / np.sqrt(reps))


def test_run_setting_return_d():
    """Default has no "d" (write_csv rejects unknown keys); return_d=True gives the valid D values."""
    plain = run_setting(10, 10.0, None, 50, np.random.default_rng(0))
    with_d = run_setting(10, 10.0, None, 50, np.random.default_rng(0), return_d=True)
    assert "d" not in plain
    assert len(with_d["d"]) == with_d["n_valid_d"]
    assert not np.isnan(with_d["d"]).any()
    assert with_d["d"].mean() == pytest.approx(plain["mean_d"])
