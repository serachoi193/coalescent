"""Figures from the saved sweep results (results/*.csv) -> figures/.

    .venv/bin/python -m coalescent.figures

Makes, for the main grid (results/sweep.csv) and the fine grid (results/sweep_fine.csv):
    heatmap_<grid>.png     mean D over t_end x lam, one panel per duration. Diverging colors
                           centred at that file's baseline mean D, with the same distance on
                           both sides (so color strength is comparable above and below).
                           * marks |z| > 3 against the baseline.
    d_vs_lamd_<grid>.png   mean D (+/- 2 SE) against lam x duration, colored by t_end,
                           marker shape by duration, lines join settings with the same
                           t_end and duration.
and from the main grid only:
    sfs_ratio.png          mean SFS / (theta / i) +/- 2 SE (over runs) for four settings (near baseline, most
                           positive D, most negative D, t_end = 10), with the baseline's
                           ratio for reference. A ratio of 1 = constant-size expectation.
and from the power run (results/power.csv, coalescent/power.py), if present:
    power_vs_loci.png      power (+/- 2 SE) against the number of loci L (log x), one line
                           per setting; left panel settings that lower D, right that raise D,
                           no-effect and ancient controls in gray on both; dashed line = alpha.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

RESULTS = Path("results")
FIGURES = Path("figures")

# Colors (reference palette from the dataviz skill): diverging blue <-> red with a gray middle
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SURFACE = "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list(
    "d_shift", ["#104281", "#3987e5", "#f0efec", "#e34948", "#8c1d1d"]
)
# Sequential blue steps, light -> dark, for ordered t_end values
BLUES = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#184f95", "#0d366b"]
MARKERS = {0.01: "o", 0.05: "s", 0.1: "^"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8,
})


def load(path):
    """Return (baseline row, list of bottleneck rows) with numeric fields as floats."""
    rows = list(csv.DictReader(open(path)))
    numeric = lambda r: {k: (float(v) if v not in ("", None) and k not in ("grid", "setting") else v)
                         for k, v in r.items()}
    rows = [numeric(r) for r in rows]
    return rows[0], rows[1:]


def fmt_num(x):
    return f"{x:g}"


def heatmap(base, rows, title, out):
    t_ends = sorted({r["t_end"] for r in rows})
    lams = sorted({r["lam"] for r in rows})
    durations = sorted({r["duration"] for r in rows})
    b = base["mean_d"]
    half = max(abs(r["mean_d"] - b) for r in rows)
    norm = Normalize(vmin=b - half, vmax=b + half)
    cell = {(r["t_end"], r["duration"], r["lam"]): r for r in rows}
    small = len(lams) > 6  # fine grid: smaller cell text

    fig, axes = plt.subplots(1, len(durations), figsize=(4.2 * len(durations) + (1.5 if small else 0.6), 0.42 * len(t_ends) + 1.9),
                             sharey=True, constrained_layout=True)
    for ax, d in zip(axes, durations):
        grid = np.array([[cell[(t, d, lam)]["mean_d"] for lam in lams] for t in t_ends])
        im = ax.imshow(grid, cmap=DIVERGING, norm=norm, aspect="auto", origin="upper")
        for i, t in enumerate(t_ends):
            for j, lam in enumerate(lams):
                r = cell[(t, d, lam)]
                star = "*" if abs(r["z_vs_baseline"]) > 3 else ""
                shade = abs(r["mean_d"] - b) / half
                ax.text(j, i, f"{r['mean_d']:+.2f}{star}", ha="center", va="center",
                        fontsize=6 if small else 7.5, color="white" if shade > 0.55 else INK)
        # thin surface-colored gaps between cells
        ax.set_xticks(np.arange(len(lams) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(t_ends) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=1.5)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(which="major", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(range(len(lams)), [fmt_num(l) for l in lams])
        ax.set_yticks(range(len(t_ends)), [fmt_num(t) for t in t_ends])
        ax.set_xlabel("λ = N0 / N_b (severity)")
        ax.set_title(f"duration d = {fmt_num(d)}")
    axes[0].set_ylabel("t_end (time since bottleneck ended)")
    cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    cbar.set_label("mean Tajima's D")
    cbar.ax.axhline(b, color=INK, linewidth=1)
    ticks = [t for t in cbar.get_ticks() if b - half <= t <= b + half and abs(t - b) > 0.15 * half]
    cbar.set_ticks(sorted(ticks + [b]), labels=[f"baseline {t:.3f}" if t == b else f"{t:g}" for t in sorted(ticks + [b])])
    cbar.outline.set_visible(False)
    fig.suptitle(f"{title}: mean D (gray = constant-size baseline; red above, blue below; * |z| > 3)",
                 fontsize=11, color=INK)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def d_vs_lamd(base, rows, title, out):
    t_ends = sorted({r["t_end"] for r in rows})
    colors = dict(zip(t_ends, BLUES[-len(t_ends):] if len(t_ends) < len(BLUES) else BLUES))
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.grid(True, axis="y")
    ax.axhline(base["mean_d"], color=MUTED, linewidth=1.2, linestyle="--", zorder=1)
    ax.axhline(0, color=GRID, linewidth=1.2, zorder=0)
    for t in t_ends:
        for d, marker in MARKERS.items():
            g = sorted([r for r in rows if r["t_end"] == t and r["duration"] == d], key=lambda r: r["lam_d"])
            if not g:
                continue
            x = [r["lam_d"] for r in g]
            y = [r["mean_d"] for r in g]
            e = [2 * r["se_d"] for r in g]
            ax.plot(x, y, color=colors[t], linewidth=1, alpha=0.7, zorder=2)
            ax.errorbar(x, y, yerr=e, fmt=marker, color=colors[t], markersize=5, elinewidth=1,
                        markeredgecolor=SURFACE, markeredgewidth=0.8, capsize=0, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("λ × d (bottleneck strength in coalescent time)")
    ax.set_ylabel("mean Tajima's D  (± 2 SE)")
    ax.set_title(f"{title}: mean D against λ × d, colored by t_end", color=INK)
    xmax = max(r["lam_d"] for r in rows)
    ax.annotate(f"baseline {base['mean_d']:.3f}", (xmax, base["mean_d"]), xytext=(4, 4),
                textcoords="offset points", ha="right", va="bottom", fontsize=8, color=INK_2)
    t_handles = [Line2D([], [], color=colors[t], marker="o", linewidth=1, label=fmt_num(t)) for t in t_ends]
    d_handles = [Line2D([], [], color=INK_2, marker=m, linestyle="", label=fmt_num(d)) for d, m in MARKERS.items()]
    leg1 = ax.legend(handles=t_handles, title="t_end", loc="lower left", fontsize=8, title_fontsize=8, frameon=False,
                     ncol=2)
    ax.add_artist(leg1)
    ax.legend(handles=d_handles, title="duration d", loc="lower center", fontsize=8, title_fontsize=8, frameon=False)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def pick_sfs_settings(base, rows):
    """Four settings: near baseline, most positive D, most negative D, t_end = 10."""
    recent = [r for r in rows if r["t_end"] < 10]
    near = min(recent, key=lambda r: abs(r["z_vs_baseline"]))
    most_pos = max(rows, key=lambda r: r["mean_d"])
    most_neg = min(rows, key=lambda r: r["mean_d"])
    # strongest bottleneck at t_end = 10: if it has no effect, none there does
    ancient = max([r for r in rows if r["t_end"] == 10], key=lambda r: (r["lam_d"], r["lam"]))
    return [("near baseline", near), ("most positive D", most_pos),
            ("most negative D", most_neg), ("t_end = 10 (strongest)", ancient)]


def sfs_ratio(base, rows, theta, out):
    n = int(base["n"])
    i = np.arange(1, n)
    expected = theta / i
    base_ratio = np.array([base[f"sfs_{k}"] for k in i]) / expected
    base_err = 2 * np.array([base[f"se_sfs_{k}"] for k in i]) / expected
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True, constrained_layout=True)
    for ax, (label, r) in zip(axes.flat, pick_sfs_settings(base, rows)):
        ratio = np.array([r[f"sfs_{k}"] for k in i]) / expected
        err = 2 * np.array([r[f"se_sfs_{k}"] for k in i]) / expected  # +/- 2 SE over runs
        ax.grid(True, axis="y")
        ax.axhline(1, color=GRID, linewidth=1.2, zorder=0)
        ax.errorbar(i, base_ratio, yerr=base_err, color=MUTED, linewidth=1.5, linestyle="--", marker="o",
                    markersize=4, elinewidth=1.2, capsize=2.5, label="constant-size baseline", zorder=2)
        ax.errorbar(i, ratio, yerr=err, color="#2a78d6", linewidth=2, marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1, elinewidth=1.4, capsize=3,
                    label="bottleneck", zorder=3)
        ax.set_title(f"{label}\nt_end {fmt_num(r['t_end'])}, d {fmt_num(r['duration'])}, λ {fmt_num(r['lam'])}"
                     f"  |  D = {r['mean_d']:+.2f}, S = 0 in {100 * r['frac_s0']:.0f}%", fontsize=9.5, color=INK)
        ax.set_xticks(i)
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(0, lo), max(1.15, hi))
    for ax in axes[1]:
        ax.set_xlabel("derived allele count i (of n = 10)")
    for ax in axes[:, 0]:
        ax.set_ylabel("mean SFS_i / (θ / i)")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("SFS relative to the constant-size expectation θ/i (1 = no change)\n"
                 "error bars ± 2 SE over runs; main grid, 10,000 runs per setting", fontsize=11, color=INK)
    fig.savefig(out, dpi=200)
    plt.close(fig)


# Power figure: settings that lower D (blue) and raise D (red), light -> dark = weak -> strong
# (ordinal ramps; lightest steps clear 2:1 contrast on SURFACE: 2.06 and 2.37); controls in gray.
POWER_PANELS = [
    ("Bottlenecks that lower D", [("weak negative", "#86b6ef"), ("old moderate", "#3987e5"), ("severe", "#104281")]),
    ("Bottlenecks that raise D", [("weak positive", "#ee8a89"), ("moderate positive", "#e34948"),
                                  ("most positive", "#8c1d1d")]),
]
POWER_CONTROLS = [("no effect", INK_2, "s"), ("ancient", MUTED, "D")]


def power_vs_loci(rows, out):
    """Power (+/- 2 SE) against the number of loci L (log x), one line per setting, two panels."""
    by_setting = {}
    for r in rows:
        by_setting.setdefault(r["setting"], []).append(r)
    alpha = rows[0]["alpha"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True, layout="constrained")
    for ax, (title, series) in zip(axes, POWER_PANELS):
        ax.axhline(alpha, color=MUTED, linewidth=1.2, linestyle="--", zorder=1,
                   label=f"α = {alpha:g} (false positive rate)")
        lines = [(label, color, "o", 2) for label, color in series] + \
                [(label, color, marker, 1.2) for label, color, marker in POWER_CONTROLS]
        for label, color, marker, width in lines:
            rr = sorted(by_setting[label], key=lambda r: r["n_loci"])
            x = [r["n_loci"] for r in rr]
            y = [r["power"] for r in rr]
            e = [2 * r["se_power"] for r in rr]
            r0 = rr[0]
            name = label if label in ("no effect", "ancient") else \
                f"{label} ({fmt_num(r0['t_end'])}, {fmt_num(r0['duration'])}, {fmt_num(r0['lam'])})"
            ax.errorbar(x, y, yerr=e, color=color, linewidth=width, marker=marker, markersize=5.5,
                        markeredgecolor=SURFACE, markeredgewidth=0.8, elinewidth=1, capsize=0,
                        zorder=3 if width > 1.5 else 2, label=name)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 500])
        ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200", "500"])
        ax.minorticks_off()
        ax.set_ylim(-0.02, 1.03)
        ax.grid(axis="y")
        ax.set_xlabel("number of independent loci L")
        ax.set_title(title, color=INK)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2, frameon=False, fontsize=8,
                  title="setting (t_end, d, λ)", title_fontsize=8, alignment="left")
    axes[0].set_ylabel("power (fraction of datasets that reject)")
    r0 = rows[0]
    fig.suptitle(f"Power of the mean-D test (two-sided, α = {alpha:g}) against the number of loci\n"
                 f"n = {int(r0['n'])}, θ = {r0['theta']:g} per locus; {int(r0['reps']):,} datasets per point, "
                 f"null {int(r0['null_reps']):,} per L; error bars ± 2 SE", fontsize=11, color=INK)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def load_power(path):
    rows = list(csv.DictReader(open(path)))
    return [{k: (v if k == "setting" else float(v)) for k, v in r.items()} for r in rows]


def main():
    FIGURES.mkdir(exist_ok=True)
    made = []
    power_path = RESULTS / "power.csv"
    if power_path.exists():
        out = FIGURES / "power_vs_loci.png"
        power_vs_loci(load_power(power_path), out)
        made.append(out)
    for grid_name, path, title in [("main", RESULTS / "sweep.csv", "Main grid"),
                                   ("fine", RESULTS / "sweep_fine.csv", "Fine grid (recent bottlenecks)")]:
        base, rows = load(path)
        out = FIGURES / f"heatmap_{grid_name}.png"
        heatmap(base, rows, title, out)
        made.append(out)
        out = FIGURES / f"d_vs_lamd_{grid_name}.png"
        d_vs_lamd(base, rows, title, out)
        made.append(out)
        if grid_name == "main":
            out = FIGURES / "sfs_ratio.png"
            sfs_ratio(base, rows, base["theta"], out)
            made.append(out)
            for label, r in pick_sfs_settings(base, rows):
                print(f"  SFS panel '{label}': t_end {r['t_end']}, d {r['duration']}, lam {r['lam']}, "
                      f"D {r['mean_d']:+.3f}, z {r['z_vs_baseline']:+.1f}")
    for path in made:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
