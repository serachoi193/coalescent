**Live app:** https://coalescent.onrender.com/ (three tabs: **Explore** runs the repo's own tested `simulator.py` and `stats.py` in your browser, **Sweep** shows the parameter-sweep figures, **Detect** shows how many loci it takes to detect each bottleneck)

# coalescent

A coalescent simulator for studying how population bottlenecks shape the site frequency spectrum (SFS) and Tajima's D.
02-120 final project, Sera Choi.

> Course project developed with [Claude Code](https://claude.com/claude-code) assistance.

- **Video (under 5 min):** https://drive.google.com/file/d/1w6-vLSVHmjjnPTxbyJxIlXs_byUf7XGn/view?usp=sharing

## Question

How do the severity, duration and timing of a population bottleneck change the SFS and Tajima's D, compared to a population that stayed the same size?

## Model

A backward-in-time coalescent for n samples:

- With k lineages, a random pair merges after an exponential waiting time with rate k(k-1)/2. Inside the bottleneck the rate is lam × k(k-1)/2.
- Mutations go on each branch as Poisson(theta/2 × branch length) under infinite sites. theta = 4N0μ is held fixed.
- Each run outputs an (n, S) 0/1 haplotype matrix. From it we compute the SFS, S, π, theta_W = S / a1 and Tajima's D.

The bottleneck has three parameters. Time is in coalescent units, counted back from the present.

| parameter | meaning |
|---|---|
| `t_end` | how long ago the bottleneck ended (0 = it lasts until the present) |
| `duration` | how long it lasted |
| `lam` = N0 / N_b | how many times smaller the population was (> 1 bottleneck, 1 no change, < 1 expansion) |

## Main findings

All results use n = 10, theta = 10 and 10,000 runs per setting. Each setting is compared to a simulated constant-size baseline with the same n and theta.

1. **Compare to the baseline, not to 0.** At constant size, mean D is about **-0.08**, not 0. π - theta_W averages 0, but the numerator and denominator of D are correlated (r = 0.17). msprime gives the same value.
2. **Severe or long bottlenecks make D strongly negative**, down to **-1.22** (t_end 0.1, duration 0.05, lam 100). Only 1-2 lineages leave the bottleneck, so the tree is star-like with mostly singletons.
3. **Mild, short bottlenecks give D > 0, but only if they are also recent** (t_end ≤ 0.1). The peak is **+0.43** at t_end 0.01. From t_end 0.15 on, no setting gives D > 0.
4. **D is not monotone in severity.** At fixed t_end and duration it rises and then falls with lam. What decides the sign is how many lineages get through the bottleneck: 1-2 give D < 0, about 3-6 give D > 0, and the switch is at about 2.5.
5. **D > 0 here is a shortage of rare variants, not an excess of intermediate ones.** This corrects the proposal's hypothesis.
   - In the most positive setting, singletons drop to 0.30 of theta/i and the other classes rise smoothly toward 1. No class goes above 1.
   - The bottleneck merges lineages near the tips, which cuts the external branches where singletons arise and leaves the survivors' deep tree untouched.
   - theta_W counts every site equally, while π weights a singleton by only i(n-i)/C(n,2) = 0.2 (vs 0.56 for i = 5). So theta_W falls more than π, and D rises.
6. **Old bottlenecks fade away.** The largest shift is about -0.23 at t_end 1 and about -0.05 at t_end 2. There is no effect at t_end 10.

Caveat: in very recent, strong settings up to 47% of runs have S = 0. D is undefined there, so mean D is over runs with S > 0.

## Figures

![Heatmap of mean D](figures/heatmap_main.png)
*Mean D over t_end × lam, one panel per duration. Gray = constant-size baseline (-0.079), red = above it, blue = below; * = |z| > 3. D > 0 only in the top rows (recent); the strongest negative values are at t_end 0.05-0.25 with large lam.*

![SFS ratio](figures/sfs_ratio.png)
*Mean SFS / (theta/i), ± 2 SE, for four settings vs the baseline (gray). Top right (D = +0.43): every class is below 1, and rare classes are cut most, so D > 0 comes from a shortage of rare variants. Bottom left (D = -1.22): almost only singletons remain (star-like tree).*

![D vs lam × d](figures/d_vs_lamd_fine.png)
*Fine grid of recent bottlenecks: mean D (± 2 SE) against lam × duration, colored by t_end. D rises, peaks and then falls. The peak is highest and the crossing to D < baseline comes latest for the most recent bottlenecks.*

The other figures (`heatmap_fine.png`, `d_vs_lamd_main.png`) are in `figures/`.

## Detection power

How many independent loci does it take to detect each bottleneck with Tajima's D? One locus gives a noisy D (SD about 0.9), so a dataset here is **L independent loci** (n = 10, theta = 10 each). The test averages D over the loci with S > 0 and calls a bottleneck detected when that average falls outside the middle 95% of the same average under constant size (a simulated null with the same n, theta and L). **Power** is the fraction of 2,000 datasets in which the bottleneck is detected.

![Power vs number of loci](figures/power_vs_loci.png)
*Power (± 2 SE) against the number of loci (log scale), one line per setting; dashed line = 0.05, the rate of detection by chance. Left: bottlenecks that lower D; right: bottlenecks that raise D; gray: no-effect and ancient controls.*

| setting (t_end, duration, lam) | shift in mean D | loci for about 90% power |
|---|---|---|
| severe (0.1, 0.05, 100) | -1.14 | about 5 |
| most positive D (0.01, 0.01, 50) | +0.43 | about 50 |
| old moderate (1, 0.1, 100) | -0.23 | about 200 |
| moderate positive (0.01, 0.01, 5) | +0.12 | about 500 (power 0.86) |
| weak negative (1, 0.1, 5) / weak positive (0.1, 0.1, 2) | -0.06 / +0.04 | not reached (0.43 / 0.27 at 500) |
| ancient (10, 0.1, 50) | about 0 | never above chance |

- **One locus rarely detects anything**, and the loci needed span two orders of magnitude. Each curve has the same S shape, shifted along the x-axis: the SE of mean D shrinks like 1/sqrt(L), so half the shift needs about 4 times the loci.
- **The shift relative to D's spread matters, not the shift alone.** The old moderate bottleneck also makes D less variable (SD 0.67 vs 0.89), so with 1-5 loci it is detected *less* often than no bottleneck at all (power 0.009 at L = 1, below 0.05).
- **Calibration:** with no bottleneck (lam = 1, d = 0), power stays at 0.037-0.055 for every L, with rejections split evenly between the two tails.
- **Caveat:** these loci are independent by construction. Linked loci in a real genome share part of their history and carry less information, so real data would need more loci than shown here.

## Validation

Every analytic check is a test in `tests/` (615 tests).

**Against exact values (constant size).** z-tests against theory for the mean TMRCA (n = 2, 10, 50), total branch length, the mean and variance of S, each SFS class (theta/i), π and theta_W. All |z| < 3.

**Bottleneck against exact values.**
- n = 2: mean TMRCA matches the exact E[T2] for 6 bottlenecks, and so do the fractions of pairs merging before, inside and after the bottleneck.
- n = 2: mean π matches theta × E[T2] for 4 bottlenecks.
- A no-effect bottleneck (lam = 1) reproduces the constant-size results.

**Against msprime** (independent simulator, units converted in `coalescent/reference.py`). n = 10, theta = 10, 10,000 runs each; all p > 0.001:

| statistic | test | constant size p | mild (0.1, 0.05, 10) p | severe (0.1, 0.2, 100) p |
|---|---|---|---|---|
| TMRCA | KS | 0.25 | 0.80 | 0.37 |
| total branch length | KS | 0.076 | 0.58 | 0.0055* |
| Tajima's D | KS | 0.12 | 0.70 | 0.32 |
| pooled SFS | chi-square, permutation p | 0.26 | 0.71 | 0.49 |
| S | z | 0.30 | 0.54 | 0.029 |
| π | z | 0.85 | 0.31 | 0.076 |

\* Rechecked with 4 more seed pairs and with 50,000 runs each (p = 0.51): chance.

**Our statistics against tskit** on the same msprime data: SFS, π and Tajima's D agree to 1e-10.

**Mutation tests.** Deliberately broken versions of the code must make tests fail. Examples:
- dropping the /2 in the mutation rate;
- no redraw at bottleneck boundaries;
- 1/lam in place of lam;
- always merging the newest lineages;
- a wrong constant in D.

Each broke the tests it should. Time statistics catch length errors; D and the SFS catch tree-shape errors.

**Detection power.** A no-effect bottleneck must be detected in about 5% of datasets, about 2.5% in each tail (checked per tail, because a one-sided cutoff also gives 5% in total). Mutation tests: a one-sided cutoff and a null built with the wrong number of loci both fail it.

**Method notes.**
- The textbook chi-square p-value on pooled SFS counts is invalid: sites in one run share a tree, so the counts are overdispersed. We keep the statistic and get p by permuting whole runs.
- In the sweep a setting counts as different at |z| > 3, and borderline settings were rerun with a new seed.

## Install

Python 3.13:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt   # numpy, scipy, matplotlib, msprime, pytest
```

## Run the tests

```bash
.venv/bin/python -m pytest                 # all 615 tests, about 95 s
.venv/bin/python -m pytest -m "not slow"   # 544 tests, about 10 s (skips the msprime comparisons)
```

## Run the sweep, power analysis and figures

```bash
.venv/bin/python -m coalescent.sweep                  # main grid, 120 settings -> results/sweep.csv (about 70 s)
.venv/bin/python -m coalescent.sweep --grid replicate # 9 borderline settings, new seed -> results/sweep_replicate.csv
.venv/bin/python -m coalescent.sweep --grid fine      # 264 recent settings -> results/sweep_fine.csv (about 160 s)
.venv/bin/python -m coalescent.power                  # 8 settings x 9 values of L -> results/power.csv (about 17 min)
.venv/bin/python -m coalescent.figures                # reads results/, writes figures/
```

Each run has a fixed seed, so rerunning reproduces the CSVs exactly. The CSVs are committed, so `figures` works without rerunning anything. For a quick power pilot: `.venv/bin/python -m coalescent.power --reps 100 --null-reps 100 --out results/power_pilot.csv`.

Other entry points:
- `.venv/bin/python demo.py`: constant-size check, simulated vs expected S, π, theta_W and D.
- `.venv/bin/python -m coalescent.compare`: the ours-vs-msprime table.

## Run the app locally

```bash
bash build_site.sh                      # copies web/index.html, the 5 Python files it needs, 3 figures and power.csv into site/
python3 -m http.server 8000 -d site     # then open http://localhost:8000
```

Open it through the server, not as `file://`: browsers block the page from fetching the Python files there.

The app is a static page. The Explore tab uses [Pyodide](https://pyodide.org) (Python compiled to WebAssembly) to run `coalescent/simulator.py`, `stats.py`, `sweep.py` and `web.py` in the browser. The Sweep and Detect tabs show saved results (nothing is simulated there). The server only serves files.

## Layout

| path | contents |
|---|---|
| `coalescent/simulator.py` | `Bottleneck`, genealogy, mutations, `simulate` |
| `coalescent/stats.py` | SFS, S, π, theta_W, Tajima's D |
| `coalescent/reference.py`, `compare.py` | msprime conversion and comparison |
| `coalescent/sweep.py`, `figures.py` | parameter sweep and figures |
| `coalescent/power.py` | detection power across numbers of loci |
| `coalescent/web.py` | what the app calls: input checks, bottleneck vs baseline |
| `web/index.html`, `build_site.sh` | the app page and its build |
| `tests/` | all tests |
| `results/`, `figures/` | sweep and power output, figures |
