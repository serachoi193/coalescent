# Coalescent bottleneck project (02-120, Sera Choi)

## Proposal summary
- **Question:** How do the severity, duration, and timing of a population bottleneck shape the site frequency spectrum (SFS) and Tajima's D, compared to a stable population?
- **Model:** A backward-in-time coalescent for n samples. Uniformly random pairs of lineages merge after exponential waiting times, and those times speed up inside the bottleneck. Mutations are placed on branches as Poisson(θ/2 × length) under infinite sites, with θ = 4Nμ fixed. The bottleneck has three parameters: when it ended, how long it lasted, and its severity λ = N0 / N_b (code field `lam`). Each run outputs an (n, S) 0/1 haplotype matrix, which gives the SFS, S, π, and Tajima's D.
- **Checks:** Under constant size, compare the mean TMRCA, total branch length, mean/variance of S, and each SFS class against exact values using z-scores. Mean D is not exactly 0 (about -0.07 at n = 10, see Status), so D is checked against msprime, not z-tested against 0. A no-effect bottleneck should reproduce the baseline. With an active bottleneck, E[π] for n = 2 should match its exact formula. Independently, compare against msprime with KS tests (TMRCA, total branch length, D), a chi-square statistic on the pooled SFS with a permutation p-value, and z-tests (S, pi, theta_W); compare our stats with tskit's on the same data.

## Status
- Done and tested: `simulate_waiting_times` (TMRCA test for n = 2, 10, 50). It shares `_coalescence_wait` with `simulate_genealogy`.
- Done and tested: `simulate_genealogy` (constant size only; raises an error if given a bottleneck). It returns a `Genealogy` with node arrays `time`, `parent`, `descendants` (2n-1 rows) and the properties `branch_lengths`, `branch_descendants` (2n-2 rows), `tmrca`. Passing tests in `tests/test_genealogy.py`, for n = 2, 4, 10, 50 with 20 seeds:
  - every tree has n-1 merges (each internal node has 2 children, one root)
  - the root (node 2n-2) has all n samples below it
  - branch lengths sum to the total branch length computed from merge intervals (sum of k × interval)
  - for n = 4, samples 0 and 1 merge first with probability 1/6 (z-test, R = 20,000)
- Done and tested: `place_mutations` (and so `simulate`). It draws Poisson(θ/2 × length) counts per branch, `np.repeat`s each branch's `branch_descendants` row that many times, and transposes to an (n, S) 0/1 matrix ((n, 0) if S = 0). Passing tests in `tests/test_mutations.py`:
  - every column has between 1 and n-1 ones (n = 2, 4, 10, 50, 20 seeds, θ = 10)
  - n = 10, θ = 10, R = 10,000: mean S matches θ × a1 (z-test, SE = sqrt(V[S]/R) with exact V[S])
  - same runs: sample variance of S matches θ × a1 + θ^2 × a2 (z-test, SE = sqrt((m4 - s^4)/R), with m4 estimated from data because S is heavy-tailed)
  - mutation test: dropping the /2 made both mean and variance tests fail (z = 210, 33); column tests still passed, as expected
- Done and tested: summary statistics in `coalescent/stats.py`. Each takes an (n, S) 0/1 matrix and starts from the per-column derived counts (`matrix.sum(axis=0)`):
  - `site_frequency_spectrum`: unfolded, length n-1, via `np.bincount(counts, minlength=n+1)[1:n]` (all-0 and all-1 columns are dropped)
  - `segregating_sites`: S = SFS sum (counts only columns with 1 to n-1 ones)
  - `nucleotide_diversity`: sum of i(n-i) / C(n,2) over sites (per-site shortcut, equal to the mean pairwise difference)
  - `wattersons_theta`: S / a1
  - `tajimas_d`: (π - θ_W) / sqrt(e1 S + e2 S(S-1)), reusing `nucleotide_diversity` and `wattersons_theta`; returns NaN when S = 0 or n < 4 (D is 0/0 at n = 2 and 3)
- Passing tests in `tests/test_stats.py`:
  - hand-worked 4×3 matrix (rows 101, 001, 011, 000): SFS = [2, 0, 1], S = 3, π = 1.5, θ_W = 18/11, D = (-3/22)/sqrt(336/10285) ≈ -0.7545
  - n = 10, θ = 10, R = 10,000, seed 2026: each SFS class mean matches θ/i (SE from the sample SD), mean π matches θ (exact V[π] = b1 θ + b2 θ^2), mean θ_W matches θ (exact V[θ_W] = V[S]/a1^2). All |z| < 1.7.
  - mutation test: dividing π by n and not C(n,2) failed the hand-worked test (π = 2.25) and the π mean test (z = 616); SFS and θ_W tests still passed, as expected
- Finding: mean Tajima's D under constant size is about -0.07 (SE 0.009, SD 0.90), not exactly 0. The numerator π - θ_W averages 0 (z = -0.08); the shift comes from the positive correlation (r = 0.17) between numerator and denominator. So don't z-test mean D against 0. Compare D to msprime (KS test), and compare bottleneck runs to the simulated constant-size baseline, not to 0.
- `demo.py` (repo root): check-in demo. Runs constant-size replicates (`--n`, `--theta`, `--reps`, `--seed`; defaults 10, 10, 2000, 2026), prints simulated vs. expected S, π, θ_W, D, and plots the mean SFS against θ/i and a histogram of D.
- Full suite: 615 tests pass (about 95 s). msprime-based files (`test_msprime_comparison.py`, `test_msprime_bottleneck.py`, `test_reference.py`) are marked `slow` (marker registered in `pyproject.toml`): `pytest -m "not slow"` runs the rest in about 10 s. Run the full `pytest` before every commit (the t = 0 bug was caught only by msprime).

## msprime comparison (step 3): done
msprime 1.4.5 (tskit 1.0.4) is installed in `.venv` and listed in `requirements.txt`; `tests/test_setup.py` checks it imports.

**Unit conversion** (`coalescent/reference.py`). msprime: time in generations, pair merge rate 1/(pN) per generation (p = ploidy, N = population size), mutation rate mu per base per generation over L bases. So t_ours = t_gen / (pN) and theta = 2pNmuL, i.e. mu = theta / (2pNL) (theta = 4NmuL only when p = 2). We use p = 1, N = 1, L = 1 (pN = 1, mu = theta/2), recombination_rate 0 (one tree), `discrete_genome=False` (infinite sites), `BinaryMutationModel` (0/1 alleles). `msprime_tree_sequence(n, theta, rng)` returns the tree sequence; `msprime_replicate` returns (tmrca, total_branch_length, (n, S) 0/1 matrix) in our units. Two msprime seeds are drawn from our rng.

**Three independent checks, all passing:**
1. Conversion vs exact values (`tests/test_reference.py`): format (n = 2, 4, 10, 50: n rows, 0/1, column sums 1..n-1; (n, 0) when theta = 0; same seed, same result). n = 10, theta = 10, R = 5,000: mean TMRCA, total branch length, S match theory (z = 0.01, -0.24, -0.19). n = 2, R = 10,000: mean TMRCA 0.992 vs 1 (z = -0.76).
2. Ours vs msprime (`coalescent/compare.py`, `tests/test_msprime_comparison.py`; table via `.venv/bin/python -m coalescent.compare`). n = 10, theta = 10, R = 10,000 each, seeds 101 (ours) and 202 (msprime), pass if p > 0.001:

   | statistic | test | ours | msprime | p |
   |---|---|---|---|---|
   | TMRCA | KS | 1.801 | 1.806 | 0.25 |
   | total branch length | KS | 5.671 | 5.656 | 0.076 |
   | Tajima's D | KS | -0.072 | -0.060 | 0.12 |
   | pooled SFS | chi-sq, permutation p | | | 0.26 |
   | S | z | 28.38 | 28.19 | 0.30 |
   | pi | z | 10.03 | 10.01 | 0.85 |
   | theta_W | z | 10.03 | 9.96 | 0.30 |

   msprime confirms the slightly negative mean D. theta_W = S/a1, so its z-test duplicates S (identical z).
3. Our stats vs tskit on the same msprime data (`tests/test_tskit_stats.py`, n = 4, 10, 50, seeds 0-9): `tajimas_d` = `ts.Tajimas_D()`, `nucleotide_diversity` = `ts.diversity(span_normalise=False)`, SFS = `ts.allele_frequency_spectrum(polarised=True, span_normalise=False)[1:n]`, all to 1e-10 (observed about 1e-15). S = 0 (seed 3, n = 4): both D are NaN. Tajimas_D has no span_normalise (ratio, L cancels).

**Mutation tests** (all broken versions were restored afterwards):
- mutation rate theta/(4pNL): S, pi, theta_W fail (z = 94, 79, 94); D KS p = 0.004 (passes; D depends only weakly on theta); TMRCA, branch length, SFS pass.
- TIME_SCALE = 2pN: TMRCA and branch length fail (p ~ 0), plus the time tests in `test_reference.py`; mutation stats pass (only the reported times were wrong).
- our waiting times x 1.05: TMRCA, branch length, S, pi, theta_W fail; D and SFS pass (time scaling does not change tree shape).
- always merging the two newest lineages: D, SFS, pi fail; TMRCA, branch length, S, theta_W pass (waiting times unchanged).
- b2's 9 changed to 8 in `tajimas_d`: differs from tskit by 0.37, 0.038, 0.026 (n = 4, 10, 50).
- So time stats catch length errors, D and SFS catch shape errors; both groups are needed.

**Findings:**
- The textbook chi-square p-value on pooled SFS counts is invalid: sites in one replicate share a tree, so pooled counts are overdispersed (ours vs ours gave p from 2e-5 to 4e-19). Fix: keep the chi-square statistic, get p by shuffling whole replicates between groups (`sfs_permutation_test`, 4,999 permutations). Ours vs ours then gave p = 0.16.
- For n = 3, D is always 0/0 (pi = theta_W = 2S/3 exactly, c1 = c2 = 0); tskit also gives NaN. Fixed: guard is now n < 4, and `test_tajimas_d_is_nan_for_n_3` (warnings as errors) checks that NaN comes from the guard, not a RuntimeWarning.
- D shifts a little with theta (2x theta gave KS p = 0.004), so compare bottleneck runs to a constant-size baseline with the same theta.

## Bottleneck (step 4): done
Tests: `tests/test_bottleneck.py` (parameters, waiting times, genealogy, full simulator), `tests/test_msprime_bottleneck.py` (msprime).

**Parameters.** `Bottleneck(t_end, duration, lam)` in `simulator.py`. lam = λ = N0 / N_b, as in the proposal, sweep and report (> 1 bottleneck, 1 no change, < 1 expansion; rate inside = lam k(k-1)/2). Renamed from `strength` (= N_b / N0) so nothing needs converting. theta refers to N0. `__post_init__` raises ValueError unless all are finite, t_end >= 0, duration >= 0, lam > 0 (16 cases).

**Boundary loop.** `_coalescence_wait(k, rng, t=0.0, bottleneck=None)`: draw at the current rate; if the merge would cross the next boundary (t_end, then t_end + duration, then inf), move to the boundary and redraw (exact by memorylessness). At most 3 draws. bottleneck=None makes exactly one draw (same numbers as before; pinned by a test against values from commit b128a75). `simulate_waiting_times(n, bottleneck=None, rng=None)` and `simulate_genealogy(n, bottleneck=None, rng=None)` pass the current time as t; pair choice is unchanged; `simulate` passes the bottleneck through.

**Checks (all passing; `test_bottleneck.py` uses Z_MAX = 4, see below):**
- Exact E[T2] = (1 - e^(-a)) + e^(-a)(1 - e^(-lam d))/lam + e^(-a - lam d) (a = t_end, d = duration). Hand value pinned: 0.6796 for t_end 0.1, d 0.05, lam 10; lam = 1 gives 1.
- n = 2 mean TMRCA vs E[T2], 6 bottlenecks (short, typical, starting at present, mild, severe, expansion), both simulators, R = 20,000 (e.g. 0.6765 vs 0.6796, z = -0.49).
- n = 2 pass-through: fractions merging before / inside / after vs 1 - e^(-a), e^(-a)(1 - e^(-lam d)), e^(-a - lam d), plus mean of T2 - (a + d) among pairs that passed = 1 (observed 1.005, 0.997, 1.168).
- No effect (lam = 1, d = 0), n = 10: TMRCA 1.8, branch length 2 a1, both simulators; mean S 28.21, 28.18 vs theta a1 = 28.29, mean pi 9.93, 9.95 vs 10 (theta = 10, R = 10,000, exact SEs). Same runs (shared `no_effect_runs` fixture): each SFS class vs theta/i (sample-SD SE; lam 1 max |z| 3.22 at seed 31, 4 other seeds max 2.02, so chance), and D vs 10,000 constant-size runs (seed 32) by two-sample KS: -0.084 / -0.077 vs -0.086, p = 0.28, 0.81.
- n = 2 full simulator: mean pi = theta E[T2] for 4 bottlenecks (6.809 vs 6.796 for 0.1, 0.05, 10; all |z| <= 2.05).
- msprime conversion alone (`reference.py`, `msprime_demography`): size N / lam from t_end * pN to (t_end + d) * pN generations; msprime n = 2 mean T2 matches E[T2] for 4 bottlenecks (|z| <= 1.65).
- Ours vs msprime, n = 10, theta = 10, R = 10,000, seeds 101 / 202, same 7 tests as constant size, p > 0.001:

  | | mild (0.1, 0.05, lam 10) ours / ms | p | severe (0.1, 0.2, lam 100) ours / ms | p |
  |---|---|---|---|---|
  | TMRCA (KS) | 1.353 / 1.347 | 0.80 | 0.117 / 0.117 | 0.37 |
  | branch length (KS) | 3.742 / 3.732 | 0.58 | 0.876 / 0.873 | 0.0055 |
  | D (KS) | -0.079 / -0.087 | 0.70 | -1.227 / -1.220 | 0.32 |
  | SFS (chi-sq, perm.) | | 0.71 | | 0.49 |
  | S (z) | 18.78 / 18.67 | 0.54 | 4.43 / 4.36 | 0.029 |
  | pi (z) | 6.82 / 6.74 | 0.31 | 1.05 / 1.04 | 0.076 |

  Severe branch length p = 0.0055 checked: 4 more seed pairs flipped direction (z = -1.71 to +0.56); R = 50,000 each gave KS p = 0.51, quantiles equal to about 0.001. Chance.

**Mutation tests (all restored):**
- no redraw at boundaries: z up to 99. The t_end = 0 case alone did not catch it (z = 0.65; its only crossing is the exit).
- 1/lam in place of lam: z up to 276.
- one-boundary loop (stuck at rate lam after entering): mean T2 fails (z = -671 to +86). The before/inside/after fractions alone did NOT catch it (a pair still passes with probability e^(-lam d)); the mean time after the exit did (0.099, 0.494, 0.106 vs 1). Lesson: test when merges happen after a boundary, not only whether pairs cross it.
- t = 0 passed every time in `simulate_genealogy`: passed all 533 tests before the msprime bottleneck comparison (active-bottleneck tests were n = 2, n = 10 tests were no-effect; a test only catches a bug that changes what it measures). Mean TMRCA n = 10 (0.1, 0.05, 10): 1.17 vs 1.36. The msprime comparison catches it (13 of 14 fail).
- msprime size N * lam instead of N / lam: all 18 msprime-bottleneck tests fail, conversion tests included (z = 24 to -154). The conversion test matters because a mistake shared by ours and msprime would pass the comparison; each is checked against the exact formula separately.

**Findings:**
- Z_MAX = 4 in `test_bottleneck.py`: 70 z-checks there (52 before the no-effect SFS classes), so at |z| < 3 about 17% of full runs would fail by chance; at 4, about 0.4% (seen once: z = -3.31 at seed 11; 20 seeds gave mean z 0.07, SD 1.11). Other files keep 3 (or p > 0.001).
- Gotcha: after a same-size mutant edit (e.g. / to *), delete `coalescent/__pycache__`, or Python may run the stale mutant (.pyc checks only mtime and size).
- Severe bottleneck: mean D = -1.23 vs about -0.07 at constant size, as the proposal predicts. Mild (0.1, 0.05, 10): D = -0.08, about the constant-size value, not D > 0. D > 0 does appear, but only for recent bottlenecks (see step 5).

## Parameter sweep (step 5): done
Code: `coalescent/sweep.py` (`.venv/bin/python -m coalescent.sweep [--grid main|replicate|fine]`), `coalescent/figures.py` (`.venv/bin/python -m coalescent.figures`, reads `results/`, writes `figures/`). Tests: `tests/test_sweep.py` (grid sizes, replicate settings are in the main grid, unknown grid raises, z hand example -5.93, format, theta = 0 gives all S = 0 and NaN D, reproducible + independent streams, CSV metadata, se_sfs matches a hand recompute). Pilot: `--reps 100 --out results/sweep_pilot.csv` (pilots gitignored).

**Settings (all grids: n = 10, theta = 10, 10,000 reps per setting).**
| grid | seed | settings | output | runtime |
|---|---|---|---|---|
| main | 2026 | t_end {0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 10} x d {0.01, 0.05, 0.1} x lam {2, 5, 10, 50, 100} = 120 | `results/sweep.csv` | 72 s |
| replicate | 2027 | 9 borderline settings from main (`REPLICATE_SETTINGS`: abs(D) < 0.03, or positive shift with 3 < z < 10) | `results/sweep_replicate.csv` | 8 s |
| fine | 2028 | t_end {0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25} x d {0.01, 0.05, 0.1} x lam {2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100} = 264 | `results/sweep_fine.csv` | 159 s |
- Each grid has its own constant-size baseline, 5 x reps = 50,000 runs (shared by every setting in the grid, so it gets more runs). Every setting gets its own stream from `SeedSequence(seed).spawn`, so settings and baseline are independent and order does not matter. About 0.06 ms per run.
- t_end = 10 in the main grid is a sanity check (should match baseline).
- Per row: grid, n, theta, seed, reps, t_end, duration, lam, lam_d, n_valid_d, frac_s0, mean_s, mean_d, se_d (S = 0 runs dropped, D is NaN there), z_vs_baseline = (D - D_base) / sqrt(SE^2 + SE_base^2), sfs_1..9 (mean over all runs) and se_sfs_1..9 (SD over runs / sqrt(reps)). Regenerating with the same seeds reproduces the files exactly (checked twice, after adding the grid and se_sfs columns).
- Call a setting different at |z| > 3 (about 0.3 false calls in 120 tests). Report the shift with +/- 2 SE_diff, not only the call.

**Results.**
- Baselines: main -0.0788, replicate -0.0745, fine -0.084 (SE 0.004 each; consistent with the -0.07 to -0.08 from step 2).
- Main: 77 of 120 settings |z| > 3.
  - Severe (lam d >= 5, t_end <= 0.25): all 12 strongly negative, D -0.53 to -1.22 (lowest t_end 0.1, d 0.05, lam 100).
  - D > 0 with z > 3 in 20 settings, all t_end <= 0.1; largest +0.43 (t_end 0.01, d 0.01, lam 50), +0.36 (0.01, 0.05, 10).
  - At fixed t_end and d, D rises then falls with lam (t_end 0.01, d 0.01: shift +0.04, 0.12, 0.26, 0.51, 0.32 for lam 2, 5, 10, 50, 100).
  - Effect fades with age: largest shift about -0.23 at t_end 1, about -0.05 at t_end 2, none at t_end 10 (15 settings pooled, 150,000 runs: -0.071 vs -0.079, z = 1.72; 13/15 z > 0 because they share one baseline).
  - frac_s0 up to 0.47 (t_end 0.01, lam 50-100, d 0.05-0.1): D there is conditional on S > 0; report with that caveat.
- Replicate: all 8 recent borderline settings positive again (+0.02 to +0.09; main vs replicate |z| <= 1.26; 7 of 8 z > 3, (0.1, 0.1, 2) z = 2.1). D itself is about 0 at (0.05, 0.05, 2) and (0.1, 0.01, 10) (pooled 20,000: +0.001, +0.004; sign not resolvable). The t_end 10, d 0.1, lam 50 flag (main z +3.4) did not replicate (z -1.5; main vs replicate z 3.39): chance plus selection.
- Fine: peak D falls with t_end: +0.435 (0.01), +0.32 (0.025), +0.18 (0.05), +0.08 (0.075), +0.05 (0.1); no D > 0 from t_end 0.15. The lam d where the shift turns negative depends on t_end, hardly on d (t_end >= 0.05): 0.78-0.83 (0.05), 0.61-0.63 (0.075), 0.48-0.52 (0.1), 0.29-0.33 (0.15). At t_end 0.01-0.025 d matters (t_end 0.01, d 0.01 stays positive to lam 100). Crossings at t_end >= 0.2 are noisy (shifts about one SE).
- Lineages leaving the bottleneck (separate check, 1,000 genealogies per fine setting, not saved; settings with >= 1 merge inside): mean shift -0.83 (1-1.5 leaving), -0.30 (1.5-2), -0.07 (2-2.5), +0.03 (2.5-3), +0.12 (3-3.5), +0.11 (3.5-4), +0.18 (4-6), +0.14 (6-10). 4+ leaving is positive in 96-100% of settings.
- External branches, most positive setting (0.01, 0.01, 50), 20,000 genealogies: 0.86 of 10 samples get through unmerged; their external branch averages 0.577 vs 0.0117 for samples merged inside; they give 82% of external length. Total external about 0.61 vs 2 at constant size, so singleton ratio about 0.30, matching the SFS plot.

**Figures (`figures/`).**
- `heatmap_main.png`, `heatmap_fine.png`: mean D over t_end x lam, one panel per d; blue-gray-red centred at that grid's baseline, same range both sides (so +0.43 is paler than -1.22); * = |z| > 3. (The * on (10, 0.1, 50) is the chance flag above.)
- `d_vs_lamd_main.png`, `d_vs_lamd_fine.png`: D +/- 2 SE vs lam d (log x), color = t_end (blue ramp, light = recent), marker = d.
- `sfs_ratio.png`: mean SFS / (theta/i) +/- 2 SE over runs, baseline dashed, for near baseline (2, 0.01, 10), most positive D (0.01, 0.01, 50), most negative D (0.1, 0.05, 100), t_end 10 strongest (10, 0.1, 100).

**Main findings.**
1. Hypotheses: severe/long gives D < 0 (yes, down to -1.2); very ancient gives baseline (yes, t_end 10; small effects remain at t_end 2); mild/short gives D > 0 only if also recent (t_end <= 0.1, peak +0.43 at t_end 0.01). Mild bottlenecks at t_end >= 0.15 never give D > 0.
2. What decides the sign is how many lineages leave the bottleneck: 1-2 survivors give star-like trees (excess singletons, D < 0); several (about 3-6) give D > 0; sign changes at about 2.5. So D is not monotone in lam: it rises, peaks, then falls.
3. lam d sets strength for t_end >= 0.05 (curves for different d nearly collapse), but the flip point moves with t_end because fewer lineages are left to enter an older bottleneck. With k lineages entering, extra merging is about (lam - 1) d k(k-1)/2, so "small lam d" is not weak when k = 10 (lam 5, d 0.01 at t_end 0.01: 1.8 extra merges, D shift +0.12).
4. D > 0 here is a shortage of rare variants, not an excess of intermediate ones. Positive-D SFS: singletons 0.30 of theta/i, rising smoothly to about 1 at i = 7-9, never above 1. The bottleneck cuts external branches (merges near the tips) and leaves the deep tree of the survivors untouched; pi falls less than theta_W, so D rises. The remaining singletons come mostly from the ~1 sample per tree that passes through unmerged. (The proposal said "excess intermediate frequencies"; the report should say it this way instead.)
5. Most negative SFS: singletons 0.36, classes 3-9 about 0.02 (nearly star tree, short, few mutations).
6. Method lessons: compare to a simulated baseline, not 0 (mean D about -0.08); with many settings use |z| > 3; replicate settings picked for being extreme with a fresh seed (regression to the mean); S = 0 runs make D conditional.

## Detection power (step 5b, the "scale up"): done
The professor asked to scale the project up (left open); Sera's interpretation: how many independent loci are needed to detect each bottleneck with Tajima's D. Say this in the README and video.

Code: `coalescent/power.py` (`.venv/bin/python -m coalescent.power [--reps --null-reps --seed --out]`), figure `figures/power_vs_loci.png` (`coalescent/figures.py`, `power_vs_loci`). Tests: `tests/test_power.py` (8). Results: `results/power.csv` (commit 3541d23).
- **Design.** A dataset = L independent loci (own genealogy each; free recombination between, none within), n = 10, theta = 10 per locus. Statistic: mean D over loci with S > 0 (dataset NaN if all S = 0, counts as no rejection). Two-sided test: cutoffs = 2.5% / 97.5% quantiles of a constant-size null with the same n, theta, L. One null per L (5,000 datasets) shared by all settings; 2,000 datasets per (setting, L). Streams: `SeedSequence(2029)` spawned per L, then per null/setting. 18.6 M locus runs, 17.3 min (0.056 ms per run).
- **Settings** (shift in mean D from the main sweep): no effect (lam 1, d 0; calibration), severe (0.1, 0.05, 100; -1.14), old moderate (1, 0.1, 100; -0.23), weak negative (1, 0.1, 5; -0.06), most positive (0.01, 0.01, 50; +0.43), moderate positive (0.01, 0.01, 5; +0.12), weak positive (0.1, 0.1, 2; +0.04), ancient (10, 0.1, 50; ~0). L in {1, 2, 5, 10, 20, 50, 100, 200, 500}.
- **Tests:** hand examples (NaN-skipping mean, cutoffs on 0..100 = 2.5 / 97.5, rejection rates), NaN null datasets ignored, calibration per tail (lam 1, d 0, L 10, 2,000 / 2,000: 0.017 low, 0.0285 high; |z| < 4 with SE = sqrt(p(1-p)(1/R + 1/R_null))), severe power > 0.95 at L 10, reproducible, grid format/shared cutoffs/CSV.
- **Mutation tests (restored):** one-sided cutoff (5% / 100% quantiles): high tail 0, z = -5.1; a total-only check would pass (total still 5%), so tails are checked separately. Null built with 1 locus: low tail 0, z = -5.1 (cutoffs too wide).

**Results (power):**
| setting | L=1 | 5 | 10 | 20 | 50 | 100 | 200 | 500 |
|---|---|---|---|---|---|---|---|---|
| severe | 0.15 | 0.91 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| most positive | 0.25 | 0.36 | 0.49 | 0.67 | 0.92 | 1.00 | 1.00 | 1.00 |
| old moderate | 0.01 | 0.03 | 0.06 | 0.14 | 0.44 | 0.78 | 0.99 | 1.00 |
| moderate positive | 0.07 | 0.08 | 0.08 | 0.09 | 0.16 | 0.32 | 0.50 | 0.86 |
| weak negative | 0.04 | 0.04 | 0.04 | 0.04 | 0.07 | 0.10 | 0.18 | 0.43 |
| weak positive | 0.08 | 0.06 | 0.06 | 0.07 | 0.07 | 0.12 | 0.14 | 0.27 |
| no effect | 0.05 | 0.04 | 0.05 | 0.05 | 0.05 | 0.05 | 0.04 | 0.05 |
| ancient | 0.06 | 0.05 | 0.04 | 0.05 | 0.04 | 0.05 | 0.05 | 0.05 |
- Calibration: no effect 0.037-0.055, ancient 0.042-0.063, tails balanced; max |z| 2.25 of 18 (no effect L 200: both tails 0.0185, so the shared null's cutoffs were slightly wide there).

**Findings:**
- Loci for ~90% power span two orders of magnitude: ~5 (severe), ~50 (most positive), ~200 (old moderate), ~500 (moderate positive, 0.86); weak settings < 0.5 at 500. One locus rarely detects anything.
- Same S-shaped curve shifted along log L: SE of mean D ~ 1/sqrt(L), so half the shift needs ~4x the loci. Position depends on shift / per-locus SD (standardized effect), not the raw shift.
- Biased test at small L: old moderate power 0.009 at L 1 (< alpha). Its per-locus D is shifted (-0.31 vs -0.07) but narrower (SD 0.67 vs 0.89; 2.5% quantile -1.56 vs -1.73), so fewer datasets reach the null's tails. Weak negative mildly too (0.034-0.044 for L <= 20). Mean shift wins at large L. Guessed mechanism (untested): ~2 lineages left at t_end 1 are forced to merge (lam d = 10), cutting the long, variable deepest branch.
- D > 0 bottlenecks are detectable: most positive needs ~50 loci, fewer than old moderate.
- Caveats: independent loci = upper bound (linked loci carry less information); theta and n fixed; mean D is over S > 0 loci (most positive L 1: 2.9% of datasets NaN).

## Web app (step 6): done and live (tabs Explore / Sweep / Detect)
**Live: https://coalescent.onrender.com/** (link also in README.md).

**How it works.** Static site with Pyodide: the browser runs the repo's tested `simulator.py` and `stats.py` itself; Render only serves files (no Python on the server).
- `web/index.html`: page source. Loads Pyodide v0.29.4 (pinned, CDN; Python 3.13, numpy 2.2.5, wasm32) and `loadPackage("numpy")`, fetches `coalescent/__init__.py`, `simulator.py`, `stats.py`, `sweep.py`, `web.py` and writes them into Pyodide's in-memory filesystem (`/home/pyodide/coalescent/`; `import` only looks there), gets a handle `compare = py.pyimport("coalescent.web").compare_or_error` and enables Run. On Run: reads the 7 boxes with `valueAsNumber` (empty = NaN), shows "Running..." and waits 50 ms so the browser repaints before Python blocks, calls `compare(...args)` (Pyodide: whole JS numbers -> int, others -> float, NaN -> nan), converts the returned dict with `toJs({dict_converter: Object.fromEntries})` and `destroy()`s the proxy. Form has `novalidate`, so Python's checks are the only ones.
- `build_site.sh`: builds `site/` (gitignored) from `web/index.html` + only those 5 .py files + the 3 Sweep PNGs (`site/figures/`) + `results/power.csv` (`site/results/`, Detect tab), so the site runs the tested code (no copies) and nothing else (tests, journal, CLAUDE.md) is published.
- Render static site from the GitHub repo (repo can stay private): root directory blank, build command `bash build_site.sh`, publish directory `site`. Auto-deploys on every push to main (about 1 min), so run the full `pytest` before every push.
- Local test: `bash build_site.sh && python3 -m http.server 8000 -d site`, open http://localhost:8000 (not file://: browsers block fetch there).
- `coalescent/__init__.py` must stay free of imports: `reference.py` imports msprime, which the page does not load, and the package init runs before any submodule.

**Step 1 (bare version): done.** One constant and one bottleneck (0.01, 0.01, 50) run, n = 10, theta = 10, seed 2026. Browser (numpy 2.2.5) matches the laptop (numpy 2.5.4) exactly: constant S = 44, D = 1.7748; bottleneck S = 22, D = -0.2425. So the same seed gives the same numbers in both.

**int32 fix (commit db02b6b).** The live page first failed in `place_mutations`: `TypeError: Cannot cast array data from dtype('int64') to dtype('int32') according to the rule 'safe'` at `np.repeat`. `rng.poisson` returns int64; `np.repeat` needs `np.intp`, which is int32 on wasm32 (int64 on the 64-bit laptop, so all 580 tests passed). Fix: `rng.poisson(...).astype(np.intp)` (no-op on 64-bit; counts are far below 2^31). Laptop values unchanged, 580 tests pass, verified locally and live in headless Chrome. No test can catch this on a 64-bit machine; the live page is the check. Lesson: same as before, a test only catches a bug its platform/inputs exercise.

**Steps 1+2 (inputs and numbers): done, live.** `coalescent/web.py`: `compare(n, theta, t_end, duration, lam, reps, seed)` checks inputs (n whole 4-100, reps whole 2-5000 (`MAX_REPS`), seed whole 0..2^32-1, theta finite >= 0, then `Bottleneck(...)` checks the rest), runs baseline and bottleneck with the sweep's `run_setting` on `SeedSequence(seed).spawn(2)` (stream 0 baseline, stream 1 bottleneck; baseline gets the same reps, since only one comparison shares it) and returns both summaries + `z_vs_baseline` + seconds. `compare_or_error` catches ValueError ONLY and returns {"error": str(err)}, shown as "Input error: ..." in red; anything else reaches the JS catch as "Unexpected error" (so bugs are not blamed on inputs). Tests: `tests/test_web.py` (22: format, z formula, equals run_setting with spawned streams, reproducible, 10.0 accepted, severe z < -10, theta 0 gives NaN, 13 bad inputs, no msprime import). Mutation: swapping the streams fails the run_setting test. Seed 2026, 1000 reps, laptop = local browser = live: (0.1, 0.05, 10) D -0.085 +/- 0.036 vs base -0.071 +/- 0.028, z -0.32; (0.1, 0.05, 100) -1.193, z -33.99; (0.01, 0.01, 50) +0.470, z +10.92. 5000 reps each: 1.3-1.4 s in the browser (no Web Worker needed yet). Browser check: headless Chrome driven over CDP (websocket-client in a scratch venv, not in `.venv`); `--dump-dom` alone dumps before Pyodide loads.

**Next steps (smallest first; build and deploy after each, check the live page before moving on):**
1. Inputs + numbers: DONE (commit 1225e97), see above.
3. Plots: D histogram + SFS ratio DONE (commit cc8e405, live). `run_setting(..., return_d=False)` in `sweep.py`: return_d=True adds the valid D values as "d" (off by default, `write_csv` rejects unknown keys). `compare` adds per group "hist" (density over 30 shared bins, `hist_edges`; area 1 so groups with different S = 0 drops compare), "sfs_ratio" = mean SFS / (theta/i) and "sfs_ratio_2se"; theta = 0 gives empty hist and NaN ratios. Page draws both in plain inline SVG (no library): step outlines + dashed mean lines, points + 2 SE bars + dashed line at 1; blue #2a78d6 = bottleneck, orange #eb6834 = constant, in both plots; SVG <title> hover tooltips. Tests: 4 more in `test_web.py` (ratio = run_setting values, histogram shares bins / integrates to 1 / equals np.histogram counts, baseline ratio = 1 within 4 SE at reps 5000, (0.01, 0.01, 50) singletons 0.2-0.4) + `test_run_setting_return_d`; 606 pass. Mutation: dropping the 2 in 2 SE fails the run_setting test. Screenshots checked (n = 10 mild/severe, n = 50, 375 px phone: no horizontal scroll, but axis text is small on phones). Still to do: compact haplotype matrix of one run (optional).
4. Explanation text at the top: DONE (commit c821553, live): question, t_end/duration/lam, compare to baseline (~ -0.08) not 0, D > 0 = shortage of rare variants.
5. Tabs + Sweep + Detect: DONE, live and checked live (commits 3b16cfe shell, 0b87d17 Sweep, dba7e88 Detect), see "Tabs" below.
6. Styling: DONE (commits 07c1791, c8f801d, live). Cards on a gray page, max width 48rem, inputs in 3 fieldsets (Sample / Bottleneck / Run) with hints. Font Figtree from Google Fonts (Sera asked for Sofia Pro: paid, not on Google Fonts; Figtree is the closest free match; to switch, add an Adobe Fonts kit link and put "sofia-pro" first). Phones (< 500 px results width): plots drawn 400 x 320 instead of 640 x 300 (text shrinks with the SVG; enlarging the font alone made labels collide), "runs with D" column hidden (`.wide-only`), headers wrap; checked at 375 px, no horizontal scroll. Not done (optional): sweep tab (5), haplotype matrix, Web Worker (5000 reps takes 1.3 s, not needed), draw the tree.

**Tabs (session of 2026-11-30).** Explore / Sweep / Detect.
- How they switch: tabs are plain links (`#explore`, `#sweep`, `#detect`); the hash is the only state. `showTab()` (its own `<script>` at the end of `web/index.html`) runs once on load (direct links like `…/#detect`) and on every `hashchange` (clicks, back/forward): shows `panel-<name>`, hides the others (`hidden`), sets `aria-current="page"` on the link (blue underline). Unknown or empty hash -> Explore. Panel ids are `panel-*`, NOT the hash names, or the browser scrolls to the panel on each click. Hidden panels keep their content (Explore results survive a switch); changing only the hash never reloads, so Python stays loaded.
- Explore: markup wrapped in `<div id="panel-explore">`; the only changed line is the plot-width check in `show()`, now `resultsWidth()`: `results.clientWidth` is 0 while hidden, so it falls back to main's width minus padding (same number when visible). Without it a run finishing on another tab drew 400-wide phone plots on desktop.
- Sweep: intro card + 3 figure cards in story order: `heatmap_main` (where D shifts), `d_vs_lamd_fine` (D rises then falls with lam x d; lineages leaving), `sfs_ratio` (D > 0 = shortage of rare variants). Captions are Sera's approved text (in `index.html`), alt text on each, each image links to the full PNG (heatmap numbers are unreadable at 375 px; tap to zoom). Images have width/height set and `loading="lazy"` (Explore-only visitors do not download them; ~780 KB total).
- Detect (commit dba7e88): intro card, chart card, takeaway card (texts approved by Sera, in `index.html`). Own `<script>` after the tabs script (`DETECT` object), so Explore's code is untouched. Fetches `results/power.csv` on first open (`build_site.sh` copies it to `site/results/`; parser accepts \r\n or \n). Draws only while visible (hidden width 0) and on resize; 640 x 320, 400 x 340 on phones; same margins/grid/text as Explore. Log x over L 1-500, +/- 2 SE bars clipped to 0..1, dashed alpha line. Colors as `power_vs_loci.png` (blues lower D, reds raise D, grays controls). Checkboxes = legend, grouped lower D / raise D / controls; default on: old moderate, severe, moderate positive, most positive, no effect (weak negative, weak positive, ancient off). Phones: 2 checkboxes per row, parameter lines hidden. Hover (pointerover) or tap (click) on an invisible r = 11 target: readout line under the chart (power +/- 2 SE, fraction below/above the null, direction except for controls) + ring on the point; a readout because `<title>` tooltips do not show on touch. "Show the numbers": collapsible 8 x 9 power table.
- Test `test_saved_power_csv_matches_what_the_detect_tab_reads` (`tests/test_power.py`): page labels (regex on `DETECT.settings`) = CSV labels = `power.SETTINGS`, used columns exist, 72 rows, power = low + high, se = sqrt(p(1-p)/reps). Mutation: misspelling one page label fails it.
- Check: headless Chrome over CDP, 55/55 on the local build AND on the live site (2026-11-30, after dba7e88). Tabs/Explore/Sweep (26): no hash -> Explore; seed 2026 defaults give D -0.085 +/- 0.036 vs -0.071 +/- 0.028, z -0.32 (= laptop); plots 640 wide at 1200 px, 400 at 375 px; tab clicks, no scroll jump, back button, direct `#detect`, unknown hash; width guard (mutant: old line put back in the page gives 400-wide plots when hidden); Sweep 3 figures in order, loaded, alt text, captions, no horizontal scroll, fit cards, link opens PNG, HTTP 200. Detect (29, desktop + 375 px): chart drawn after clicking the tab, size, 8 checkboxes / 5 on, 5 lines x 9 points, group titles, dashed alpha, hover and tap readouts equal the CSV (most positive L 50 0.924, severe L 5 0.906, old moderate L 1 0.009 below alpha, no effect without a direction), ring, toggling lines, point height = power, no horizontal scroll, table 8 x 9, power.csv HTTP 200. Usage: `check_tabs.py <screenshot dir> [base URL]` (default http://localhost:8000). Script was in the session scratchpad (`check_tabs.py`, may be gone): rebuild from this list or move a copy to `tools/`. Chrome needs `suppress_origin=True` in `websocket.create_connection` (else 403 on the Origin header).
- 615 tests pass (no Python changed in the web work; +1 CSV/page test).
- Live files are byte-identical to a local build except `power.csv`: the working copy has CRLF (Python csv writes \r\n), Git stores and Render serves LF. Same content (checked); harmless.

**Left for the web app (in order):**
1. Live check: DONE (55/55 live).
2. Detect tab: DONE (dba7e88, live).
3. Optional: heatmap as an inline SVG (readable on phones), haplotype matrix, Web Worker, draw the tree.

Loose ends (none blocks the web app):
- Maybe a figure of D vs lineages leaving (that check is not saved; would need a script).
- Optional exact n > 2 check independent of msprime: the bottleneck is a time change, TMRCA_b = L^-1(T_const) with L(t) = t (before), a + lam(t - a) (inside), a + lam d + (t - a - d) (after), so P(TMRCA_b > t) = P(T_const > L(t)).
- `demo.py` and `python -m coalescent.compare` do not take a bottleneck yet (`--t-end/--duration/--lam` would help the check-in demo).
- Possible extra stats tests: adding all-0/all-1 columns changes nothing; pi matches brute-force pairwise differences on simulated matrices; NaN for S = 0 and n = 2; a separate D test (e.g. a matrix with positive D).
- Possible extra tests later: fixed-tree check (mean and variance of S ≈ θL/2), four-gamete check (columns nested or disjoint).

## Order of work
1. Genealogy and mutations → haplotype matrix (done)
2. Summary statistics (`coalescent/stats.py`) (done)
3. msprime comparison (done)
4. Bottleneck (done)
5. Parameter sweep (done)
5b. Detection power across numbers of loci (done; the professor's "scale up")
6. Web app (done, live, checked live 55/55). Tabs Explore / Sweep / Detect all DONE. Only optional extras left (see "Left for the web app"). README updated (item 7). NEXT: video (item 8). simulator.py, stats.py and the Explore app must not change. Don't push until each tab is checked locally (Render deploys on push).
7. README (done, commit fa68081; live link moved to line 1 in bd0e662, a course requirement): question, findings, 3 figures, validation tables, install/tests/sweep/app commands, video placeholder `_link coming soon_` (replace when uploaded), Claude Code assistance note. Detection power section ADDED (2026-11-30): method, `power_vs_loci.png`, table of loci for ~90% power, biased-test note, calibration, independent-loci caveat; tabs on line 1; 615 / 544 test counts; `coalescent.power` command + pilot; power.py in layout. Sera chose not to describe the 'scale up' framing itself (the README just describes the project as it is).
8. Video: DONE (2026-12-01). Recorded, on Google Drive (anyone with the link; checked it opens signed out), linked in README line 10 and under the page subtitle in `web/index.html`. Original outline: outline a 5-minute video with Sera. Draft idea: question + hypotheses; model in one picture; validation (msprime table, a mutation-test story e.g. t = 0 bug caught only by msprime); results (heatmap, D rises then falls with lam, lineages leaving); live app demo with 3 settings: severe (0.1, 0.05, 100) D ~ -1.2, recent mild (0.01, 0.01, 50) D ~ +0.46, ancient (10, 0.1, 50) ~ baseline; correction: D > 0 = shortage of rare variants (SFS plot + weighting: pi counts a singleton 0.2 vs 0.56 for i = 5, theta_W counts all sites equally). Possible extra demo: (0.01, 0.1, 50) flips D to -0.55 but S = 0 in 36% of runs (D conditional on S > 0). Add the scale-up: Detect tab / power figure (one locus rarely detects anything; ~5 loci for severe, ~50 for the most positive D, ~200 for old moderate; biased test at small L). Then put the video link in README.

**Commits:** Sera sometimes makes the commit. When Sera says so, run the full `pytest` and give Sera the `git add` / `git commit` lines instead of committing.

## Working rules
- Build the smallest working version first, then extend it.
- After writing code, explain it, then have Sera explain it back.
- Every analytic check gets a test in `tests/`.
- When something breaks, help Sera debug it (hypotheses, prints, small cases) rather than just fixing it.

## Conventions
- Time is in coalescent units (2N generations). The rate with k lineages is k(k-1)/2, multiplied by `lam` (λ = N0 / N_b) inside the bottleneck.
- Run tests with `pytest` from the repo root using `.venv`.
