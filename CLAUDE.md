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
- Full suite: 571 tests pass (about 90 s). msprime-based files (`test_msprime_comparison.py`, `test_msprime_bottleneck.py`, `test_reference.py`) are marked `slow` (marker registered in `pyproject.toml`): `pytest -m "not slow"` runs the other 500 in about 8 s. Run the full `pytest` before every commit (the t = 0 bug was caught only by msprime).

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
- Severe bottleneck: mean D = -1.23 vs about -0.07 at constant size, as the proposal predicts. Mild (0.1, 0.05, 10): D = -0.08, about the constant-size value, not D > 0. Whether D > 0 appears anywhere is a sweep question.

## Parameter sweep (step 5): first full run done
`coalescent/sweep.py` (`.venv/bin/python -m coalescent.sweep`; `--reps 100 --out results/sweep_pilot.csv` for a pilot, pilots are gitignored). Tests: `tests/test_sweep.py` (grid size, z hand example -5.93, format, theta = 0 gives all S = 0 and NaN D, reproducible + independent streams, CSV metadata).
- Grid: t_end {0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 10} x duration {0.01, 0.05, 0.1} x lam {2, 5, 10, 50, 100} = 120 settings; n = 10, theta = 10, seed 2026. t_end = 10 is a sanity check (should match baseline).
- 10,000 reps per setting, baseline (constant size) 5 x reps = 50,000 (shared by all settings, so it gets more runs). Each setting has its own stream from `SeedSequence(seed).spawn`. Full run: 1.25 M runs in 72 s (0.06 ms per run).
- Per setting (`results/sweep.csv`, every row also records n, theta, seed, reps): mean D and SE (S = 0 runs dropped), frac_s0, mean S, mean SFS (all runs), z = (D - D_base) / sqrt(SE^2 + SE_base^2). Call a setting different at |z| > 3 (120 tests: about 0.3 false calls by chance).
- Results: baseline D = -0.0788 (SE 0.004). 77 of 120 settings have |z| > 3.
  - Severe (large lam d, recent): D down to about -1.2 (e.g. t_end 0.1, d 0.05-0.1, lam 100).
  - D > 0 in 20 settings, all recent (t_end <= 0.1) and moderate; largest +0.43 (t_end 0.01, d 0.01, lam 50), +0.36 (0.01, 0.05, 10). At fixed t_end and d, D rises then falls with lam (t_end 0.01, d 0.01: shift +0.04, 0.12, 0.26, 0.51, 0.32 for lam 2..100). Sign flips to negative around lam d of 1-2.5, earlier for older t_end.
  - Effect fades with age: t_end 1 shifts up to -0.23, t_end 2 up to -0.05, t_end 10 none (15 settings pooled, 150,000 runs: -0.071 vs -0.079, z = 1.72; 13/15 z > 0 because all share one baseline).
  - lam d alone is not the strength for recent bottlenecks: with k lineages present the extra merging is about (lam - 1) d k(k-1)/2 (k = 10 at t_end 0.01: lam 5, d 0.01 gives 1.8 extra merges).
  - frac_s0 up to 0.47 (t_end 0.01, lam 50-100, d 0.05-0.1): D there is conditional on S > 0, report with that caveat.
- Next: decide plots (D vs t_end and lam, D vs extra merges), maybe a finer grid around the sign change (t_end 0.01-0.25, lam d 0.5-3).

Loose ends from step 4 (none blocks the sweep):
- Optional exact n > 2 check independent of msprime: the bottleneck is a time change, TMRCA_b = L^-1(T_const) with L(t) = t (before), a + lam(t - a) (inside), a + lam d + (t - a - d) (after), so P(TMRCA_b > t) = P(T_const > L(t)).
- `demo.py` and `python -m coalescent.compare` do not take a bottleneck yet (`--t-end/--duration/--lam` would help the check-in demo).
- Possible extra stats tests: adding all-0/all-1 columns changes nothing; pi matches brute-force pairwise differences on simulated matrices; NaN for S = 0 and n = 2; a separate D test (e.g. a matrix with positive D).
- Possible extra tests later: fixed-tree check (mean and variance of S ≈ θL/2), four-gamete check (columns nested or disjoint).


## Order of work
1. Genealogy and mutations → haplotype matrix (done)
2. Summary statistics (`coalescent/stats.py`) (done)
3. msprime comparison (done)
4. Bottleneck (done)
5. Parameter sweep (first full run done; plots and finer grid next)
6. Web app

## Working rules
- Build the smallest working version first, then extend it.
- After writing code, explain it, then have Sera explain it back.
- Every analytic check gets a test in `tests/`.
- When something breaks, help Sera debug it (hypotheses, prints, small cases) rather than just fixing it.

## Conventions
- Time is in coalescent units (2N generations). The rate with k lineages is k(k-1)/2, multiplied by `lam` (λ = N0 / N_b) inside the bottleneck.
- Run tests with `pytest` from the repo root using `.venv`.
