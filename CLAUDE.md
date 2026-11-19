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
- Full suite: 533 tests pass (about 40 s; the msprime comparison takes about 16 s).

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

## Next: bottleneck (step 4)
- Done and tested: `simulate_genealogy(n, bottleneck=None, rng=None)` (and so `simulate`) takes a bottleneck: the loop calls `_coalescence_wait(k, rng, t, bottleneck)` with the current time t. Pair choice unchanged. Tests in `tests/test_bottleneck.py`: n = 10, theta = 10, R = 10,000, lam = 1 and d = 0: mean S 28.21, 28.18 vs theta a1 = 28.29 (z = -0.61, -0.79), mean pi 9.93, 9.95 vs 10 (z = -1.21, -0.95), exact SEs. n = 2, R = 20,000: mean pi = theta E[T2] for 4 bottlenecks (6.809 vs 6.796 for t_end 0.1, d 0.05, lam 10; all |z| <= 2.05).
- `tests/test_bottleneck.py` uses Z_MAX = 4 (52 z-checks; at 3, about 13% of full runs would fail by chance). Seen: genealogy pass-through z = -3.31 at seed 11; 20 seeds gave mean z 0.07, SD 1.11, so chance.
- GAP: passing t = 0 every time in `simulate_genealogy` (mutant) still passes all 533 tests: active-bottleneck tests are n = 2 (one merge, t = 0 anyway) and n = 10 tests are no-effect. Mean TMRCA n = 10, t_end 0.1, d 0.05, lam 10: 1.17 (mutant) vs 1.36 (correct). Needs an n > 2 active-bottleneck check (exact via time change: TMRCA_b = L^-1(T_const), L(t) = integrated rate multiplier; or msprime).
- `Bottleneck` dataclass in `simulator.py` (fields `t_end`, `duration`, `lam`). lam = λ = N0 / N_b, matching the proposal, sweep and report (> 0; > 1 bottleneck, 1 no change, < 1 expansion; rate inside = lam k(k-1)/2); theta refers to N0. Renamed from `strength` (= N_b / N0) so nothing needs converting. `__post_init__` raises ValueError unless all three are finite, t_end >= 0, duration >= 0, lam > 0 (`tests/test_bottleneck.py`, 16 cases). `simulate_genealogy` still raises `NotImplementedError` if given one.
- Done and tested: `_coalescence_wait(k, rng, t=0.0, bottleneck=None)` and `simulate_waiting_times(n, bottleneck=None, rng=None)`. Boundary loop: draw at the current rate; if the merge would cross the next boundary (t_end, then t_end + duration, then inf), move to the boundary and redraw (memoryless). bottleneck=None makes exactly one draw (same numbers as before). Tests in `tests/test_bottleneck.py`: n = 2 mean T2 vs exact E[T2] = (1 - e^(-a)) + e^(-a)(1 - e^(-lam d))/lam + e^(-a - lam d) for 5 scenarios (R = 20,000, |z| < 1.3); n = 10 lam 1 and duration 0 match TMRCA 1.8 and branch length 2 a1. Mutation tests: no redraw at boundaries (z up to 99; the case starting at t_end = 0 alone did not catch it, z = 0.65), using 1/lam in place of lam (z up to 276; run when the field was strength). Gotcha: after a same-size mutant edit, delete `coalescent/__pycache__` or Python may run the stale mutant. `simulate_genealogy` not yet threaded: the time tests in `tests/test_bottleneck.py` run on both simulators (`both_simulators`), and both pass (the xfail marker was removed once `simulate_genealogy` took a bottleneck). Added: hand check E[T2](t_end 0.1, d 0.05, lam 10) = 0.6796 (sim 0.6765, z = -0.49); n = 2 pass-through test, fractions merging before / inside / after vs 1 - e^(-a), e^(-a)(1 - e^(-lam d)), e^(-a - lam d) (binomial z, |z| < 2), plus mean of T2 - (a + d) among pairs that passed = 1 (Exp(1) after the exit, memoryless; observed 1.005, 0.997, 1.168 with 10,841 / 13,382 / 115 pairs).
- Mutation test, one-boundary loop (after one crossing, accept the next draw even if it crosses a second boundary; so a pair entering the bottleneck stays at rate lam forever). Mean T2 fails for 4 of 6 cases (z = -671, -40, -89, +86); passes for t_end = 0 (the only crossing is the exit, which is handled) and lam = 100, d = 1 (no pair survives to the exit). No-effect tests pass (expected). The before/inside/after fractions alone did NOT catch it: a pair still passes with probability e^(-lam d), so every fraction is right; only the timing after the exit is wrong. Adding the conditional mean after the exit caught it in all 3 cases (mean 0.099, 0.494, 0.106 vs 1; z = -959, -119, -102). Lesson: test when merges happen after a boundary, not only whether pairs cross it.
- Checks from the proposal: lam = 1 (no effect) reproduces the constant-size baseline; with an active bottleneck, E[pi] for n = 2 matches its exact formula. msprime can also simulate the same bottleneck (a population size change in `msprime.Demography`), so the comparison in `compare.py` can be reused.
- Possible extra stats tests: adding all-0/all-1 columns changes nothing; pi matches brute-force pairwise differences on simulated matrices; NaN for S = 0 and n = 2; a separate D test (e.g. a matrix with positive D).
- Possible extra tests later: fixed-tree check (mean and variance of S ≈ θL/2), four-gamete check (columns nested or disjoint).

## Order of work
1. Genealogy and mutations → haplotype matrix (done)
2. Summary statistics (`coalescent/stats.py`) (done)
3. msprime comparison (done)
4. Bottleneck (next)
5. Parameter sweep
6. Web app

## Working rules
- Build the smallest working version first, then extend it.
- After writing code, explain it, then have Sera explain it back.
- Every analytic check gets a test in `tests/`.
- When something breaks, help Sera debug it (hypotheses, prints, small cases) rather than just fixing it.

## Conventions
- Time is in coalescent units (2N generations). The rate with k lineages is k(k-1)/2, multiplied by `lam` (λ = N0 / N_b) inside the bottleneck.
- Run tests with `pytest` from the repo root using `.venv`.
