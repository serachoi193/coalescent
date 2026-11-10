# Coalescent bottleneck project (02-120, Sera Choi)

## Proposal summary
- **Question:** How do the severity, duration, and timing of a population bottleneck shape the site frequency spectrum (SFS) and Tajima's D, compared to a stable population?
- **Model:** A backward-in-time coalescent for n samples. Uniformly random pairs of lineages merge after exponential waiting times, and those times speed up inside the bottleneck. Mutations are placed on branches as Poisson(θ/2 × length) under infinite sites, with θ = 4Nμ fixed. The bottleneck has three parameters: when it ended, how long it lasted, and its strength. Each run outputs an (n, S) 0/1 haplotype matrix, which gives the SFS, S, π, and Tajima's D.
- **Checks:** Under constant size, compare the mean TMRCA, total branch length, mean/variance of S, and each SFS class against exact values using z-scores, and check that mean D ≈ 0. A no-effect bottleneck should reproduce the baseline. With an active bottleneck, E[π] for n = 2 should match its exact formula. Independently, compare against msprime with KS tests (TMRCA, D) and chi-square tests (SFS).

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
- Full suite: 329 tests pass.
- Next (next session): summary statistics in `coalescent/stats.py` (`site_frequency_spectrum`, `segregating_sites`, `nucleotide_diversity`, `tajimas_d`), each with analytic tests.
- Possible extra tests later: fixed-tree check (mean and variance of S ≈ θL/2), four-gamete check (columns nested or disjoint).

## Order of work
1. Genealogy and mutations → haplotype matrix
2. Summary statistics (`coalescent/stats.py`)
3. msprime comparison
4. Bottleneck
5. Parameter sweep
6. Web app

## Working rules
- Build the smallest working version first, then extend it.
- After writing code, explain it, then have Sera explain it back.
- Every analytic check gets a test in `tests/`.
- When something breaks, help Sera debug it (hypotheses, prints, small cases) rather than just fixing it.

## Conventions
- Time is in coalescent units (2N generations). The rate with k lineages is k(k-1)/2, divided by `strength` inside the bottleneck.
- Run tests with `pytest` from the repo root using `.venv`.
