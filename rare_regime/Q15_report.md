# Independent audit of the frozen rare-regime budgets

The physical-coordinate calculation reproduced all 16 central budget candidates, all 16 enclosing integer ranges, and the decision at each adjacent integer. Only two ranges identify a single particle count. Both have the early sign label and a target relative RMSE of 0.25. Their minimum counts are 243 at p=1e-4 and 350 at p=1e-6. All fourteen other ranges retain their endpoints in the result table.

## Independent evaluation

The audit integrated the strip Poisson density in the physical transverse coordinate z=π|y|/a, including both signs of y. For each label it inverted a physical-density integral to recover the first-crossing threshold. Composite Gauss quadrature in z resolves the density peak at launch and the moving threshold near the section. A second composite quadrature integrates over logarithmic depth, followed by the analytic committed tail. The audit uses no functions from the production reference module.

Across all 4,360 frozen profile ordinates the maximum absolute discrepancy in the central profile was 2.80e-9. Every physical ordinate was within its stored pointwise enclosure up to the 2e-9 audit tolerance. The maximum mass-normalization error was 6.67e-16. Changing the two independent quadrature rules from order 20 to 32 changed the integrated depth by at most 1.04e-9. All 32 tested W and J variance predictions agreed within 2.47e-10 in relative terms. The audit integrated the frozen monotone lower and upper profiles using a separate midpoint/exponential interval formula. These numerical brackets retain the registered floating-point allowance.

The independent search tested the finite-N inequality for each returned integer and its predecessor, separately for the lower enclosure, central estimate and upper enclosure. The total-probability integer was independently obtained by bisecting the exponential variance inequality. The code checked the admissible floor N=2, terminal-only and immediate-reveal analytic endpoints, and the fixed-profile limit of N times the relative variance. It declined five unsupported inputs covering a missing positive weight or launch-probability lower bound, zero tolerance, incompatible depth axes and an inadmissible integrated-profile bound. The nominal sufficient count and the deterministic lower-weight/upper-depth scenario count agreed in every row.

For p=1e-6, w=0.03 and target 0.25, the independently reproduced early budget is [11,443, 11,465], with central candidate 11,449. The late budget is [4,297, 4,362], with central candidate 4,309. These are model budget ranges. The observed populations remain 64 and 256. The descriptive early/late comparisons and the two late p=1e-4 rare-label intervals below one are preserved.

## Cost and replay evidence

The audit matched all seed and design fields in the 6,144 frozen raw rows. It independently summed the copying events, physical harmonic draws and elapsed times in all eight cost rows, and recomputed variance, RMSE and zero counts for the 48 estimator rows. Each physical ensemble appears once in the cost ledger. The two marks on the same ensemble remain paired.

The portable check uses a relocated scientific-package layout and a separate writable output path containing spaces. It uses the archived sampler and the original seeds, recompiles in an empty private cache, and invokes the distributed production and analysis entry points with their default relative package lookup. Timing and peak memory are compared separately from the physical outputs. A repeated seed contributes no new independent statistical observation.

All 22 scientific, design and status fields in each of the 6,144 replayed rows matched. All scientific work counts matched in the eight cost rows. The 48-row summary and the two figure tables were byte-identical to their frozen counterparts. The relocated production, analysis and figure-table commands returned zero and took 83.44, 42.87 and 1.38 seconds under the current host load. This replay used the pinned Windows environment and a fresh compiler cache.

| Evidence | File |
|---|---|
| Independent physical references and limit checks | `Q15_checks/profile_checks.csv`, `Q15_checks/moment_checks.csv` |
| Point and enclosing budgets with adjacent inequalities | `Q15_checks/budget_checks.csv` |
| Scope, numerical discrepancies and counts | `Q15_checks/checks.json` |
| Portable reproduction, software commands and scientific hashes | `Q15_checks/portable.json`, `Q15_checks/logs/` |
| UTC stage boundaries and immutable fingerprint | `Q15_checks/stage_ledger.csv`, `Q15_checks/final_receipt.json` |
