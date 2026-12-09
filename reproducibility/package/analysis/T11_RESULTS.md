# Registered two-layer diffusion experiment

The full schedule contained 40,448 independent ensembles in 44 cells. All 40,448 completed and all had a finite, positive total-probability estimate. The level process had 135 ensembles with zero sign-positive joint mass; the time-grid process had 69. For the six registered secondary-label cells in layer 1, 1,352 of 6,144 ensembles had zero rare-channel mass. Grid-time AMS had 2,280 such misses in 13,824 runs. The archive retains the rare-label outputs in other cells as specified.

## Six registered comparisons

| Quantity and cell | Point | Simultaneous interval or upper bound | Decision |
|---|---:|---|---|
| Empirical/predicted channel-fraction variance, early, N=64 | .9762 | [.8736, 1.0852] | Equivalent within [.80,1.25] |
| Empirical/predicted joint-probability variance, early, N=64 | 1.0524 | [.9076, 1.2176] | Equivalent within [.80,1.25] |
| Empirical/predicted channel-fraction variance, late, N=64 | .9657 | [.8627, 1.0728] | Equivalent within [.80,1.25] |
| Empirical/predicted joint-probability variance, late, N=64 | .9715 | [.8572, 1.0953] | Equivalent within [.80,1.25] |
| Success probability, early, N=35, achieved relative RMSE | .24269 | upper .25750 | Target .25 unresolved |
| Channel fraction, early, N=70, achieved relative RMSE | .24218 | upper .25422 | Target .25 unresolved |

The test cells used independent ensembles, baseline launch probability 1/8, the analytic sign probability 1/2, and the neutral reactive-prefix process. Intervals use 20,000 whole-row resamples; two-sided variance intervals and one-sided budget limits each use per-claim error .05/6. The variance ratio bounds include both sides of the independent deterministic quadrature enclosure. Its real-arithmetic argument has a small floating-point allowance and does not use directed rounding. The close point estimates at the integer budgets coexist with upper limits above the registered target. The finite-population minimum is an analytic prediction; this experiment does not certify empirical attainment at either minimum.

## Time-grid AMS and computational work

| Time step | Independent discrete success probability | Early-section success estimate at N=64 (95% CI) | Late-section success estimate at N=64 (95% CI) |
|---:|---:|---|---|
| .004 | .150702 | .150911 [.149062,.152768] | .150501 [.148624,.152426] |
| .001 | .138326 | .138274 [.136505,.140048] | .137789 [.136006,.139615] |
| .00025 | .131784 | .133194 [.131528,.134842] | .132487 [.130818,.134122] |

All three time steps overestimate the continuous success probability .125 in these N=64 cells. The independent 512-node Gaussian endpoint-absorption calculation lies within each displayed interval. At the coarsest time step the late channel-fraction variance relative to its continuous neutral prediction was .8725 [.7901,.9560]; at the finest it was .9525 [.8650,1.0402]. These marginal intervals describe discretized histories. Detailed unpooled step contrasts across all sizes and positions are in `T11_tables/grid_steps.csv`.

| Layer | Complete runs / blocks | Physical or computational work | Elapsed from first started block to final committed block | Sum of per-run worker seconds | Maximum worker working set |
|---|---:|---|---:|---:|---:|
| Reactive prefixes | 26,624 / 416 | 6,720,785 transverse harmonic draws; 9,054,415 kills | 35.13 s | 11.92 s | 111,915,008 bytes |
| Time-grid AMS | 13,824 / 216 | 1,397,156,539 two-coordinate Euler steps; 3,018,795 kills | 58.98 s | 77.73 s | 114,954,240 bytes |

Grid-time AMS recorded 35,563 tied kill rounds in 12,293 ensembles, with maximum observed restart overshoot .30231. The prefix process recorded zero tied rounds. The `work` counters have different units in the two layers. Per-run worker seconds include method-level initialization and the first JIT invocation within a worker. The block timing includes worker launch, scheduling, CSV writes and checks. Initial process startup outside the block-event window, deterministic reference construction, analysis and rendering are separate. The single-thread bootstrap analysis completed in 86.66 s and figure generation in 4.25 s.

The frozen references provide analytic launch and channel means and independently evaluated variance brackets. A NumPy-independent standard-library aggregation checked every seed and the 632 logged block hashes and reproduced all 180 finite estimator rows' means, sample variances and RMSEs. The formal input schedule, code fingerprint and each block digest are in `T11_tables/receipt.json`; totals are in `T11_raw_check.json`. The complete cell-by-cell 95% intervals for mean, bias, variance, relative variance, RMSE, relative RMSE and empirical/theoretical variance ratio are in `T11_tables/estimators.csv`. `T11_tables/cells.csv` gives per-cell cost, work, overlaps, ties and extinctions. `T11_tables/decisions.csv` records the six adjusted decisions with unrounded bounds.

Both scientific figures were regenerated as single-page vector PDFs, visually inspected at full figure size and exported for Word as 2,610 × 1,044 PNGs. The prediction and budget/discretization PDFs contain respectively 130 and 75 vector drawing groups and zero raster images. The captions are in `T11_FIGURE_CAPTIONS.md`.
