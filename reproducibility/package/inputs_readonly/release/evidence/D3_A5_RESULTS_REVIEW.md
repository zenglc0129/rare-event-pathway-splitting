# Independent D3 numerical review for manuscript integration

**Disposition.** All prospective E1/E3 records, registered grid profiles, E4 atoms and 128 full-space path archives support the numerical summaries I tested. The tangent arm had fewer misses than the single-stratum arm in this sample, with a confidence interval spanning zero. In the 8D direct calculation the late gate had fewer arrivals at B. The conditional share of the positive channel remains uncertain. The optional finite-population joint-variance appendix is suitable for the specified neutral model.

## E1 and E3

I matched the ordered 384-entry schedule to 384 unique seeds and 384 completed JSON records. In every arm all 64 runs had positive total mass, none was descriptive-PRD eligible, and all 64 were included in the miss denominator. I independently checked the event flags, exact binomial intervals, error denominators, means, 2,000-draw whole-run bootstrap summaries, force and time fields, primary difference and all 52 per-level rows. The frozen schedule, bootstrap seed and order are material inputs. Each tabled cost is a sample mean.

| Arm | Misses / runs | Mean force calls | Mean run seconds | Positive-probability relative RMSE |
|---|---:|---:|---:|---:|
| Single stratum | 7/64 | 3,610,365 | 0.249 | 1.141 |
| Random direction | 3/64 | 3,602,767 | 0.252 | 0.786 |
| Ambient PCA | 1/64 | 3,616,391 | 0.257 | 0.721 |
| Tangent | 2/64 | 3,598,227 | 0.260 | 0.683 |
| WE, horizon 15 | 53/64 | 3,856,262 | 0.647 | Different target |
| REVO, horizon 16 | 43/64 | 3,698,197 | 1.646 | Different target |

The preregistered tangent-minus-single-stratum miss difference is −0.078125 with independent Newcombe 95% interval [−0.180276, 0.015685]. The ambient arm also achieved a smaller observed miss count than tangent. The denominator is the ensemble replicate, and no pairs were used. The shared PDE reference and one controlled Model 2 condition constrain interpretation. The individual pipeline timing includes instrumentation specific to this experiment and concurrent CPU activity.

The weighted pre-resampling between/total variance ratios agree with their stored numerators and denominators, as do the per-arm/per-level reached and defined counts. At the first level the averages for single/random/ambient/tangent are 0 to roundoff, 0.632, 0.660 and 0.764. At the last interior level they are 0, 0.620, 0.617 and 0.606 across 58, 61, 63 and 62 defined runs, respectively, out of 64 reached in each arm. No E1 run had stage-truncated weight. The weighted ratios describe the same populations used to form the partitions. Individual walker coordinates, labels and pre-resampling weights for every panel are not serialized; I audited the archived sufficient-statistic ratios and their aggregation. These observations support variation in channel commitment across strata at the sampled surfaces. They do not isolate a universal or statistically resolved tangent advantage in miss probability.

All 64 WE and all 64 REVO runs retained positive live mass. The mean residuals were 1.38290×10⁻⁹ and 8.19548×10⁻¹¹ respectively. Maxima were 1.66325×10⁻⁸ and 1.17693×10⁻⁹. Expected residual mass bounds the additional expected eventual contribution under unbiased weighting. The observed means estimate those expectations. Keep each finite horizon explicit and retain the withheld eventual-target RMSE.

## E2 grid comparison

All six grid/arm reports have the same specified background model and differed in the prescribed gate position for each grid. I recomputed the normalized channel first/second moments for the solved levels, checked the registered normalization, conservation, residual, range and stepwise monotonicity tolerances, and integrated the eight profiles using their actual log-level increments. The late-minus-early normalized-depth contrasts are +0.012186 (241², 24 levels), +0.012976 (401², 24), +0.012666 (601², 24), and +0.013962 (601², 48). The conditional rectangle envelope on the last profile is [−0.007788, +0.035713]. The largest cell Péclet number still exceeds one on the finest grid (~1.54). These observations justify **GRID_TREND_ONLY** under the frozen adjudication rule.

The finest early and late p values are 1.32872×10⁻⁴ and 1.17723×10⁻⁵, and their conditional shares are 0.18388 and 0.19675. Their normalized depths are 0.39298 and 0.40694. Both p and w changed when the drift changed. The comparison distinguishes two fixed-geometry reductions under the intervention. It does not establish a resolved continuum effect, a change at fixed rarity, or a full-space commitment depth. I checked numerical output without rerunning the PDE.

## E2 eight-dimensional direct paths

Both arms have all 64 independently seeded batches, each containing 16,384 trajectories. I compared the SHA-256 of every NPZ with its batch JSON, checked array lengths, valid outcomes, inherited first/last labels, crossing counts against zero marks, step limits, the per-batch first/last and recrossing totals and the sum of individual force steps. The two sets of seeds are disjoint and complete. The common launch/geometry and the arm parameter records use the frozen kernel and runner digests. Every trajectory ended at A or B, with zero recorded censoring, missing paths or incomplete batches.

| Arm | Starts | A hits | B hits | First positive B hits | Last positive B hits | B hits with multiple crossings | Force evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| Early | 1,048,576 | 1,048,514 | 62 | 9 | 10 | 54 | 441,990,583 |
| Late | 1,048,576 | 1,048,567 | 9 | 2 | 2 | 9 | 496,973,718 |

I recomputed the exact marginal and independent Newcombe difference intervals. Late minus early is −5.0545×10⁻⁵ [−6.7696×10⁻⁵, −3.5420×10⁻⁵] for total arrival probability and −6.6757×10⁻⁶ [−1.4529×10⁻⁵, −1.9319×10⁻⁷] for positive-channel arrival probability. The conditional share changes from 9/62 to 2/9, a difference of +0.07706 with interval [−0.11530, +0.40905]. Ratios of conditional shares are especially fragile here. These are finite-step, capped first-passage measurements under a controlled drift change. No empirical truncation occurred. Keep secondary intervals nominal; the full-space channel share, pathway commitment integral and performance of a splitting algorithm are distinct targets.

## E4 conditional enumeration

I independently recovered all 161 neutral atoms and 28 scalar-history atoms as exact rational masses; each model sums to one. For the neutral case k follows Binomial(160, 3/4), with conditional miss (97/100)^k and threshold eligibility beginning at k=100. Eligible mass is 0.9998337304, miss conditional on eligibility is 0.0262189539, and all 161 atoms satisfy the neutral root-count bound. For each scalar-history root the probabilities of zero/half/full mass are 23/32, 2/32, 7/32. Within the full-mass category the conditional miss is 3/7. Multinomial enumeration of the six roots gives 20 root-count exceedances in 28 weight groups; 20/28 counts groups, not their probability. Eligible mass is 117713/1073741824 and the pooled conditional miss is 793/117713. Given all half masses, miss is certain on an event of mass 1/16777216, exceeding the nominal 0.05 risk level despite the low pooled value. These are exact conclusions for their respective models.

## Optional A1 appendix

**Accept for appendix inclusion.** In the marked neutral Poisson single-kill construction, conditional on the arrow skeleton each terminal lineage has reactive marginal w. Weighting by r^(2K) leaves conditional motion and the event marks given K unaltered and changes global intensity from N to Nr². The two-copy variance kernel therefore uses r²·2/(N−1) in both its multiplier and exponent. The resulting joint relative variance is exp(L/N){1+[(1−w)/w]B(r²·2/(N−1))}−1. My D2 sealed argument derives this tilt independently. My fresh quadratures reproduce all six printed N=3 table entries to their eight displayed decimals. The founder-only and terminal-only limits provide further scope checks. Author-side labelled-slot matrix results are a separate check at N=2,3,4. The result makes no claim about a finite-step simulation, and its estimator must remain the product of the single-kill survival estimator and the terminal fraction.

## Record and limits

The review started at the first recorded UTC time 11:00:57.1480002 on 2026-12-08. The command `python -I -B jcp_revision/audit/d3_release_audit.py` ran from the project root using local Windows Python 3.12, NumPy/SciPy CPU binary64 and single OpenBLAS/OpenMP threads. It exited 0 at 11:04:23.1861951 UTC. Data checks import no project scientific or statistical modules. Exact E4 masses use fractions; threshold comparisons were well separated from the logarithmic cutoff. The optional appendix source SHA-256 is `060eb0d911184d5fa46ff95a6c0156d8574202cfc4e21f75974214858e8a38c7`.

- `d3_release_audit.py` contains the independent computation.
- `d3_release_audit_first.log` contains its command, timestamps, exit status and results.
- `D3_A5_INPUT_SHA256SUMS.txt` records 704 input paths and digests, including the 48 G2 frozen entries, all reviewed path files, per-replicate records, summaries and the optional appendix. Its SHA-256 is `fd59d40d6643140d7b1048abc21b7695512a62e4cf8879eceb3f619c229a53ef`.

I did not regenerate trajectories, rerun the six diffusion solves, or assess the as-yet-unreviewed integrated manuscript in this D3 audit.
