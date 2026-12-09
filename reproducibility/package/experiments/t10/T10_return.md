# Direct Monte Carlo at matched grid AMS work

At the early section of the endpoint-monitored strip, direct Monte Carlo had a smaller observed RMSE for the sign fraction and joint probability at each of three matched work budgets. At the middle budget, direct MC used 33,702 mean Gaussian steps and grid AMS used 33,751. Their respective errors were 0.07683 and 0.12906 for the conditional fraction, and 0.01451 and 0.02235 for joint mass. The independent-ensemble bootstrap intervals for the direct-to-AMS RMSE ratios were [0.526, 0.667] and [0.577, 0.725]. The lowest-budget success-probability ratio had an interval spanning one. These descriptive comparisons cover a moderately probable upper exit on one monitoring grid and one section.

## Matched work and measured time

Each method started at (0.125,0), propagated independent standard Brownian coordinates at step 0.001, and stopped at the first observed exit of X from (0,1). Both read the sign of Y at the first sampled X at or above 0.21022410381342863, including a direct overshoot beyond the upper boundary. The independent endpoint-chain targets were P=0.138326431076746, W=0.5 and J=0.069163215538373. All 540 independent direct ensembles and the 2,304 matching archived AMS ensembles completed. Every ensemble produced an upper exit and a defined conditional fraction.

| Matched AMS population | Direct launches | AMS mean steps | Direct mean steps | Direct / AMS work | AMS mean ms | Direct mean ms |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 66 | 8,431.0 | 8,417.5 | 0.99840 | 0.740 | 0.260 |
| 64 | 263 | 33,751.3 | 33,701.7 | 0.99853 | 2.175 | 0.626 |
| 256 | 1,051 | 134,950.1 | 134,780.6 | 0.99874 | 8.087 | 2.007 |

Budgets used the three already measured AMS means and 128.387716542759 expected endpoint steps per fresh trajectory. Rounding to the nearest whole launch set each direct budget before running its 180 ensembles. The independent Fredholm discretization solved the survival-time and hitting-probability equations on 8, 16, 32 and 64 panels of eight-point quadrature. Across the two finest grids the changes were below 6e-13 steps and 6e-16 in P. All four solves together took 0.0353 s. The existing 512-node core estimate differed by 1.41e-12 in P.

One step means one longitudinal and one transverse Gaussian increment. The strip is drift-free and uses zero force calls. Both methods use the scalar coordinate X directly without fitting a committor. The archived AMS timing includes per-ensemble initialization, score and cloning operations, and any first-use JIT cost recorded on its original worker. The direct timings include RNG setup and the path loop. A separate 1.460 s signature compilation generated no sample paths. Elapsed times describe the measured implementations and their run conditions.

## Error at each budget

Entries are empirical absolute RMSE. The last column gives the direct-to-AMS ratio and the pointwise 95% whole-ensemble bootstrap interval. The full CSV includes pointwise intervals for every absolute RMSE and the corresponding exact direct-sampling RMSE. The two methods used independent replicates, 180 direct and 768 AMS in each cell. The 20,000 bootstrap draws preserve dependence between outcomes within an ensemble.

| AMS population | Quantity | AMS RMSE | Direct RMSE | Direct / AMS RMSE [95% interval] |
|---:|:---|---:|---:|---:|
| 16 | P | .04937 | .04529 | .917 [.824, 1.018] |
| 16 | W | .26032 | .19571 | .752 [.672, .834] |
| 16 | J | .04375 | .03306 | .756 [.675, .841] |
| 64 | P | .02494 | .02140 | .858 [.759, .963] |
| 64 | W | .12906 | .07683 | .595 [.526, .667] |
| 64 | J | .02235 | .01451 | .649 [.577, .725] |
| 256 | P | .01220 | .01073 | .880 [.781, .983] |
| 256 | W | .06034 | .03934 | .652 [.573, .736] |
| 256 | J | .01071 | .00769 | .718 [.635, .805] |

For direct MC, the upper-exit count K in m launches is binomial with success chance P. Conditional on K, the positive count has K Bernoulli trials of chance one half. The exact direct MSE for W among defined runs is E[1/(4K) | K>0]. At 66 launches its square root was 0.17541, just below the observed pointwise interval [0.17582, 0.21531]. Eight of the nine direct RMSE intervals included their exact values. The direct ensemble's probability of an undefined W was 5.40e-5 at the smallest budget and below 1e-17 at both larger budgets.

The comparison covers the eventual monitored exit of this strip. The historical WE/REVO study uses a finite-time endpoint. The sparse eight-dimensional sample likewise offers insufficient precision for a matched channel-error curve. Those historical cases belong in the supplementary discussion. The present comparison adds three descriptive cost points alongside the six previously registered core decisions.

**Figure caption.** Absolute RMSE against mean Gaussian propagation steps for the monitored strip, with launch coordinate 1/8, time step 0.001 and early sign section at 0.21022. From left to right the panels show the upper-exit probability, conditional positive-channel fraction and joint probability. Circles show grid AMS with 16, 64 and 256 replicas. Squares show direct Monte Carlo with 66, 263 and 1,051 launches. Each point uses 768 independent AMS ensembles or 180 independent direct ensembles. Vertical bars are pointwise 95% whole-ensemble bootstrap intervals.

## Freeze, replay and artifacts

The configuration, schedule, direct simulator and analysis were sealed at 20:54:58 Beijing time, before direct simulation started at 20:55:15. Seeds 98448–98987 were disjoint from all 40,448 registered core seeds. One pinned logical CPU performed the sampling. The direct loop and persistence took 0.627 s, with 3.22 s for the script including preparation and JIT. Peak direct-process RSS was 127,541,248 bytes. Analysis and figure production took 14.72 s with approximately 150 MiB peak RSS. Each process ran under a 900 MiB Windows committed-memory limit.

The verification read all 216 archived grid-block hashes and checked the provenance of all selected AMS rows through the analysis receipt. A distinct plain-Python endpoint loop replayed all 31,841,966 Gaussian steps in the 248,400 direct trajectories, reproducing the upper exits, channel counts and work for all 540 ensembles. An independent computation reproduced the 18 RMSE rows, nine ratio rows, six cost rows and their bootstrap intervals. Verification took 9.70 s, including 6.11 s for physical replay and input checks. The replay contributes no additional statistical replicates.

Run these commands in PowerShell from Z:\PRL\prl1 with the supplied project directory. The initial freeze command created the sealed inputs and refuses to replace them.

```powershell
$py = 'jcp_revision/.runtime/Scripts/python.exe'
$t10 = 'JCP_REVISION_20261208_2018/experiments/t10'
& $py -B "$t10/freeze.py"
& $py -B "$t10/simulate.py"
& $py -B "$t10/analyze.py"
& $py -B "$t10/verify.py"
```

To reproduce the simulation, analysis and checks from the supplied seal, write a fresh output directory.

```powershell
& $py -B "$t10/simulate.py" --output replay
& $py -B "$t10/analyze.py" --run replay
& $py -B "$t10/verify.py" --run replay
```

| Artifact | Contents |
|---|---|
| `protocol.md`, `design.json`, `schedule.csv`, `seal.json` | Prospective analysis, targets, launch counts, 540 seeds and sealed input digests |
| `fredholm.csv` | Four independent resolution checks, residuals and solve timings |
| `run/direct_rows.csv`, `run/analysis/ams_rows.csv` | Whole-ensemble estimates, elapsed seconds, measured Gaussian steps, statuses and memory |
| `run/analysis/cost_rmse.csv`, `costs.csv`, `rmse_ratios.csv` | Estimates, interval endpoints, work, wall time and per-cell denominators |
| `run/analysis/cost_rmse.pdf`, `run/analysis/cost_rmse.png` | Vector and raster three-panel error–cost figure |
| `run/run_receipt.json`, `run/analysis/receipt.json`, `run/verification.json` | Scientific and computational reproducibility records |
