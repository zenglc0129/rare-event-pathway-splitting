# D3-A4 | Geometry and finite-horizon controls

The frozen E1/E3 schedule ran once and completed all 384 rows in 220.64 seconds. The recorded source, calibration, schedule, PDE input and adapter hashes matched their files. All 48 G2 manifest paths also matched during production. The frozen statistical analysis used 2,000 whole-run bootstrap draws with seed 99990. Author-side validation rechecked every row, the independent-arm design, branch-mass accounting, all 52 level diagnostics and the published primary difference.

The grid reference at the launch is p = 7.3881948e-5, p_plus = 2.2541952e-6 and w_plus = 0.03051077. Each arm used 64 independent runs on the same geometry. Misses include runs with no total transition. Every run here produced positive total mass.

| Projection | Positive-channel misses | Mean force evaluations | Mean seconds per run | Relative RMSE of positive probability | Mean conditional binary-channel TV |
|---|---:|---:|---:|---:|---:|
| Single stratum | 7/64 | 3,610,365 | 0.249 | 1.141 | 0.02206 |
| Random | 3/64 | 3,602,767 | 0.252 | 0.786 | 0.01823 |
| Ambient PCA | 1/64 | 3,616,391 | 0.257 | 0.721 | 0.01600 |
| Tangent | 2/64 | 3,598,227 | 0.260 | 0.683 | 0.01761 |

The prespecified tangent-minus-single-stratum miss difference is -0.078125 (independent Newcombe 95% interval -0.180276 to +0.015685). The interval includes zero. Ambient PCA recorded one miss in this sample. The comparison does not establish consistent superiority of the tangent direction. The observed force costs were similar across geometry arms, and the positive-channel probability RMSE estimates favour all three spatial partitions in this case. These secondary point estimates do not provide simultaneous inferential guarantees.

At the first interior level the run-averaged fraction of weighted commitment variance explained was 0 within roundoff, 0.632, 0.660 and 0.764 for the single/random/ambient/tangent groups. At the seventh interior level the values were 0, 0.637, 0.686 and 0.732. At the last interior level they were 0, 0.620, 0.617 and 0.606, conditional on 58, 61, 63 and 62 defined ratios out of 64 reached panels. All E1 runs had zero recorded stage-censored weight.

At the finite horizons the WE and REVO arms produced 53 and 43 positive-channel misses, respectively. All 64 runs per arm retained positive unresolved weight. Mean residual was 1.38290e-9 at time 15 for WE and 8.19548e-11 at time 16 for REVO. The corresponding maximum residuals were 1.66325e-8 and 1.17693e-9. Mean force counts were 3,856,262 and 3,698,197; per-run wall times were 0.647 and 1.646 seconds. Mean surviving mass bounds the expected remaining contribution under an unbiased finite-horizon ensemble; the reported residual averages are sample estimates. The analysis estimates each arm's own finite-time probability and does not rank it against an eventual-probability reference.

The authoritative data are the completed rows in release/results/e1_e3 and the independently checkable arm_summary.json and level_diagnostics.csv in release/results/e1_e3_tables. The additional binary-channel TV statistic equals the per-run absolute error in the positive conditional share averaged over defined runs. The E1/E3 queue ran concurrently with a separately bounded single-thread 8D control; the timing describes this host and concurrency.
