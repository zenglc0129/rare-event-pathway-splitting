# D3-A3 controlled 2D potential-switch intervention

The registered disposition is **GRID_TREND_ONLY**. Both arms kept the domain, absorbing disks, first-crossing label at x = 0, starting point, diffusivity, tilt and rotational drift fixed. Moving the switching point from −0.85 to −0.12 changes both longitudinal and transverse forces through the two-dimensional potential. At the finest spatial grid the probability of reaching B fell to 0.08860 times its early-arm value and the positive-channel share increased by 0.01287. A comparison at fixed transition probability or fixed channel weight would constitute a different experiment.

| Grid | Log levels | Early depth / log-rarity | Late depth / log-rarity | Late minus early |
|---|---:|---:|---:|---:|
| 241² | 24 | 0.4009151 | 0.4131007 | +0.0121856 |
| 401² | 24 | 0.3968834 | 0.4098592 | +0.0129758 |
| 601² | 24 | 0.3945313 | 0.4071969 | +0.0126656 |
| 601² | 48 | 0.3929807 | 0.4069429 | +0.0139622 |

At 601² and 48 levels, the respective probabilities were 0.0001328719 and 0.00001177233, the positive-channel shares were 0.1838825 and 0.1967523, the log-rarities were 8.926125 and 11.34976, and the unnormalized depths were 3.507795 and 4.618704. The signed difference between endpoints of the opposing one-sided rectangle sums spanned [−0.0077882, +0.0357126]. This describes quadrature sensitivity conditional on the computed profile ordinates. It is neither a statistical confidence interval nor a finite-difference error bound. Its containment of zero triggered the preregistered trend-only decision. All eight integrated profiles were monotone on their sampled levels. Every stencil grid contained cells above Péclet one (maximum 3.8580, 2.3148 and 1.5432 respectively), so the central scheme has no general discrete maximum-principle guarantee at these settings.

Across actual interior solves the largest deviation from the channel martingale was 4.05e−14, the largest relative survival-weight normalization error was 3.18e−13, and the largest scaled linear backward residual was 7.81e−16. The global score stayed in [0,1], and the maximum error in the channel sum was 5.89e−15. These quantities diagnose the discrete linear systems. Values at the launch, terminal level and saturated levels are analytical boundary assignments in the numerical scheme and are excluded from the solved-moment checks. No level used a failed-normalizer or touching-cell fallback. The first log interval covered 2.96% to 3.77% of the total depth interval on the finest grid.

**Suggested article text.** In a controlled two-dimensional reduction, delaying the potential switch increased the computed normalized commitment depth on all tested grids. At 601² nodes and 48 levels it changed from 0.3930 to 0.4069. The transition probability fell from 1.329 × 10⁻⁴ to 1.177 × 10⁻⁵, and the positive-channel share changed from 0.1839 to 0.1968. The registered quadrature sensitivity spanned zero for the contrast. These runs give a grid trend and do not establish a decrease in commitment depth or a continuum sign.

The frozen driver ran once. All six bundles and the adjudicator exited zero. Combined bundle wall time was 271.516 s on one CPU thread per process. All raw JSON, stdout and the execution register are in release/results/e2_grid. The independent postprocessing script recalculated the trapezoidal integrals from the saved ordinates using the Python standard library and verified the five G2 input hashes before writing d3_grid_readout.json. No seed was used.
