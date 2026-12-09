# Publication artwork and plotting sources

The six main figures and three supplementary figures were drawn with Python and Matplotlib from the project's archived arrays, estimator summaries and formulas. The author's two Word files supply the figure numbers and captions. The overview and nested figures in the author's `files.zip` supplied the visual reference. The heatmaps in Fig. S1 use the numerical fields on the 801 × 801 mesh.

## Files and placement

Each stem below has a single-page PDF, a 600 dpi RGB PNG for Word and a losslessly compressed RGB TIFF in `figures/`. The native width is 190 mm throughout. Insert each PNG at the indicated width with the aspect ratio locked. Its caption stays in the manuscript. The white plot area includes the space required for tick labels and legends.

| Document | Figure | Stem | Word width × height (in) | Data or equation used |
|---|---:|---|---:|---|
| Main | 1 | Fig1 | 6.65 × 3.850 | Two illustrative crossings and neutral copying, 151 early-section profile ordinates, four variance equivalence results and two evaluated RMSE budgets |
| Main | 2 | Fig2 | 6.10 × 2.247 | Three sign profiles at p = 1/8, predicted and measured W and J variances at six particle populations, 1,024 independent ensembles per plotted cell |
| Main | 3 | Fig3 | 6.10 × 2.344 | Success-probability and channel-fraction estimates at their respective integer budgets and one-sided upper bounds, three 512-node grid-chain references, continuous p = 1/8, marginal mean/ratio intervals from 768 runs per grid cell |
| Main | 4 | Fig4 | 6.10 × 4.109 | Paired sign and 3% marks in 768 independent physical ensembles per cell, numerical prediction brackets, pointwise whole-ensemble intervals, integer budget brackets |
| Main | 5 | Fig5 | 6.10 × 2.247 | Mean Euler work, absolute RMSE and pointwise intervals from 180 direct and 768 AMS ensembles per budget |
| Main | 6 | Fig6 | 6.10 × 3.564 | Explanatory neutral genealogy, exact eligibility curve and enumeration of all 4⁶ single-root outcome configurations |
| Supplement | S1 | FigS1 | 6.10 × 2.793 | 801-grid committor and positive-channel field, plus exact abrupt-decision variance at w = 0.03 |
| Supplement | S2 | FigS2 | 6.10 × 3.018 | Per-threshold explained variance in four arms, Newcombe difference interval, and exact two-sided 8D binomial share intervals |
| Supplement | S3 | FigS3 | 6.10 × 2.665 | Eight deterministic integral enclosures and quantile-rule/physical-coordinate sensitivity checks |

The PDF axes, text, curves, marks and confidence intervals are vector graphics. Fig. S1 embeds two sampled fields and uses vector color scales. TIFF resolution is 1,000 dpi for line artwork and 500 dpi for Fig. S1. Liberation Sans is embedded in the PDFs. At the listed Word widths the normal label size is at least 7.13 pt and the smallest measured superscript or subscript is 6.06 pt.

## Rebuild

The entry point resolves its input folder relative to itself and can be launched from any working directory. Python 3.12.10, NumPy 2.4.4, Matplotlib 3.11.0, Pillow 12.2.0 and the Liberation Sans font were used for the distributed files. The QA command also requires PyMuPDF. Font and rendering-library versions can affect a binary fingerprint.

```sh
python make_figures.py --output rebuilt
python qa/check_print.py --figures rebuilt --output checks
```

To draw one plate independently, use `python make_figures.py --only Fig3 --formats pdf png --output check_fig3`. Every required input SHA-256 is checked before use. `input_sources.json` records the provenance of the 15 bundled input files. `figures/figure_manifest.json` connects each plate to its particular inputs, exact code and output hashes. Fig. 6 uses the exact probabilities in Section S4 and the complete enumeration in `scripts/new_figures.py`. Fig. S1(c) uses the closed-form relative standard deviation in `scripts/plot_numeric.py`.

## Numerical and visual checks

Figure 1(e) identifies the particle budgets used for the RMSE measurements. Figure 3(a) pairs the probability estimate, p̂, with N = 35 and the conditional-fraction estimate, ŵ, with N = 70. The points and one-sided error bars come from the corresponding rows of `inputs/decisions.csv`.

Figure 3(b) uses a single native y-axis label. Its clearance from the tick labels is 5.00 pt on the 190 mm plate, and the label is 38.81 pt from the panel (a) frame. Horizontal marker offsets distinguish early and late estimates. Independent grid-chain reference values are drawn at the true, unshifted time steps.

Figure 4 labels the correlated late-section observations at p = 10⁻⁴, N = 256 and w = 0.03 as 0.834 and 0.800. The lines represent the separately estimated pointwise intervals; both upper endpoints fall below one. Figure S2(b) labels the observed difference (2 − 7) / 64 as −7.81 percentage points. Figure 6 keeps the conditional all-half miss probability 1, the nominal neutral expression exp(−3), and the pooled miss probability 793/117713 on distinct rows.

The QA folder includes color and grayscale overviews, detail images for Figs. 1(e), 3(a) and 3(b), and per-plate font, dimension, text-boundary, raster-resolution and vector-object checks. `qa/relocated_check.json` records the independent run from copied code and data and identifies which artwork files changed from the preceding edition.
