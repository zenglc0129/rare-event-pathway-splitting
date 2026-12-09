# Reproduction report

## Environment and scope

The revision ran locally on Windows with CPU binary64 arrays for the stochastic simulations, linear systems, enumeration and final checks. The scientific runtime was Python 3.12.10, NumPy 2.4.4, SciPy 1.17.1, Numba 0.68.1 and PyTorch 2.11.0+cu130 with CUDA hidden. Pytest was 9.2.0 and Matplotlib 3.11.0. Production processes pinned BLAS, Numba and OpenMP to one thread each. Two independent compute queues sometimes ran concurrently. No cloud credits were used. Each per-run time includes only the operations specified in the source. Frozen historical clocks reflect the previous environment.

The protected Checkpoint 1.6 input is commit 93235c0. The earlier integrity pass matched all 1,798 listed original files; the input inventory includes 265 raw JSON files. All original raw JSON and processed numerical records used in the article are retained under data/. The original manuscript and historical standalone reproduction archive remain in the parent project. G1, G2 and G3 evidence and historical logs are in evidence/. The release has its own updated src/, scripts and tests. Its manifest covers the local files shipped with this revision.

## Observed executions

| Entry point or data | Actual work | Outcome |
|---|---|---|
| Original project tests and reproduce_fast.py | Frozen original checkout; 20 tests, four-model fast reproduction took 82.28 s | Successful; original warnings retained in evidence/pytest.log and evidence/fast.log |
| Original reproduce_full.py | Historical approximately 78 billion force evaluations | Historical production was not repeated. The records used in the article were inventoried and targeted rows independently reaggregated. |
| Geometry pilot | 8 exploratory replicates per arm across 6 arms, including measured cost, scope and cap diagnostics | 48/48 completed; seed 1260 fresh-adapter tangent run reproduced the original implementation's weights and 3,566,210 force evaluations |
| Direct-path pilot | Two arms, eight batches of 2,048 starts per arm | 16/16 completed. The early fixture matched the stock implementation; the deliberate one-step-cap fixture preserved all unresolved paths. |
| Weighted geometry arms and two finite-horizon comparators | 384 scheduled, independent runs; 1,406,861,340 force evaluations | 384 complete, no missing rows. The 1,200 s bounded process exited 0 after 220.64 s. |
| Planar gate intervention | Six spatial grid/arm bundles plus predeclared quadrature refinement, CPU FP64 | 6/6 exited 0, sum of recorded process times 271.516 s. Frozen discretization decision GRID_TREND_ONLY. |
| Full-space direct paths | 2,097,152 starts in 128 batches; 938,964,301 evaluations | 128/128 complete, zero censoring or missing paths. Process exited 0 in 392.485 s. |
| Exact PRD experiment | 161 neutral groups and 28 groups from the time-history counterexample | Bounded process exited 0 in 0.219 s. Exact group masses, miss probabilities and raw thresholds are saved. |
| Independent numerical audit | 384 weighted rows, 52 level rows, all path batches, all grid bundles and exact atomic probabilities | A5 reaggregated the results with independent code. The sealed audit input inventory contains 704 paths; its methods and limitations appear in evidence/D3_A5_RESULTS_REVIEW.md. |
| Theory checks | Exact-neutral root law, two finite-state implementations, ordinary and tilted moments, and local OU/cold-start checks | Equations are proved under the hypotheses stated in the manuscript. The independent enumerations check finite cases. |

Whole-run quadrature, binomial/score intervals and path-level DMC reaggregation can be repeated without new stochastic production. The per-level diagnostic files store sufficient statistics used by the reporting code. They do not contain all intermediate walker states. Historical single-run seed replay is limited by the original adapter's buffered variates. This limitation does not affect reaggregation of the preserved rows. The revised replay tests cover both SDE adapters and the batch and AMS entry points.

## Access and commands

From a fresh local copy of this directory, set the Python executable for the installed scientific environment. The commands below use PowerShell; all Python entry points also accept ordinary shell arguments. Choose unused output directories. The verifier refuses an existing output directory, checks each stored path batch, runs the mathematical and implementation regressions, and regenerates the four summaries. The summary comparisons ignore JSON whitespace. The --manifest option checks every listed file, including the final PDFs.

~~~powershell
$p = 'python'
& $p -B verify_release.py --manifest --output ../verification
& $p -B build_papers.py --build ../paper-build
~~~

The scientific runs below use the prospective schedules and replay into a new directory. The calibrated 801-grid input and calibration JSON are present in this release. The stepper locates the local src/; any existing EREBUS_PROJECT_ROOT or EREBUS_SOURCE_DIR overrides should point to this release and its src/. Each production command sets a wall limit and records the exit status. The exact finite-law and finite-horizon analyses use the recorded denominators even when there is a miss.

~~~powershell
$env:EREBUS_PROJECT_ROOT = (Get-Location).Path
$env:EREBUS_SOURCE_DIR = (Resolve-Path src).Path
& $p -B experiments/run_bounded.py --phase confirmatory --schedule configs/e1_e3_schedule.csv --output ../rerun/e1_e3 --max-seconds 1200
& $p -B experiments/summarize_runs.py --rows ../rerun/e1_e3 --output ../rerun/e1_e3_tables --bootstrap-seed 99990
& $p -B experiments/run_e2_grid.py --output ../rerun/e2_grid
& $p -B experiments/run_control.py e2_8d --output ../rerun/e2_8d
& $p -B experiments/analyze_dmc.py --rows ../rerun/e2_8d --output ../rerun/e2_8d_summary.json
& $p -B experiments/run_control.py e4 --output ../rerun/e4
& $p -B experiments/plot_reference.py --output ../rerun/reference.pdf
& $p -B experiments/plot_confirmed_evidence.py --results results --output ../rerun/confirmed_evidence.pdf
~~~

The compiler used Tectonic 0.17.0+20260731, the elsarticle class, elsarticle-num BibTeX style and Latin Modern fonts. The build command in this installation included --font-path E:/paper1_20261125_tex/latin-modern. The preflight fetched public TeX resources into the local cache. Manuscripts were compiled in a local working directory using --only-cached. Without this cache or an equivalent TeX distribution, the reported local build cannot be repeated as written. Fonts and dictionary resources can also affect bitwise PDF identity. The final manifest authenticates the actual PDF bytes; a fresh build separately tests source resolution, references and rendering.
