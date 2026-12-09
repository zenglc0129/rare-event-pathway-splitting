# T01 | CPU pilot for the physical splitting implementation

The pilot ran the existing single-kill AMS implementation, a fresh Model2Adapter per replicate and the CPU FP64 Euler trajectory kernel from a local copy of 19 legacy Python source files. This benchmark prices the physical grid-score diffusion. T05 must time the new separable diffusion, exact or controlled-error level process, path labeling and finer timesteps on their own production entry points.

## Workload and isolation

The two-channel gradient diffusion used D = .060, bias .20, launch (−.55, −.20), timestep .0005 and a 241² grid score. For each worker width the same exploratory seeds 1920–1983 covered 32 runs at N = 32 and 32 at N = 96. Matching seeds across widths produced identical force counts, total estimates and channel estimates. The 192 timed rows represent 64 distinct random experiments across three placements. Seed 1910 was used twice for the cold/warm comparison; seeds 1911–1914 supplied worker warm-up.

Each active worker had affinity to a single logical CPU from 0, 2, 4, 6. The coordinator shared that set. OpenBLAS, MKL, OpenMP and Numba each had one thread per worker. The CUDA mask excluded GPU compute. The driver sampled aggregate process-tree RSS every 25–50 ms, used a precautionary stop at 94% of the 3 GiB allowance, checked available system memory and applied a ten-minute deadline. No successful stage reached any stop threshold.

## Observed scaling

| Workers | Timed interval (s) | Force evaluations/s | Speedup | Efficiency | Tree peak RSS (GiB) | Startup to ready (s) | Complete interval (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13.157 | 7.061 million | 1.000 | 1.000 | .617 | 7.687 | 20.844 |
| 2 | 7.594 | 12.234 million | 1.733 | .866 | 1.215 | 15.766 | 23.360 |
| 4 | 5.813 | 15.982 million | 2.263 | .566 | 2.408 | 31.625 | 37.438 |

Each row contains 92,903,240 steps/force evaluations. The timed interval extends from barrier release to completed output and process exit. Process imports and warm-up were serialized to contain peak initialization memory. Four workers increased throughput once ready. Their startup cost made this short end-to-end batch slower than one fresh worker. Mean times for N = 32 were .0952/.1003/.1087 s at widths 1/2/4, and .2884/.2956/.3309 s at N = 96. Mean force counts per run were 702,392 and 2,200,835. Empty-cache preflight took 6.516 s for imports and 1.872 s for its first N = 32 invocation; an immediate replay on the identical seed took .0920 s and produced the same 732,952 steps. The difference includes compilation and other first-use costs. Later processes took .533–.913 s for their first local invocation after loading compiled kernels.

## Reference solves and I/O

With CPU FP64 and the automatic Scharfetter–Gummel scheme, the 81²/161²/241² reference solves took .0846/.3890/1.0491 s. Their launch probabilities were 8.56886e−5, 7.82660e−5 and 7.60047e−5. The 241² residual was 2.54e−12 or less. All three fields were solved at each size. Mesh variation remains visible despite small algebraic residuals.

A 469,228-byte archive of the score grid and axes took .00559 s to write, flush and fsync. Workers loaded it in .00356–.02434 s with ordinary OS caching. This tests file and parser costs, not cold-device bandwidth. The 192 per-run CSV rows occupy 29,114 bytes. Similar scalar rows at the same density would occupy about 5.5 MB for 36,000 runs. Whole-path storage requires independent sizing.

## Compute envelopes

At a 50/50 mix of the two tested populations, the mean was 1,451,613 force evaluations per run. The following work envelopes assume four workers, a restart every 30 minutes of steady work, one measured reference/JIT preparation, analysis and validation time of at least one minute or 10% of computing time, followed by a 25% overall safety factor. CPU core-hours estimate kernel work from the measured worker CPU counters.

| Envelope | Example equivalent runs | Force budget | Kernel CPU core-hours | Planned wall time |
|---|---:|---:|---:|---:|
| Low | 1,200 | 1.742 billion | .0653 | 4.42 min |
| Medium | 6,000 | 8.710 billion | .326 | 13.50 min |
| High | 36,000 | 52.258 billion | 1.958 | 76.49 min |

Medium is a feasible initial envelope for this workload. Costs for different N, rarities, timesteps, stochastic reference solves and new algorithms must be updated in T05 before registration. No confirmatory outputs were generated.

## Failure record and reproduction

Run01 completed its numerical preflight but failed while serializing a NumPy Boolean into JSON. Its exit code, traceback and partial file have been preserved. The single targeted repair converts Booleans and serializes the entire JSON before opening the destination. Run02 started with an empty Numba cache. All eight process exits (one preparation and 1+2+4 sampling workers) were zero. No outcomes were selected. The failed attempt contributes no timing rows to the comparison.

From experiments/t01, run the project Python executable with -B run_pilot.py --out FRESH_DIRECTORY, then -B summarize_pilot.py FRESH_DIRECTORY. Runtime versions, timings, all rows, distinct worker outputs, exit codes and scaling are recorded in run02. The files copied_sources.json and SHA256SUMS document source provenance and evidence integrity. The old project was read only.
