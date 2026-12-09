# Full-dimensional controlled perturbation

The 16 exploratory batches completed with 32,768 direct paths and 14,692,067 8D force evaluations. Each arm produced one total transition and zero positive-channel transitions out of 16,384 initial paths. Neither arm had an unresolved path at the one-million-step limit. The two-sided 95% exact interval for total transition probability was approximately [0.00000155, 0.000340] in each arm; the conditional channel-share interval with only one success was [0, 0.975]. The individual NPZ files permit independent checks of every denominator, sign and censor.

Across eight batches, the early and late arms took 3.219 and 3.235 seconds of measured simulation, including first-call overhead in the early group. A fixed design of 64 batches × 16,384 trajectories per arm gives 1,048,576 starts per arm. Linear budget extrapolation gives about 413 seconds, plus imports, file writes and analysis. Freeze the registered distinct arm seeds and a 1,800-second wall budget including a margin for machine load. A total-transition estimate is realistic; the interval for the positive-channel share may remain wide with this sample size. Preserve any zero numerator and its exact interval, and decline a precision claim if counts are small. Continuing until more positive transitions appear would change the sampling design.

The experiment uses the published 8D Numba integrator, PCG64 and FP64 throughout. Both arms receive identical early-arm starting coordinates, fixed cylinder centres and radii, observation rotation and reflecting box. Only x_bif changes in the drift. The fixed cylinders in the later arm remain intentional if the extrema of its perturbed potential move. Each path stops at first A or B, or at its stated step limit. The program does not infer the eight-dimensional commitment depth or a finite-population splitting variance from these paths.

All early-pilot aggregate counts and its 864,495 force calls in the first batch matched the stock simulator on seed 1660. A one-step censoring regression retained 32/32 live paths in each arm. The independent analysis rereads and hashes each saved NPZ. For each arm it supplies total and positive-channel first-hit probabilities by the cap and the conditional channel share, with two-sided exact binomial intervals. It also reports an eventual-probability sensitivity interval by allowing each unresolved trajectory to fail or eventually succeed. Inter-arm differences use late minus early and independent-sample Newcombe intervals. These intervals describe independent trajectory sampling at fixed discretisation, without allowance for Euler time-step bias.

After the G2 freeze:

    $p='jcp_revision/.runtime/Scripts/python.exe'
    $d='jcp_revision/work/A4/e2_highdim'
    $env:NUMBA_CACHE_DIR=(Join-Path (Resolve-Path jcp_revision) '.numba_cache')
    & $p -B -u "$d/controlled_dmc.py" --phase confirmatory --paths-per-seed 16384 --batches-per-arm 64 --max-seconds 1770 --output NEW_ROW_DIRECTORY
    & $p -B "$d/analyze_dmc.py" --rows NEW_ROW_DIRECTORY --output NEW_SUMMARY_FILE

Wrap the first command in an external 1,800-second timeout to include imports and shutdown. The worker checks its own deadline after each bounded Gaussian buffer and captures partial path records when the internal deadline is reached. The metadata registers every planned batch before computation. The analyzer explicitly counts unsaved paths or missing batches and withholds ordinary point inference for an arm with incomplete administrative outcomes. Input/output paths are local and new outputs must have unused names. EREBUS_SOURCE_DIR can point to the release src directory; otherwise the script discovers it relative to its own file. No historical datasets or original source files were altered.
