# D5-A4-pre | Isolated final-candidate acceptance environment

The first UTC observation was 2026-12-08 11:20:47. The environment check completed at 11:21:09 UTC. It created an external working directory at E:/Temp/erebus-d5-en_5s_f9, wrote a binary fixture, copied its directory, and verified the two file digests. At preflight the volume had 465.4 GiB free; the working release occupied about 180 MiB. The revision Python is 3.12.10 and the installed Tectonic reports 0.17.0+20260731. The declared Latin Modern search directory exists and contains OpenType fonts. Executable paths and the copy check are recorded in D5_PRE_ENV.json. Poppler pdfinfo and pdftoppm were resolved on this host. The known offline build command uses the populated Tectonic cache and the specified font directory.

## Candidate custody

The official candidate is still under author repair at this stage. No final acceptance command, final compilation, or final comparison was run for this precheck. The final task begins on receipt of the frozen release path and its manifest digest. Use the following sequence once.

1. Record the announced SHA-256 of SHA256SUMS and the source directory. Read the checksum file as UTF-8 with optional BOM. Reject duplicate paths, rooted or escaping paths, missing files, and symlink/reparse-point substitution. Compare the manifest entries to the full set of regular files under the source, excluding only SHA256SUMS itself unless ROOT explicitly identifies a separate post-gate envelope. Report every discrepancy before testing.
2. Copy the intact source release tree to the new subdirectory E:/Temp/erebus-d5-en_5s_f9/candidate with Python shutil.copytree in its default no-overwrite mode. Compute the copied SHA256SUMS digest and verify every claimed byte hash against both the original release and the external copy. Compare the complete relative paths on both sides. Record the input manifest digest and count. Direct all test products, Tex intermediates, caches, figures and outer logs to siblings of candidate.
3. Execute the release verifier once on this external copy. Its existing commands check the source tests, neutral genealogy, IOWS mechanics, joint formula, PRD controls and local geometry, regenerate the numerical summaries and compare four materialised outputs. Use the local revision interpreter but set EREBUS_SOURCE_DIR and EREBUS_PROJECT_ROOT to the copied release; clear PYTHONPATH or set it to the copy's src. Check the real imported module paths. Keep site dependencies through the known local Python. The expected frozen bootstrap seed is 99990.
4. Execute the release's offline build_papers.py once for both TeX documents. Inspect the two actual TeX logs, bibliography outputs, PDF page counts, extracted text vs. the submitted PDF, and rendered pages/figures. Compare checksum identity separately from rendered equivalence; time-based PDF metadata can affect file bytes. Record any substantive layout discrepancy or unresolved reference. Keep the received PDFs untouched.
5. Regenerate both figures into the external verification directory. Compare bytes for the deterministic evidence figure and page renders for both, since the reference plot records creation metadata. Check vector/raster content according to each figure's actual design. Re-read the 128 Monte Carlo batch files and 384 independent ensemble rows from the copied release, verifying counts, per-batch hashes, registered denominators and units; use the regenerated summary output as a separate comparison. Do not rerun raw production.
6. Hash the complete candidate tree after verification and compare to the copied input index. Record UTC start/end, tool versions, log paths, exits and declared assumptions. A later archive-level file containing the review verdict can be verified independently against the frozen scientific payload. Never treat an updated manifest as evidence that an earlier snapshot was tested.

## Execution interface after authorization

    $p=(Resolve-Path 'jcp_revision/.runtime/Scripts/python.exe').Path
    $scratch='E:/Temp/erebus-d5-en_5s_f9'
    $candidate=Join-Path $scratch 'candidate'
    $env:EREBUS_PROJECT_ROOT=$candidate
    $env:EREBUS_SOURCE_DIR=(Join-Path $candidate 'src')
    $env:PYTHONPATH=$env:EREBUS_SOURCE_DIR
    $env:PYTHONDONTWRITEBYTECODE='1'
    $env:NUMBA_CACHE_DIR=(Join-Path $scratch 'numba_cache')
    $env:CUDA_VISIBLE_DEVICES='-1'
    $env:OMP_NUM_THREADS='1'
    $env:MKL_NUM_THREADS='1'
    $env:OPENBLAS_NUM_THREADS='1'
    & $p -B "$candidate/verify_release.py" --manifest --output "$scratch/verification"
    & $p -B "$candidate/build_papers.py" --build "$scratch/build" --font-path E:/paper1_20261125_tex/latin-modern
    & $p -B "$candidate/experiments/plot_reference.py" --output "$scratch/reference.pdf"
    & $p -B "$candidate/experiments/plot_confirmed_evidence.py" --results "$candidate/results" --output "$scratch/confirmed_evidence.pdf"

The commands require fresh output directories and a successful custody check. At final execution each exit code is checked individually. The production cutoff and intentional omissions remain as documented in the final candidate and its inventory.
