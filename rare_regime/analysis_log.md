# Q03–Q09 rare-regime results

The registered sample completed in full. Eight physical cells each contained 768 independent ensembles. Every one of the 6,144 ensembles produced a finite positive total weight. Sign and threshold estimates on the same paths yield sixteen labelled cells. All 48 estimator summaries retain the registered outcomes, including zeros. The 32 preliminary cost runs were excluded. The formal simulation used 11,313,220 neutral copying events and 6,150,384 first-passage draws. Its loop and persistence took 8.84 seconds on one pinned CPU. Summed per-ensemble times were 6.54 seconds. The sampled peak process-tree working set was 131,674,112 bytes.

At N=256, fourteen of the sixteen predeclared descriptive W/J variance-ratio intervals included one. The two exceptions were the late 3% channel at p=1e-4. For W, empirical/predicted variance was 0.834 [0.730, 0.937]. For J it was 0.800 [0.700, 0.897]. These are pointwise whole-ensemble intervals widened by the deterministic reference bracket. W and J come from the same ensembles, so the two deviations are dependent. There was no multiplicity adjustment or equivalence verdict. All other points and uncertainties are given in `summary.csv`.

At p=1e-6, N=256 and w=0.03, the early section produced 405/768 zero marked fractions, compared with 145/768 at the late section. At p=1e-4 the corresponding counts were 287/768 and 92/768. For N=64 the 3% channel miss counts ranged from 461 to 637 per 768 runs. Across 6,144 ensembles, the sign label had 25 misses. No success denominator vanished. Extinction, finite-sample failure to observe a marked lineage, and any numerical exception have separate fields.

At relative-RMSE target 0.25 the success budgets were 152 and 228 for p=1e-4 and 1e-6, respectively. At p=1e-6 the 3% threshold yielded a central fraction-budget estimate of 11,449 for the early section with integer bracket [11,443, 11,465], and 4,309 for the late section with bracket [4,297, 4,362]. The nominal sufficient counts were 11,475 and 4,366. With the prespecified lower weight 0.027 and the enlarged depth bounds on the same coordinate, the sufficient counts became 14,011 and 5,294. These are calculations from the model. The only tested populations were 64 and 256. No statistical test at a theoretical minimum was attempted. The previous study's two RMSE budget certifications remain unresolved.

The adaptive physical-density integrals agreed with the intended weights to within 1.2e-16 and with selected profile ordinates to within 1.3e-9. The largest profile change between quantile rules of orders 96 and 192 was 5.4e-8. Probability panel and depth panel enclosures, with a stated 1e-10 allowance for floating-point ordinate error, determine the intervals in the budget table. Distinct endpoints are retained even when both quadrature orders yield the same central integer. The absolute time, command line, working directory, exit status and process-tree memory for each executable step are recorded under `logs/`.

## Replaying in a fresh writable directory

Start in the delivered `final_qc` root using the versions in `reproducibility/package/requirements.txt`. Assign a new output directory to avoid overwriting a previous result. The scripts use the included package by default and accept an absolute alternative via `--package`. The audit ledger records a new UTC start and the output receipts distinguish timing-dependent hashes from scientific field values.

```powershell
$rr = (Resolve-Path rare_regime).Path
$pkg = (Resolve-Path reproducibility/package).Path
$out = Join-Path $env:TEMP ('jcp-rare-' + [guid]::NewGuid().ToString('N'))
foreach ($step in @('Q03 prepare','Q03 register','Q04 run_formal','Q09 analyze','Q09 freeze_results')) {
  $task, $script = $step.Split(' ')
  python -B "$rr/bounded.py" $out $task "$rr/$script.py" --package $pkg --output $out
  if ($LASTEXITCODE) { throw "Failed $step" }
}
```
