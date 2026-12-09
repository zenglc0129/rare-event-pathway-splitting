# E4 conditional calibration by exact enumeration

G2 freeze candidate. Execute the full configuration only after G2. D2 exercised a separate small smoke fixture, identified in its saved summary. This task uses Python 3.12 standard-library integer, rational and decimal arithmetic. It draws no random numbers, reserves no seeds, performs no force evaluations and requires no GPU or network. The experiment measures model-specific calibration and pointwise failure of an extended claim.

## Primary cases and outputs

| Case | Fixed design | Outcomes |
|---|---|---|
| Independent terminal roots | 160 roots, absorption success probability 3/4, pathway fraction conditional on success 3/100, delta 1/20 | Group by number of positive roots, 0 through 160. Report the probability of each group, conditional miss, empty and eligible probability, and miss probability conditional on eligibility. The raw threshold first admits k=100 survivors. |
| Physical-time weight leakage | 6 roots, launch 1/4, branch level 3/4, conditional target share 1/2, target continuation unchanged and other pathway split into two half-weight children, delta 1/20 | Aggregate by the number of roots contributing 0, 1/2 or 1 unit of original mass. Emit all 28 groups with the multiplicities already integrated. Test the prespecified all-half group, including its positive mass, miss probability, effective count and threshold eligibility. |

Permutation invariance makes conditional miss probability and exposure probability identical among ordered vectors within a group (the grouped probability includes all permutations). All masses and conditional misses are rational. Threshold decisions use 70 decimal digits for the logarithm of 1/delta. The table records the true miss probability and the neutral root-count comparator in every group, including comparator violations in the negative control. No confidence interval is required for an exhaustively integrated finite law. Report both eligibility frequency and the probability of a miss conditional on eligibility. The pooled negative-control number cannot replace the pointwise comparison. These laws predict neither calibration in finite-step SDE simulations nor the reliability of IOWS.

## Run after G2

From the project root, after verifying the two file digests below, execute once under a wall-clock cap of 60 seconds. Use an unused output directory. Allow one targeted retry only if a recoverable execution error is recorded. A timeout or failed run retains the partial directory and an external exit log. An actual timed process should be wrapped by the project runner or by the standard-library command below (PowerShell, one line).

    python -c "import subprocess,sys; sys.exit(subprocess.run([sys.executable,'-B','jcp_revision/work/A2/e4_exact.py','--config','jcp_revision/work/A2/e4_config.json','--output','jcp_revision/work/A2/E4_frozen_output'],timeout=60).returncode)"

| Frozen input candidate | SHA-256 |
|---|---|
| e4_exact.py | f10c567f2ab5851817ce5800841c2db54883a6f2777621392b6fba0fe8c31a31 |
| e4_config.json | 2b94bf5f4885a0c0954aa82d3e3db00ff4d688a6e373443389ca63a34a283867 |

The canonical output comprises conditional_atoms.csv and summary.json. The summary records timestamps, runtime, effective configuration, input hashes and the CSV hash. Preserve an external command/exit log. The full design has 189 aggregate events, one CPU process and a 60-second operational ceiling. The authorized three-hour ceiling for optional E4 work remains available to the project; no separate sample-size pilot or confirmatory simulation is proposed here.
