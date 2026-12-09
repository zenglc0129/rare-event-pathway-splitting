# D3-A2 return | Exact E4 conditional calibration

The single frozen run began at 10:53:46.917185 UTC on December 8, 2026 and ended at 10:53:47.136704 UTC. The process wrapper reported 0.219 seconds wall time, exit 0 and a 60-second cap. The enumeration itself reported 0.018043 seconds. One CPU process, no GPU, random seeds, SDE steps or cloud use. No production retry. The G2 hashes were checked before launch and the intended output path and sidecar log were both unused.

    jcp_revision/.runtime/Scripts/python.exe -B jcp_revision/release/experiments/run_control.py e4 --output jcp_revision/release/results/e4

Frozen script f10c567f2ab5851817ce5800841c2db54883a6f2777621392b6fba0fe8c31a31; configuration 2b94bf5f4885a0c0954aa82d3e3db00ff4d688a6e373443389ca63a34a283867; wrapper fbbd8280360dcae3dbfeacc09eadbace57bd8ae72c51068b8add7f4e21744a92. The sum of all aggregate probabilities is exactly one in each model. All groups and empty-root outcomes are retained in release/results/e4/conditional_atoms.csv (SHA-256 fb520181c5b14bcdbf82bfd603026cf74cb757479917a33b13e5044f822c878e). Summary and timing are in release/results/e4/summary.json and release/results/e4.log.

| Model | Groups | Probability of zero surviving roots | Threshold-qualified mass | Joint mass of qualification and miss | Conditional miss among qualified |
|---|---:|---:|---:|---:|---:|
| Neutral independent absorption | 161 | \(4^{-160}\) | 0.999833730426547 | 0.026214594447402 | 0.0262189538616769 |
| Physical-time branching by scalar trace | 28 | \((23/32)^6\) | \(117713/1073741824\) | \(793/1073741824\) | \(793/117713\) |

The neutral model has \(K\sim{\rm Bin}(160,3/4)\) successful roots. For \(w=0.03,\delta=0.05\) its nominal exponential threshold requires \(K\ge100\). The conditional miss at fixed \(k\) is \((97/100)^k\); summing the numerator and denominator over \(100\le k\le160\) gives the displayed ratio. The sharper root-count bound holds at equality on every group. These are probabilities in a completely enumerated law. The group count is not a number of experimental replicates.

For the trace model, possible terminal contributions are 0, half, and all of a root's initial mass. Their probabilities are \(23/32,2/32,7/32\), respectively. The corresponding joint probabilities of contribution and missing the target are \(23/32,2/32,3/32\). Thus the pointwise miss probability equals \((3/7)^{n_{\rm full}}\). Of the 28 grouped vectors, 20 exceed the neutral root-count comparator. Only two groups satisfy the nominal exponential threshold with \(w=1/2\) and \(\delta=0.05\): all six masses full or all six half. The latter has probability \(16^{-6}\) and miss probability one, exceeding \(e^{-3}\). This model is outside the theorem. Mechanical threshold qualification therefore carries no guarantee. The small pooled miss fraction cannot establish the required pointwise bound.

The standalone post-run verifier enumerated all \(3^6=729\) ordered root weight vectors in the trace model and used the single-root trinomial count law in the neutral model. It checked every stored atom and conditional numerator/denominator, the Kish count, threshold classification, neutral comparator, total mass and producer summary, independently of the production implementation. It verified the 70-digit log-based eligibility classifications against an exponential comparison whose smallest absolute separation from 0.05 exceeded \(10^{-8}\). Command and actual exit 0 are in work/A2/verify_e4_output.log. This is an author-side arithmetic check. A5 retains the independent referee role.

    jcp_revision/.runtime/Scripts/python.exe -B jcp_revision/work/A2/verify_e4_output.py

The ready-to-integrate English paragraph is work/A2/e4_article_result.tex. It reports the two distinct conditional targets and the pointwise failure. E4 confirms the two specified finite laws and makes no claim about finite-time-step SDE, coupled IOWS or unobserved pathway fractions.
