# Deterministic strip reference for registration

Two independent standard Brownian coordinates start at \((p,0)\). The longitudinal coordinate exits \((0,1)\) at absorption and the upper exit is the success event. At the first visit to \(c=p^{1-f}\) the event \(Y>\eta\) assigns the channel. The neutral particle system propagates complete reactive prefixes at exogenous log levels and inherits the label after its assignment. These references concern its finite-population law. A physical-time discretization has a different transition rule and must be evaluated on its own.

## Physical reference

For a successful segment from \(a\) to \(b>a\), set \(\theta=\pi a/b\). Its conditional transverse displacement has upper-tail probability

\[
S_{a,b}(d)=\frac{\operatorname{atan2}(e^{-\pi d/b}\sin\theta,1+e^{-\pi d/b}\cos\theta)}{\theta},\qquad d\ge0.
\]

For \(d<0\), use \(S(d)=1-S(-d)\). Inverting the conditional strip Poisson kernel yields the displacement quantile \(Q_{a,b}(u)=(b/\pi)\log[\sin(\theta u)/\sin(\theta(1-u))]\). For \(s\in(0,\log(c/p))\), put \(a=p e^s\), \(w=S_{p,c}(\eta)\) and \(H(u)=S_{a,c}(\eta-Q_{p,a}(u))\). With \(U\) uniform on the unit interval,

\[
 \phi(s)=\mathbb E[(H(U)-w)^2]/[w(1-w)].
\]

The endpoint values are \(\phi(0)=0\) and \(\phi(s)=1\) from the channel section onward. Conditioning on eventual exit at 1 multiplies all upper-section paths by the same factor \(c\). The joint target mass is therefore \(p w\). For the symmetric channels \(w=1/2\) at all six section/launch pairs. The two early and late sections at \(p=1/8\) give \(w=0.03540144230140324\) and \(0.2720045724776241\) for the common physical threshold \(\eta=0.18\).

For \(L=-\log p,\,r=1-1/N,\,\lambda=2/(N-1)\), define

\[
 B(z)=N^{-1}+rz\int_0^L e^{-z(L-s)}\phi(s)\,ds.
\]

The means of \((\hat p,\hat w,\widehat{p_j})\) are \((p,w,pw)\). The corresponding relative variances are \(e^{L/N}-1,\ (1-w)B(\lambda)/w,\ e^{L/N}(1+(1-w)B(r^2\lambda)/w)-1\). Raw variances multiply each relative variance by its squared target. RMSE is the square root of raw variance for these unbiased estimators. No root, pilot, production, or held-out random seed is needed.

## Data and bounds

|File|Contents|
|---|---|
|`T05_verified_reference/predictions.csv`|Thirty-six symmetric rows at \(p=1/8,1/32\), \(f=1/4,1/2,3/4\), and \(N=16,32,64,128,256,512\). Six secondary rows at \(p=1/8,\eta=.18\), early and late sections and \(N=16,64,256\).|
|`budget_predictions.csv`|Two additional symmetric early-section rows at \(p=1/8,N=35,70\). Includes absolute variances, relative variances, bounds, RMSEs and 96-to-192 order shifts.|
|`T05_verified_reference/profiles.csv`|Section-resolving samples of \((s,x,\phi)\) at 151 distinct points per model (101 through the section, 51 from the section, with the section shared).|
|`T05_verified_reference/budgets.csv`|Adjacent-integer variance inequalities for relative RMS error 0.25. For the six primary models \((N_p,N_w)\) are \((35,70),(35,58),(35,43),(58,105),(58,81),(58,55)\), in increasing \(f\) within each launch layer.|
|`T05_verified_reference/accuracy.csv`|Quadrature-order changes, unweighted profile-area bounds and largest channel relative-variance bound width per configuration.|
|`T05_verified_reference/manifest.json`|Computational parameters and SHA-256 hashes of the generating script and four original tables.|

The primary integer budgets follow by comparing upper and lower endpoint estimates with \(.25^2\) at two neighboring integers. At \(p=1/8,f=1/4\), \(N_p=35\) achieves probability relative variance 0.0612130233; its channel relative variance is 0.1223521576. At \(N_w=70\) the channel relative variance falls to 0.0623921786. Their physical channel variances are 0.03058803941 and 0.01559804464. The early and late secondary rare-channel minima reported by central quadrature, 1916 and 114, are ancillary estimates. Their stored two-sided rectangles overlap the target at an adjacent integer. They do not have the adjacent-integer certification of the six primary models; their requested variance estimates still have explicit intervals at each tested population.

`strip_reference.py` uses level- and quantile-space Gauss–Legendre integration with clustering at physical interfaces and evaluates the downstream exponential integral analytically. For the nonsymmetric event it splits the transverse integral at the probability quantile corresponding to \(Y=\eta\). A separate bound integrates the increasing raw second moment \(H(u)^2\) by left and right rectangles and integrates monotone \(\phi\) over a uniform level mesh using exact positive exponential weights. A \(10^{-10}\) ordinate padding is included for floating-point roundoff. The mathematical enclosures hold in exact arithmetic; their CPU binary64 implementation does not use directed interval rounding. The largest primary relative-variance change between orders 96 and 192 was \(2.61\,10^{-13}\). The largest change across the rare rows was \(1.11\,10^{-11}\). The reported intervals are intentionally wider than the numerical differences. Multiplying their relative endpoints by squared exact targets gives raw variance intervals.

`independent_strip_check.py` instead integrates against the physical transverse density with a tangent change of variables, computes the threshold probability from an improper spatial integral, and rechecks both finite-population variances. The largest of 44 absolute discrepancies was \(3.64\,10^{-13}\); every recomputed value lay inside its recorded interval. For the symmetric cases a Fourier double integral also agrees with the independently computed midpoint profile to \(2.10\,10^{-13}\). `reference_edge_checks.py` covers thresholds as rare as \(1.66\,10^{-7}\), endpoint and nearly coincident reveals, both kernel rates for \(N=2\) and the budget populations, and extreme depths up to 4001. Its 150 analytic step-profile comparisons have a maximum scaled error \(2.07\,10^{-13}\).

## Execution history

All calculations used `jcp_revision/.runtime/Scripts/python.exe -B` from the project root on CPU with binary64, one numerical-library thread, and no random input. Use the following arguments in order. The generation command takes a fresh output directory to preserve evidence. The checking commands use the delivered directory names.

```
JCP_REVISION_20261208_2018/theory/strip_reference.py --output JCP_REVISION_20261208_2018/theory/T05_verified_reference
JCP_REVISION_20261208_2018/theory/budget_reference.py
JCP_REVISION_20261208_2018/theory/independent_strip_check.py
JCP_REVISION_20261208_2018/theory/reference_edge_checks.py
JCP_REVISION_20261208_2018/theory/core_audit.py
```

`T05_run.log` preserves the first calculation's prospective \(10^{-6}\) cross-order failure for the rare channel. Refining the treatment of the incipient threshold jump produced the verified calculation at 12:36:19–12:36:53 UTC, December 8, 2026. `T05_verified_run.log`, `T05_budget.log`, `T05_independent.log`, `T05_edge.log` and `T03_core_audit.log` record the corresponding invocations, times and exit states. The refinement used the physical integrand and the original error criterion. No simulation outputs entered a reference calculation or changed a reference criterion. All comparisons with formal simulation estimates belong to the post-registration task.
