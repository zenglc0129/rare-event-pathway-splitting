# T01 | A strip diffusion with exact reactive segment and label references

Model-design handoff for P0-B, 2026-12-08. This is a bounded deterministic design check. No splitting production runs, physical-time AMS runs, seed allocations, new hardware claims or performance measurements were made. The two original manuscripts and code remain read-only. Input plan: inputs_readonly/CODEX_JCP_5DAY_PLAN.md, P0-B. The T01 probe is strip_reference_probe.py and its actual output is T01_strip_reference_probe.log.

## 1. Physical process

Start independent standard Brownian coordinates at \((X,Y)=(p,0)\), \(p=1/8\), on \((0,1)\times\mathbb R\). Stop at \(X=0\) (failure \(A\)) or \(X=1\) (success \(B\)). The generator is \(\frac12(\partial_{xx}+\partial_{yy})\). The longitudinal exit occurs almost surely and \(q(x,y)=x\) by optional stopping. No wall in \(Y\), killing clock or spatial cutoff is required. For fixed \(p<c<1\), label \(I=\mathbf1_{\{Y_{T_c}>0\}}\) at the first physical visit to \(X=c\). Its value is inherited thereafter. Success implies crossing \(c\); the independent, symmetric transverse Brownian motion gives \(w=\mathbb P(I=1\mid B)=1/2\), with zero probability of a tie. Moving *only* \(c\) changes neither the physical dynamics, \(p\), nor \(w\). Any nonzero rare-channel sign threshold would require its own marginal. Multiple \(c\) values evaluated on shared paths would be paired observations and need predeclared treatment.

## 2. Exact first-hit clock and joint physical prefix

Under conditioning on \(B\), the generator is \(\frac12\partial_{xx}+x^{-1}\partial_x+\frac12\partial_{yy}\). The longitudinal process is BES(3), the transverse process remains independent standard Brownian motion. For \(0<a<b\le1\), let \(T_{a,b}\) denote the time to \(b\) from \(a\) under this law. Solving \(\frac12u''=t u,\ u(0)=0,\ u(b)=1\) for the success-weighted exit transform and dividing by \(a/b\) gives
\[
 {\cal L}_{a,b}(t)=\frac{b\sinh(a\sqrt{2t})}{a\sinh(b\sqrt{2t})},\quad
 \mathbb ET_{a,b}=(b^2-a^2)/3,\quad
 \operatorname{Var}T_{a,b}=2(b^4-a^4)/45 .
\]
These moments follow by expansion at zero. The clock scales as \(b^2\). The Laplace transforms telescope when a segment is split. Under the original physical law the chance of reaching \(b\) before \(A\) from \(a\) equals \(a/b\). 

With \(r=a/b,\ u=t_{\rm phys}/b^2\), the candidate short-time CDF and long-time survival function are respectively
\[
 F(u)=r^{-1}\sum_{k=0}^\infty \left[
 \operatorname{erfc}\frac{1-r+2k}{\sqrt{2u}}-
 \operatorname{erfc}\frac{1+r+2k}{\sqrt{2u}}\right],\quad
 S(u)=\frac{2}{\pi r}\sum_{n=1}^\infty
 \frac{(-1)^{n+1}\sin(n\pi r)}{n}e^{-n^2\pi^2u/2}.
\]
The image series follows by expanding the denominator of the Laplace transform geometrically. The survival series follows by integrating the upper-boundary flux of the Dirichlet heat kernel over the remaining time, then dividing by \(r\). Both expressions agree in the overlap tested in the probe. For \(K\) retained image terms set \(d=1-r+2K\); the discarded CDF is bounded by
\[
 \frac{4 e^{-d^2/(2u)}}{\sqrt{2\pi u}\,[1-e^{-(2d+2)/u}]} .
\]
This uses the mean-value bound for each erfc difference and a geometric majorant. For \(n\le m\) retained in \(S\), its absolute tail is at most
\[
 \frac{2e^{-(m+1)^2\pi^2 u/2}}
 {\pi r(m+1)[1-e^{-(2m+3)\pi^2u/2}]} .
\]
With a bracketed CDF inverse, switch between \(F\) and \(S\) to avoid tail cancellation; resolve quantiles in probability and time with an explicit tolerance. Steps with \(r\) arbitrarily close to one occur at near-coincident Poisson levels, making a fixed absolute time tolerance unsuitable. For a sampled \(T\), take \(\Delta Y=\sqrt{T}Z\) with fresh \(Z\sim N(0,1)\). Independent increments here refer to successive stopped segments. Cloned daughters share their past segment and use independent future increments. A code that needs physical times must keep the sampled positive durations, rather than infer time from the transverse increment.

### Direct hit-point law without clock inversion

For these terminal sign observables only the transverse coordinate \(Y\) at each relevant level is needed. Its increment to the first upper hit has characteristic function
\[
 D_{a,b}(k)={\cal L}_{a,b}(k^2/2)=
 (b/a)\sinh(a|k|)/\sinh(b|k|).
\]
An equivalent derivation uses the strip Dirichlet Poisson kernel. The conditional density of the transverse displacement is
\[
 f_{a,b}(y)=\frac{\sin\theta}{2a[\cosh(\pi y/b)+\cos\theta]},
 \qquad\theta=\pi a/b .
\]
For example, the Fourier transform of the unconditioned hitting kernel solves \(\partial_{xx}D=k^2 D\), with lower value zero and upper value one. The inverse kernel is the displayed density multiplied by \(a/b\). Integrating the density via \(z=\tanh(\pi y/(2b))\) gives its CDF and quantile:
\[
 F_{a,b}(y)=\tfrac12+\theta^{-1}
\arctan[\tan(\theta/2)\tanh(\pi y/(2b))],\quad
 Q_{a,b}(u)=\frac b\pi
 \log\frac{\sin(\theta u)}{\sin(\theta(1-u))},\quad 0<u<1 .
\]
This is an exactly specified *marked-state marginal* of the physical conditioned segment. In real arithmetic it requires one uniform per crossing. It does not construct a stored Brownian path between crossings. Retain any intermediate first-crossing label by explicitly splitting a segment at \(c\). For close levels the form \(Q=(2b/\pi)\operatorname{atanh}[\tan(\theta(u-1/2))\tan(\pi(b-a)/(2b))]\) avoids subtraction of nearly equal logs; near machine-endpoint uniforms the log-sine form avoids atanh rounding to unity. Exclude exactly zero and one uniforms. Test \(Q(1-u)=-Q(u)\) and \(F(Q(u))=u\) over the registered distances, including tiny positive distances. Store levels in log space to distinguish close events. Flag coalesced floating-point levels if accuracy is insufficient.

## 3. Three routes to the reference profile

Set \(L=-\log p,\ s=\log(a/p),\ s_c=\log(c/p)\). Write \(\phi(s)=\operatorname{Var}^*(H_s)/[w(1-w)]\), where \(H_s\) is the conditional final channel probability given the reactive prefix. For \(p<a<c\), \(H_s=F_{a,c}(Y_{T_a})\) by symmetry. At \(a=p\), \(\phi=0\); for \(a\ge c\), the label is known and \(\phi=1\).

* **One-dimensional harmonic-measure integral.** The normalized variance is
\[
 \phi(s)=2\int_{1/2}^1
     [2F_{a,c}(Q_{p,a}(u))-1]^2\,du .
\]
Evaluate the signed quantity directly using atan2 with \(\sin(\theta/2)\tanh(\pi y/(2c))\) and \(\cos(\theta/2)\) as arguments. The integrand increases from 0 to 1 in this half interval. Composite lower and upper rectangle sums with \(m\) equal panels differ by exactly \(1/m\) in exact arithmetic; local subdivision can be concentrated where the increment is large. This gives a certified quadrature bracket, apart from scalar function evaluation rounding. An adaptive integrator's own error estimate should be identified as such.
* **Physical two-daughter clock identity.** Draw independent \(T=T_{p,a}\), \(U,V\) with law \(T_{a,c}\). Conditional on these clocks, the two terminal transverse values share a zero-mean Gaussian increment of variance \(T\), followed by independent increments of variance \(U,V\). Their sign correlation is \(2\arcsin(\rho)/\pi\). Thus
\[
 \phi(s)=\frac{2}{\pi}\,\mathbb E\!
 \left[\arcsin\left(\frac{T}{\sqrt{(T+U)(T+V)}}\right)\right] .
\]
Its covariance equals \(\operatorname{Var}^*(H_s)\) after changing signs to indicators. \(U,V\) must be distinct draws. A third shared clock or a deterministic replacement produces a different profile.
* **Fourier double integral.** The sine representation of the odd bounded function \(2F_{a,c}(y)-1\) and symmetry of \(Y_{T_a}\) give
\[
 \phi(s)=\frac{2}{\pi^2}\int_0^\infty\!\!\int_0^\infty
 D_{a,c}(k)D_{a,c}(l)
 \frac{D_{p,a}(k-l)-D_{p,a}(k+l)}{kl}\,dk\,dl .
\]
The integrand is nonnegative since \(D\) decreases in \(|k|\). With \(d=c-a>0\), \(D_{a,c}(k)\le(c/a)e^{-d|k|}\) and \(\sup|D'_{p,a}|\le\mathbb E^*|Y_{T_a}|\le\sqrt{(a^2-p^2)/3}\). The contribution outside a square \([0,K]^2\) is therefore at most \(8\sqrt{(a^2-p^2)/3}(c/a)^2 e^{-dK}/(\pi^2 d^2K)\). This is a truncation bound. It does not include the finite-order integration error or cancellation near either axis.

An FP64 test for \(p=1/8,c=1/2\) at \(a=3/16,1/4,3/8\) found \(\phi=0.064122599770,0.150265842045,0.400667478408\) by the one-dimensional route. A different two-dimensional Fourier quadrature agreed within \(10^{-8}\) at all three points. Its 128-to-256-order differences and explicit tail bounds are in the log. Twelve overlaps between the two clock representations agreed within \(4\times10^{-14}\). These are deterministic consistency checks, not confidence intervals or observed splitting variances.

For later production predictions integrate with log-level \(ds=da/a\); beyond \(s_c\) analytically integrate \(\phi=1\). For any \(\lambda>0\) the tail \(\int_{s_c}^L e^{-\lambda(L-s)}ds=(1-e^{-\lambda(L-s_c)})/\lambda\). Monotone \(\phi\) at the endpoints of each log-level cell times its exact positive kernel integral provides lower/upper bounds; substitute bounds on each computed value to propagate its error. Check both \(\lambda=2/(N-1)\) and \((1-1/N)^2\lambda\), respectively used for the channel-fraction and joint-mass variance. With \(r_N=1-1/N\) and \(B(z)=1/N+r_Nz\int_0^L e^{-z(L-s)}\phi(s)\,ds\), predictions for these symmetric channels are \(\operatorname{Var}(\hat w)=B(\lambda)/4\), \(\operatorname{RelVar}(\hat p_j)=e^{L/N}[1+B(r_N^2\lambda)]-1\), and \(\operatorname{RelVar}(\hat p)=e^{L/N}-1\). Distinguish variance from relative variance when labeling axes.

## 4. Neutral level-indexed sampler

Here is a physically implementable sufficient-state sampler for the specified neutral construction. It realizes the relevant hitting kernel, with no physical path supplied between hitting levels.

1. Start \(N\) tagged slots at \((p,0)\) with unset sign. Generate Poisson event depths at rate \(N\) in \(s\in[0,L]\), with independent uniform ordered distinct victim and parent. Use a separate stream for all passage innovations.
2. For a simple reference implementation, propagate all live slots to each event level with independent \(K^*\) draws; split any crossed interval at \(c\). On first reaching \(c\) record the sign of the actual transverse hit. At each event overwrite the victim with a copy of the parent's current stopped state and mark. Branch continuations receive fresh independent innovations, never copied RNG state. Finish propagation to \(B\).
3. An equivalent lazy implementation stores each slot at its most recent requested level. Before copying only advance the parent to the event; discard the victim's unsampled intervening state. Other slots can wait until next needed or until \(B\). Conditional on the event list, semigroup composition and independence of unused innovations give the same joint law on the retained tree, even when it crosses the label interface. For a single sign observable after \(c\) its inherited value suffices. This reduces the number of sampled transitions to order \(N+J\) for \(J\) death marks. It does not mean physical propagation took the same amount of time as an Euler scheme. Report different cost units and clock sampling/score overheads.
4. Record \(J,\hat w,\hat p=r_N^J,\hat p_j=r_N^J\hat w\). Probability and pathway observables must come from the same forest. The physical kill event \(A\) in the strip is absorbed at \(X=0\); the neutral copying marks index levels and must not be equated with physical absorption times along a successful trajectory.

## 5. A time-discrete AMS target on the same strip

Use independent unbiased Gaussian physical increments of variance \(h\) per coordinate. A simple explicit convention checks at grid times: a new \(X\le0\) ends in \(A\), a new \(X\ge1\) ends in \(B\); the first new \(X\ge c\) records the sign of the corresponding new \(Y\), including a jump across both \(c\) and 1 on one step. Scores use the monotone exact **continuum** \(q=x\), clipping the terminal target at one and ignoring the failed endpoint for path maxima. Set the maximum of each failed path to the maximum over its prefix including the initial or cloning location. No wall in \(Y\) or artificial bound on physical lifetime is necessary. With a wall-time or safety cutoff, mark incomplete trajectories and batches explicitly. Continuous first hits between grid observations are not recovered by a linear interpolation unless separately modeled and validated. If a different overshoot rule is registered, rerun matched reference and checks for it.

At each AMS iteration with paths simulated up to absorption, determine the minimal attained maximum. Stop when all paths reach \(B\). Otherwise kill **all** paths tied at this minimum, choose parents independently and uniformly with replacement among strict survivors, copy each parent prefix through its first *strictly* higher sampled score and continue each new suffix with fresh independent noise from that exact overshooting state. Include labels only if they have occurred in the copied prefix. Parent terminal overshoots may land immediately at \(B\). On no strict survivor record \(\hat p=0\) and an undefined normalized pathway share (also a miss), retaining that event in rate and power summaries. The usual survival-product estimator for this grouped update multiplies by \(1-k/N\) when \(k\) particles share the minimum; the single-kill factor and Poisson count distribution need not apply here. The atom at initial level and cloned overshooting branchpoints can give genuine ties even with Gaussian updates. Do not add random score jitter or keep one tie arbitrarily; validate the registered discrete algorithm for its actual estimator and report tied group sizes and overshoots.

The grid first-exit target \(p_h\) is generally different from \(p\), although the conditional grid-label share is still exactly \(1/2\) by transverse symmetry. The discrete longitudinal committor is monotone by coupling physical Gaussian increments; a strictly monotone change of score leaves comparisons and ties unchanged. This benchmark detects level-overshoot/time-discretization effects. It does not isolate tangential errors in a computed multidimensional committor. Use an independent high-accuracy calculation for \(p_h\) if bias relative to the grid target is claimed. For example the integral equation uses outer constants \(u_h(x)=0\) for \(x\le0\), \(u_h(x)=1\) for \(x\ge1\) and otherwise \(u_h(x)=\mathbb E u_h(x+\sqrt h Z)\), on a finite **physical** interval only; study quadrature and grid refinement. A solver residual alone is insufficient.

As a coarse analytic check, let \(d_h=\sqrt{2h/\pi}\). The conditional mean Gaussian overshoot beyond either end, for a fixed interior pre-exit location, is at most \(d_h\) (the mean excess of a normal above a nonnegative threshold decreases in that threshold). The grid-exit martingale identity reads \(p=p_h(1+\bar O_B)-(1-p_h)\bar O_A\), hence \(p/(1+d_h)\le p_h\le(p+d_h)/(1+d_h)\). The step-index stopping time has a geometric tail at fixed \(h\) because from every interior state a step outside has uniformly positive probability. This justifies optional stopping in the first-moment identity. The bound is not a sharp discretization correction.

## 6. Decision and limitations

Use the strip as primary model. It satisfies the continuous absorbed diffusion and exact-score framework, has an explicit sign payoff, and admits physically independent routes to the commitment reference. If the production sampler uses the one-uniform strip kernel, require a different reference route (at least Fourier quadrature, and preferably a BES clock check). If it uses the BES clock, the one-dimensional harmonic integral is an efficient independent reference. Frozen sample sizes, seeds, tolerances, cross-run replication and final comparisons remain T03/T07 and production-gate work.

The initially considered half-line model has \(\mathcal L_X=\partial_{xx}\), killing at independent exponential rate one, terminal boundary 0, \(q=e^x\), and reactive drift 2 with Brownian variance rate 2. Its upper passage over distance \(d\) has inverse-Gaussian mean \(d/2\), shape \(d^2/2\). The score jumps to zero on entry to the cemetery. It would require an explicit extension of the baseline assumptions; the strip avoids that issue. Neither model establishes a universal equivalence with finite-step physical AMS. The proposed primary diffusion controls only moving the first-crossing section in a separable symmetric system.
