"""Finite enumerations for the JCP Day 1 PRD and allocation audit. No random draws."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb, exp, log, log1p


def scalar_trace_example():
    # Integrate the absorbed scalar martingale analytically between interfaces.
    reach = F(1, 4) / F(3, 4)
    weights_and_hits = defaultdict(F)
    weights_and_hits[0, False] += 1 - reach
    for target, clones in ((True, 1), (False, 2)):
        for n in range(clones + 1):
            chance = comb(clones, n) * F(3, 4) ** n * F(1, 4) ** (clones - n)
            weights_and_hits[F(n, clones), target and n > 0] += reach * chance / 2
    assert sum(weights_and_hits.values()) == 1
    assert sum(v * w for (w, _), v in weights_and_hits.items()) == F(1, 4)
    assert sum(v * w for (w, hit), v in weights_and_hits.items() if hit) == F(1, 8)
    event = weights_and_hits[F(1, 2), False]
    assert event == F(1, 16) and weights_and_hits[F(1, 2), True] == 0
    print(f"scalar trace: per-root atom={event}, six-root atom={event**6}, "
          f"conditional miss=1, claimed exp bound={exp(-3):.12g}")


def neutral_independent_roots():
    # Survive to middle with probability 1/2; assign fair H, then two half-weight daughters.
    # At B, independent terminal labels conditional on H, with chance 1/4 or 3/4.
    # Reaction from the middle has probability 1/2 independently of H.
    bins = defaultdict(F)
    bins[0, False] = F(1, 2)
    for h in (F(1, 4), F(3, 4)):
        outcomes = ((0, False, F(1, 2)), (1, False, (1 - h)/2), (1, True, h/2))
        for (n1, j1, p1), (n2, j2, p2) in product(outcomes, repeat=2):
            bins[n1 + n2, j1 or j2] += p1*p2/4
    assert sum(bins.values()) == 1
    tested = 0
    for n1, n2 in product(range(3), repeat=2):
        miss = F(1)
        for n in (n1, n2):
            miss *= bins[n,False] / (bins[n,False] + bins[n,True])
        assert miss <= F(1,2)**((n1>0)+(n2>0))
        tested += 1
    assert bins[2,False] / (bins[2,False]+bins[2,True]) == F(5,16)
    print(f"neutral independent roots: {tested} W-atoms checked; "
          "two related leaves miss with probability 5/16")


def neutral_batch():
    # Three roots of equal initial weight, Bernoulli middle survival, uniform multinomial
    # middle parents, independent Bernoulli final survival, unresampled B leaves.
    # Marginalizing the hidden mark H (1/4 or 3/4), shared by sisters, is exact.
    n = 3
    totals, misses = defaultdict(F), defaultdict(F)
    for first in product((0,1), repeat=n):
        survivors = [i for i, keep in enumerate(first) if keep]
        s = len(survivors)
        if not s:
            totals[(0,)*n] += F(1,2**n)
            misses[(0,)*n] += F(1,2**n)
            continue
        for parents in product(survivors, repeat=n):
            for last in product((0,1), repeat=n):
                counts = [sum(keep for p, keep in zip(parents,last) if p==i) for i in range(n)]
                atom = tuple(F(s*c,n*n) for c in counts)
                prob = F(1, 2**(2*n)*s**n)
                miss = prob
                for c in counts:
                    miss *= ((F(1,4)**c) + (F(3,4)**c))/2
                totals[atom] += prob
                misses[atom] += miss
    assert sum(totals.values()) == 1
    strict = 0
    for atom, mass in totals.items():
        bound = F(1,2) ** sum(w>0 for w in atom)
        assert misses[atom]/mass <= bound
        strict += misses[atom]/mass < bound
    print(f"neutral batch N=3: {len(totals)} W-atoms checked, {strict} strict inequalities")


def allocation():
    r, pi = F(1, 10**8), F(1, 2)
    other = F(1, 2)
    p = pi*r + (1-pi)*other
    w = pi*r/p
    within = (1-w)**2*pi*r*(1-r) + w*w*(1-pi)*other*(1-other)
    between = (1-w)**2*pi*r*r + w*w*(1-pi)*other**2
    # p^-2 cancels. The old normalized coefficient is 1 and the corrected one is 1/2.
    assert abs(r*within/between - F(1,2)) < F(1,10**7)
    print(f"allocation: r*(within/between)={float(r*within/between):.12g} at r=1e-8")
    # c0=tilde_pi*c1=1, C=6, pi=1/5, r=3/20. The sign convention is positive
    # below the continuous optimum. All finite-budget miss comparisons use rationals.
    def derivative_numerator(k):
        q = (17/20)**k
        psi = -log1p(-(1-q)/5)
        return -log(17/20)*q/(4+q)*(1+k) - psi
    assert derivative_numerator(3)>0>derivative_numerator(4)
    scores = {k:(1-F(1,5)*(1-F(17,20)**k))**(6//(1+k)) for k in range(1,6)}
    assert min(scores,key=scores.get) == 5
    print("integer budget: continuous optimum in (3,4); joint optimum (m,k)=(1,5)")


def proxy_and_edges():
    # With F(u)=u-u^2/2, stable evaluation avoids subtractive cancellation at tiny w.
    from decimal import Decimal as D, localcontext
    with localcontext() as ctx:
        ctx.prec=60
        w, phi, levels = D("1e-12"), D("0.2"), 100
        a = w + phi*(1-w)
        u = a
        for _ in range(levels):
            u -= u*u/2
        root_hit=(w/a)*u
        proxy_exponent=2*w/(phi*levels)
        exponent_ratio=-(1-root_hit).ln()/proxy_exponent
        assert exponent_ratio < 1
        print(f"nonsharp GW: exact/proxy negative log miss={exponent_ratio:.12f}")
    assert log(1/0.05) > 1 and exp(-1) > 0.05
    # Bifurcation at stage start vs after one independent BM survival step.
    # N=k=2, w=1/2, one unresampled terminal thinning. Pre-stage emptiness matters.
    no_pre = (1-F(1,2)*F(1,2))**2
    one_pre = F(1, 4)+(1-F(1,4))*no_pre
    assert one_pre == F(43,64)
    print("unconditional batch miss with zero/one pre-stages: 9/16 vs 43/64 "
          "(start-of-stage independent marks under SI)")


if __name__ == "__main__":
    scalar_trace_example()
    neutral_independent_roots()
    neutral_batch()
    allocation()
    proxy_and_edges()
