"""Post-blind deterministic checks of specific Day 1 statements, independent of workstream code."""

from fractions import Fraction as F
from math import asin, exp, expm1, log, pi, sqrt
import json
from scipy.integrate import quad
from scipy.special import erfcx, log_ndtr


def quartic_reference(D):
    # Quadratic V=-x*x/2, left=-2, start=-1, crest=0, right=1, bif=-sqrt(D).
    # Compute D*T times the *Brownian* reference depth, integrating in y=log(1/|x|).
    T=-log(D)/2
    sa, sb = log_ndtr(-2/sqrt(D)),log_ndtr(1/sqrt(D))
    def log_measure(x):
        lq=log_ndtr(x/sqrt(D))
        return lq+log(-expm1(sa-lq))-sb-log(-expm1(sa-sb))
    def integrand(y):
        u=exp(-y)
        mills=sqrt(2/pi)/erfcx(u/sqrt(2*D))
        finite_left=-expm1(sa-log_ndtr(-u/sqrt(D)))
        return (2/pi)*T*asin(min(1,y/T))*u*sqrt(D)*mills/finite_left
    value=quad(integrand,0,T,epsabs=1e-11,epsrel=1e-11)[0] - D*T*log_measure(-sqrt(D))
    return {"D":D, "D_T_Lambda_free":value,"asymptotic_limit":1/(2*pi),
            "relative_error":abs(value*2*pi-1)}


def remaining_budget_checks():
    # Unconditional equal-budget integer misses for C=6 with m=floor(6/(k+1)).
    objective={k:(1-F(1,5)*(1-(1-F(3,20))**k))**(6//(1+k)) for k in range(1,6)}
    best=min(objective,key=objective.get)
    assert best==5
    no_pre=(1-F(1,2)*F(1,2))**2
    pre=F(1,4)+F(3,4)*no_pre
    assert (no_pre,pre)==(F(9,16),F(43,64))
    # Two-channel rare clone coefficient without using the production formula.
    out=[]
    for j in range(2,8):
        rare=F(1,10**j)
        common=F(1,2)
        w=rare/(rare+common)
        terms=[(F(1,2), rare, 1-w), (F(1,2), common, -w)]
        within=sum(prob*r*(1-r)*g*g for prob,r,g in terms)
        between=sum(prob*r*r*g*g for prob,r,g in terms)
        out.append(float(rare*within/between))
    assert abs(out[-1]-.5)<1e-6
    return {"integer_best_k":best,"best_m":6//(1+best),
            "budget_miss_no_pre":str(no_pre),"budget_miss_one_pre":str(pre),
            "rare_within_between_scaled":out}


if __name__=='__main__':
    q=[quartic_reference(D) for D in (1e-4,1e-8,1e-16,1e-32,1e-64)]
    assert q[-1]["relative_error"]<.001 and all(a["relative_error"]>b["relative_error"] for a,b in zip(q,q[1:]))
    print(json.dumps({"brownian_reference_only":q, "budget":remaining_budget_checks()},indent=2))
