"""Compare the clipped stationary point with constrained scalar minimization."""
from fractions import Fraction
from math import exp, isclose, log, sqrt

from scipy.optimize import minimize_scalar


def continuous_allocation(C, c0, a, within, between):
    upper = (C - c0) / a
    if upper < 1:
        return None
    stationary = sqrt(c0 * within / (a * between))
    return min(upper, max(1., stationary))


def check():
    pi = Fraction(1,2)
    r, other = Fraction(1,1000), Fraction(1,2)
    p0, b2 = (1-pi)*other, (1-pi)*other**2
    ratio=(p0**2*(1-r)+pi*r*(p0-b2))/(r*(p0**2+pi*b2))
    assert ratio == 500
    for C,c0,expected in [(1,1,None),(2,1,1),(6,1,5),(100,1,sqrt(500)),(100,.0001,1)]:
        actual = continuous_allocation(C,c0,1,float(ratio),1)
        if expected is None:
            assert actual is None
        else:
            assert isclose(actual,expected,rel_tol=1e-12)
            upper=C-c0
            objective=lambda k:(float(ratio)/k+1)*(c0+k)/C
            candidates=[1.,upper]
            if upper>1:
                fit=minimize_scalar(objective, bounds=(1,upper), method="bounded")
                assert fit.success
                candidates.append(fit.x)
            optimum=min(candidates,key=objective)
            assert isclose(objective(optimum),objective(actual),rel_tol=1e-12)
        print("budget",C,"root setup",c0,"surrogate optimum",actual)
    assert min(range(1,6),key=lambda k:(500/k+1)*(1+k)/6) == 5
    w=.03
    critical=log(20)/w
    eff=(99+.7)**2/(99+.7**2)
    assert critical<eff<100 and exp(-eff*w)<.05
    print("coefficient ratio",ratio,"raw Kish threshold",critical,"attainable real value",eff)


if __name__=="__main__":
    check()
