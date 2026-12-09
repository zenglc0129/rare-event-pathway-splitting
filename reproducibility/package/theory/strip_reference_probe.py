"""T01 deterministic checks of a candidate reference. No production samples or seeds."""

from math import atan2, cos, erfc, exp, log, pi, sin, sqrt, tanh

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre


def y_quantile(u, a, b):
    """Transverse displacement at first upper hit conditional on that hit."""
    theta = pi*a/b
    return b/pi*(log(sin(theta*u))-log(sin(theta*(1-u))))


def signed_future(y, a, b):
    theta = pi*a/b
    return 2/theta*atan2(sin(theta/2)*tanh(pi*y/(2*b)), cos(theta/2))


def phi_harmonic(p, a, c):
    if a >= c:
        return 1.0, 0.0
    if a == p:
        return 0.0, 0.0
    value, error = quad(lambda u: signed_future(y_quantile(u,p,a),a,c)**2,
                        0.5, 1, epsabs=2e-12, epsrel=2e-12, limit=160)
    return 2*value, 2*error


def transform(k, a, b):
    k = np.abs(k)
    # sinh(a*k)/sinh(b*k) in a stable exponential form, including the diagonal.
    ratio = np.ones_like(k)
    np.divide(-np.expm1(-2*a*k), -np.expm1(-2*b*k), out=ratio, where=k>0)
    return np.where(k==0, 1., b/a*np.exp(-(b-a)*k)*ratio)


def phi_fourier(p, a, c, order, cutoff):
    x, weights = roots_legendre(order)
    k = (1+x)*cutoff/2
    weights = weights*cutoff/2*transform(k,a,c)/k
    kernel = transform(k[:, None]-k[None,:],p,a)-transform(k[:,None]+k[None,:],p,a)
    result = 2/pi**2*float(weights @ kernel @ weights)
    tail = 8*sqrt((a*a-p*p)/3)*(c/a)**2*exp(-(c-a)*cutoff)
    tail /= pi**2*(c-a)**2*cutoff
    return result, tail


def clocks_cdf(u, r):
    # Independent representations evaluated only in their common convergence region.
    image = sum(erfc((1-r+2*k)/sqrt(2*u))-erfc((1+r+2*k)/sqrt(2*u))
                for k in range(16))/r
    spectral = 1-2/(pi*r)*sum((-1)**(n+1)*sin(n*pi*r)*exp(-n*n*pi*pi*u/2)/n
                              for n in range(1,80))
    return image, spectral


def main():
    for r in (.125,.4,.9,.99):
        for u in (.12,.2,.35):
            image, spectral = clocks_cdf(u,r)
            assert abs(image-spectral)<4e-14
    print("image vs spectral BES(3) clock CDF: 12 overlap checks <4e-14")
    p, c = 1/8, 1/2
    for a in (p, 3/16, 1/4, 3/8, c):
        value, quad_err = phi_harmonic(p,a,c)
        if p<a<c:
            cutoff=28/(c-a)
            coarse, _ = phi_fourier(p,a,c,128,cutoff)
            fine, tail = phi_fourier(p,a,c,256,cutoff)
            assert abs(value-fine)<1e-8 and abs(coarse-fine)<1e-8
            print(f"a={a:.4f} phi={value:.12f} quad_err_est={quad_err:.2g} "
                  f"fourier={fine:.12f} order_shift={fine-coarse:.2g} "
                  f"fourier_tail_bound={tail:.2g}")
        else:
            print(f"a={a:.4f} phi={value:.12f} endpoint (analytic)")
    print("No production experiment or timing benchmark was performed.")


if __name__ == "__main__":
    main()
