"""D1-A3 deterministic CPU FP64 diagnostics for the original S3 and S5 claims."""
import math
import platform
from datetime import datetime, timezone

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.special import erfcx, gamma, log_ndtr


def crest_diagnostics(noise):
    # Exact scale function for V=-x^2/2 on (-2,2), x0=-1, b=-sqrt(D).
    sd = math.sqrt(noise)
    t = math.log(1 / sd)
    left = log_ndtr(-2 / sd)

    def log_integral(x):
        upper = log_ndtr(x / sd)
        return upper + math.log1p(-math.exp(left - upper))

    norm = log_integral(2)
    depth = norm - log_integral(-1)
    after = norm - log_integral(-sd)

    def integrand(a):
        x = -math.exp(-a)
        tail_adj = -math.expm1(left - log_ndtr(x / sd))
        dlogq = math.sqrt(2 / math.pi) / (sd * erfcx(-x / (sd * math.sqrt(2))) * tail_adj)
        return (2 / math.pi) * math.asin(a / t) * dlogq * (-x)

    lam = after + quad(integrand, 0, t, epsrel=1e-10)[0]
    # Use the exact erfcx numerator to avoid adding two numbers of order 1/D.
    tail_adj = -math.expm1(left - log_ndtr(-1 / sd))
    launch_coef = 0.5 * erfcx(1 / (sd * math.sqrt(2))) * tail_adj * math.exp(-norm) / sd
    return lam * math.log(depth) / depth, launch_coef, noise * t**2


def local_moment(mu, z):
    # Moment of s=z*t after scaling the parabolic cylinder integral.
    def integral(order):
        return quad(lambda s: s**order * math.exp(-s - (s / z)**2 / 2),
                    0, np.inf, epsabs=2e-12, epsrel=2e-12)[0]
    return integral(mu) / integral(0)


def check():
    print("UTC", datetime.now(timezone.utc).isoformat())
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__)
    target = 2 / math.pi
    for d in [1e-3, 1e-8, 1e-16, 1e-32]:
        ratio, coef, epsilon = crest_diagnostics(d)
        print(f"D={d:.0e} Brownian Lambda*log(L)/L={ratio:.10g} "
              f"launch coefficient={coef:.10g} quartic DT^2={epsilon:.7g}")
    assert abs(ratio-target) < .015
    assert abs(coef-1/math.sqrt(2*math.pi)) < 1e-10
    for mu in [.5, 1, 2]:
        m = local_moment(mu, 1.2)
        enhancement = (gamma(1+mu) / m)**2
        far = local_moment(mu, 1000) / gamma(1+mu)
        print(f"mu={mu:.1f} K(z_b=1.2)={enhancement:.12g} far_scaled={far:.12g}")
        assert enhancement > 1
        assert abs(far - (1-mu*(mu+3)/2e6)) < 1e-9
    covariance = np.diag([1., 2., 2.])
    eig, vec = np.linalg.eigh(covariance)
    top = vec[:, eig == eig[-1]]
    assert top.shape[1] == 2
    assert np.allclose(top.T @ np.array([1., 0., 0.]), 0)
    print("uncoupled repeated bath eigenvalue: top rank", top.shape[1])
    print("PASS deterministic diagnostics; quartic path comparison is analytic.")


if __name__ == "__main__":
    check()
