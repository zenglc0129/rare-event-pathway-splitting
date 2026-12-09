"""Deterministic strip-tail and exact-profile integration checks, independent of data."""

import csv
from math import exp, expm1, log, pi
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from strip_reference import phi_high, upper_tail


def sharp_profile_integral(length, remaining, rate):
    # For tiny rates directly integrating the exponential avoids 1-exp cancellation.
    return quad(lambda s: exp(-rate * (length - s)), length - remaining, length,
                epsabs=2e-13, epsrel=5e-14)[0]


def main():
    largest_scaled_error = 0.0
    for length in (1e-8, -log(.125), 4001.):
        for fraction in (0., 1e-8, .25, 1. - 1e-8, 1.):
            remaining = length * fraction
            for n in (2, 35, 70, 512, 27813):
                r = 1. - 1. / n
                for rate in (2. / (n - 1), 2. * r**2 / (n - 1)):
                    mapped = remaining * quad(lambda u: exp(-rate * remaining * u),
                                               0., 1., epsabs=2e-13, epsrel=5e-14)[0]
                    exact = -expm1(-rate * remaining) / rate
                    direct = sharp_profile_integral(length, remaining, rate)
                    scale = max(1., abs(exact))
                    error = max(abs(mapped - exact), abs(direct - exact)) / scale
                    largest_scaled_error = max(largest_scaled_error, error)
    assert largest_scaled_error < 1e-11, largest_scaled_error
    print('150 sharp cases (terminal, near endpoints, launch), largest scaled quadrature error',
          largest_scaled_error)
    p = .125
    for f in (.25, .75):
        c = p**(1 - f)
        theta = pi * p / c
        for eta in (0., .18, 1.):
            # Explicit conditional upper-edge harmonic density, integrating in physical space.
            def density(y):
                t = np.exp(-pi * abs(y) / c)
                return np.sin(theta) / p * t / (1. + t*t + 2. * np.cos(theta) * t)
            physical = quad(density, eta, np.inf, epsabs=1e-14, epsrel=1e-13)[0]
            tail = float(upper_tail(eta, p, c))
            assert abs(physical - tail) < 5e-14
            sc = log(c / p)
            s = np.array([0., sc / 4096., sc / 2., sc * (1 - 1/4096.), sc, -log(p)])
            profile = phi_high(p, c, eta, s, 192)
            assert np.all(np.diff(profile) >= -1e-8) and profile[0] == 0. and profile[-1] == 1.
            print('f eta w physical-integral abs-error endpoint-profile',
                  f, eta, tail, abs(physical - tail), profile[[0,-1]].tolist())
    root = Path(__file__).parent
    with (root / 'budget_predictions.csv').open(encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row['N']) for row in rows] == [35,70]
    for row in rows:
        rv = float(row['rv_w'])
        assert float(row['rv_w_lo']) <= rv <= float(row['rv_w_hi'])
        assert abs(float(row['var_w']) - float(row['w'])**2*rv) < 1e-16
        assert float(row['rv_p']) <= .25**2
    assert float(rows[0]['rv_w_lo']) > .25**2 >= float(rows[1]['rv_w_hi'])
    print('budget 35/70 on opposite certified sides of squared target; primary raw variances consistent')


if __name__ == '__main__':
    main()
