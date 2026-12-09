"""Small population verification. Standard library only; no production imports or seeds.

Count-state law is propagated by uniformization, independently of the pair
covariance proof. Sum Poisson terms until the omitted mass is below 2e-15.
Predeclared absolute tolerance on unit-scale moments: 2e-13.
"""

from collections import defaultdict
from math import ceil, comb, exp, expm1, fsum, log1p


def binomial(n, w):
    return [comb(n, k) * w**k * (1 - w)**(n - k) for k in range(n + 1)]


def uniformize(distribution, n, w, reveal, duration):
    # The state counts three types: undecided, label one, label zero.
    rate = n * (1 + reveal)

    def transition(law):
        result = defaultdict(float)
        for state, mass in law.items():
            counts = (state[0], state[1], n - sum(state))
            rates = defaultdict(float)
            for victim in range(3):
                for parent in range(3):
                    if victim != parent:
                        new = list(counts)
                        new[victim] -= 1
                        new[parent] += 1
                        jump = counts[victim] * counts[parent] / (n - 1)
                        if jump:
                            rates[tuple(new[:2])] += jump
            if counts[0] and reveal:
                rates[counts[0] - 1, counts[1] + 1] += counts[0] * reveal * w
                rates[counts[0] - 1, counts[1]] += counts[0] * reveal * (1 - w)
            rates[state] += rate - sum(rates.values())
            for target, value in rates.items():
                result[target] += mass * value / rate
        return result

    term = exp(-rate * duration)
    poisson_terms = [term]
    mixed = defaultdict(float)
    for step in range(300):
        for state, mass in distribution.items():
            mixed[state] += term * mass
        if 1 - fsum(poisson_terms) < 2e-15:
            return mixed
        distribution = transition(distribution)
        term *= rate * duration / (step + 1)
        poisson_terms.append(term)
    raise RuntimeError("Uniformization exceeded the predetermined cap")


def check_moments(name, law, n, w, expected):
    terminal = defaultdict(float)
    for (undecided, ones), mass in law.items():
        for new_ones, probability in enumerate(binomial(undecided, w)):
            terminal[(ones + new_ones) / n] += mass * probability
    observed = fsum(p * (f - w)**2 for f, p in terminal.items())
    assert abs(fsum(terminal.values()) - 1) < 2e-13
    assert abs(fsum(f * p for f, p in terminal.items()) - w) < 2e-13
    assert abs(observed - expected) < 2e-13
    print(f"{name:<19} N={n} enumeration={observed:.13g} theory={expected:.13g}")


def sharp_factor(n, depth):
    return 1 / n - (1 - 1 / n) * expm1(-2 * depth / (n - 1))


def minimal_population(relvar, target, upper):
    lo, hi = 1, max(2, upper)
    assert relvar(hi) <= target
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if relvar(mid) <= target:
            hi = mid
        else:
            lo = mid
    return hi


def main():
    w = 0.3
    horizon, depth, reveal = 1.7, 1.19, 0.83
    for n in (2, 3, 5):
        sharp = {(0, k): mass for k, mass in enumerate(binomial(n, w))}
        law = uniformize(sharp, n, w, 0, depth)
        check_moments("sharp reveal", law, n, w, w * (1 - w) * sharp_factor(n, depth))
        # Phi(s)=1-exp(-reveal*s) before the terminal forced reveal.
        law = uniformize({(n, 0): 1}, n, w, reveal, horizon)
        lam = 2 / (n - 1)
        integral = (-expm1(-lam * horizon) / lam
                    - (exp(-reveal * horizon) - exp(-lam * horizon)) / (lam - reveal))
        variance = w * (1 - w) * (1 + 2 * integral) / n
        check_moments("Markov reveal", law, n, w, variance)
        law = uniformize({(n, 0): 1}, n, w, 0, horizon)
        check_moments("terminal reveal", law, n, w, w * (1 - w) / n)

    epsilon, depth, w = 0.5, 4000, 0.5
    horizon = depth + 1
    probability_n = ceil(horizon / log1p(epsilon**2))
    a = (1 - w) / w
    relative_variance = lambda n: a * sharp_factor(n, depth)
    required = minimal_population(relative_variance, epsilon**2,
                                  ceil(a * (1 + 2 * depth) / epsilon**2))
    print(f"fixed epsilon: L={horizon} depth={depth} eps={epsilon} w={w} N_prob={probability_n} "
          f"N_mech={required} relvar[N-1,N]={relative_variance(required-1):.9g},"
          f"{relative_variance(required):.9g}")
    print("triangular array: n, N_prob, N_mech, actual ratio, extrapolated ratio")
    for scale in (100, 1000, 10000):
        w, horizon = 1 / scale, scale**2
        probability_n = ceil(horizon / log1p(epsilon**2))
        reveal_probability = epsilon**2 * w / 4
        depth = horizon - 1
        a = (1 - w) / w
        # Independent reveal at s=1 with probability c, otherwise only at L.
        def relative_variance(n):
            return a * ((1 - reveal_probability) / n
                        + reveal_probability * sharp_factor(n, depth))
        required = minimal_population(relative_variance, epsilon**2,
                                      ceil(2 * a / epsilon**2))
        extrapolated = a * (1 + 2 * reveal_probability * depth) / horizon
        print(f"{scale:5d} {probability_n:10d} {required:7d} "
              f"{required / probability_n:.8g} {extrapolated:.8g}")
        assert required < probability_n


if __name__ == "__main__":
    main()
