"""Neutral labelled-slot generator for first/second moments of r**K times channel fraction.

Fixed design: N=2,3,4; w=.3; L=1.7; sharp reveal at .51, gradual
rate .83 with terminal completion, or terminal reveal only. Binary64 CPU.
Tolerance 2e-12 absolute for masses/means and both relative variances.
No production imports, sampling, fitting or random seeds.
"""

import itertools
import math
import platform

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import expm_multiply


LENGTH = 1.7
REVEAL_AT = 0.51
GRADUAL_RATE = 0.83
WEIGHT = 0.3
TOLERANCE = 2e-12
UNDECIDED = -1


def operations(n, states, index, mark_weight, reveal_rate):
    """Backward marked generator, including every copy of an identical type."""
    transitions = np.zeros((len(states), len(states)))
    for row, state in enumerate(states):
        for victim in range(n):
            for parent in range(n):
                if parent == victim:
                    continue
                after = list(state)
                after[victim] = state[parent]
                transitions[row, index[tuple(after)]] += mark_weight / (n - 1)
                transitions[row, row] -= 1 / (n - 1)
            if state[victim] == UNDECIDED and reveal_rate:
                for label, probability in ((0, 1 - WEIGHT), (1, WEIGHT)):
                    after = list(state)
                    after[victim] = label
                    transitions[row, index[tuple(after)]] += reveal_rate * probability
                transitions[row, row] -= reveal_rate
    return csr_matrix(transitions)


def reveal_matrix(states, index):
    """Sum over every terminal labelling of the undecided slots."""
    reveal = np.zeros((len(states), len(states)))
    for row, state in enumerate(states):
        undecided = [i for i, value in enumerate(state) if value == UNDECIDED]
        for labels in itertools.product((0, 1), repeat=len(undecided)):
            after = list(state)
            for slot, label in zip(undecided, labels):
                after[slot] = label
            ones = sum(labels)
            probability = WEIGHT**ones * (1 - WEIGHT)**(len(undecided) - ones)
            reveal[row, index[tuple(after)]] += probability
    return reveal


def reference_variance(n, model, clock_multiplier):
    scaled_lambda = 2 * clock_multiplier / (n - 1)
    if model == "sharp":
        integral = -math.expm1(-scaled_lambda * (LENGTH - REVEAL_AT)) / scaled_lambda
    elif model == "gradual":
        def integrand(s):
            return math.exp(-scaled_lambda * (LENGTH - s)) * -math.expm1(-GRADUAL_RATE * s)
        integral = quad(integrand, 0, LENGTH, epsabs=1e-14, epsrel=1e-13)[0]
    else:
        integral = 0
    return 1 / n + (1 - 1 / n) * scaled_lambda * integral


def evaluate(n, model):
    states = list(itertools.product((UNDECIDED, 0, 1), repeat=n))
    index = {state: row for row, state in enumerate(states)}
    all_unknown = index[(UNDECIDED,) * n]
    reveal = reveal_matrix(states, index)
    terminal_fraction = np.array([state.count(1) / n for state in states])
    # The terminal conditional average is computed after squaring each realised
    # fraction, so unresolved slots still contribute their full sampling noise.
    terminal = reveal @ np.stack(
        [np.ones(len(states)), terminal_fraction, terminal_fraction**2], axis=1
    )
    r = 1 - 1 / n
    observations = []
    for theta in (1, r, r**2):
        rate = GRADUAL_RATE if model == "gradual" else 0
        generator = operations(n, states, index, theta, rate)
        if model == "sharp":
            after_reveal = expm_multiply((LENGTH - REVEAL_AT) * generator, terminal)
            result = expm_multiply(REVEAL_AT * generator, reveal @ after_reveal)
        else:
            result = expm_multiply(LENGTH * generator, terminal)
        observations.append(result[all_unknown])

    p = math.exp(-LENGTH)
    mass, mean, moment2 = observations[0]
    weighted_mass, weighted_mean, _ = observations[1]
    sq_weight_mass, _, joint_moment2 = observations[2]
    rel_w = moment2 / WEIGHT**2 - 1
    rel_joint = joint_moment2 / (p * WEIGHT)**2 - 1
    a = (1 - WEIGHT) / WEIGHT
    rel_w_theory = a * reference_variance(n, model, 1)
    rel_joint_theory = math.exp(LENGTH / n) * (1 + a * reference_variance(n, model, r**2)) - 1
    for observed, expected in [
        (mass, 1), (mean, WEIGHT), (weighted_mass, p), (weighted_mean, p * WEIGHT),
        (sq_weight_mass, p**2 * math.exp(LENGTH / n)),
        (rel_w, rel_w_theory), (rel_joint, rel_joint_theory),
    ]:
        if abs(observed - expected) > TOLERANCE:
            raise ArithmeticError(f"{n=} {model=} {observed=} {expected=}")
    return rel_w, rel_joint, abs(rel_w - rel_w_theory), abs(rel_joint - rel_joint_theory)


if __name__ == "__main__":
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    print(f"L={LENGTH}, w={WEIGHT}, sharp_at={REVEAL_AT}, reveal_rate={GRADUAL_RATE}, tol={TOLERANCE}")
    print("N profile     relvar_w       relvar_joint    abs_err_w abs_err_joint")
    for population in (2, 3, 4):
        for profile in ("terminal", "sharp", "gradual"):
            vw, vj, ew, ej = evaluate(population, profile)
            print(f"{population} {profile:9s} {vw:13.10f} {vj:14.10f} {ew:.3e} {ej:.3e}")
