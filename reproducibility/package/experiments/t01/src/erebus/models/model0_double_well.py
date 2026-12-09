"""Model 0: 1D double-well potential for baseline SDE and committor verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import mpmath as mp
import numpy as np
from scipy import integrate, sparse
from scipy.sparse.linalg import spsolve

from erebus.utils.logging_manifest import make_rng


@dataclass(frozen=True)
class Model0PDEResult:
    """Result of 1D Finite-Difference Backward Kolmogorov committor solve."""

    x: np.ndarray
    q: np.ndarray
    D: float
    a: float
    b: float
    h: float
    peclet_h: float
    scheme: str
    residual_linf: float


@dataclass(frozen=True)
class Model0SimResult:
    """Result of CPU FP64 Euler-Maruyama Monte Carlo simulation for Model 0."""

    x0: float
    D: float
    dt: float
    n_traj: int
    n_hit_A: int
    n_hit_B: int
    n_truncated: int
    committor_est: float
    se: float
    ci95_wilson: tuple[float, float]
    mean_steps: float
    total_sde_steps: int
    total_force_evals: int


def potential_u0(x: np.ndarray | float) -> np.ndarray | float:
    """1D double-well potential U_0(x) = (x^2 - 1)^2."""
    x_sq = np.square(x) if isinstance(x, np.ndarray) else x * x
    return (x_sq - 1.0) ** 2


def grad_u0(x: np.ndarray | float) -> np.ndarray | float:
    """Derivative U_0'(x) = 4 x (x^2 - 1)."""
    return 4.0 * x * (x * x - 1.0)


def drift_u0(x: np.ndarray | float) -> np.ndarray | float:
    """Overdamped Langevin drift -U_0'(x) = -4 x (x^2 - 1)."""
    return -grad_u0(x)


def wilson_ci_95(k_success: int, n_total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if n_total <= 0:
        return (0.0, 1.0)
    p = k_success / n_total
    z2 = z * z
    denom = 1.0 + z2 / n_total
    center = (p + z2 / (2.0 * n_total)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) + z2 / (4.0 * n_total)) / n_total)
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def _bernoulli(z: np.ndarray) -> np.ndarray:
    """Numerically stable Bernoulli function B(z) = z / (exp(z) - 1)."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z, dtype=np.float64)
    small = np.abs(z) < 1e-8
    zs = z[small]
    out[small] = 1.0 - 0.5 * zs + (zs * zs) / 12.0 - (zs**4) / 720.0
    zl = z[~small]
    # Avoid overflow for large positive zl: B(zl) -> 0 exponentially
    pos_big = zl > 700.0
    res = np.empty_like(zl)
    res[pos_big] = 0.0
    neg_big = zl < -700.0
    res[neg_big] = -zl[neg_big]
    mid = ~(pos_big | neg_big)
    zm = zl[mid]
    res[mid] = zm / np.expm1(zm)
    out[~small] = res
    return out


def committor_quadrature(
    x: np.ndarray | float,
    D: float,
    a: float = -0.8,
    b: float = 0.8,
    method: Literal["scipy", "mpmath"] = "scipy",
    dps: int = 50,
) -> np.ndarray | float:
    """Exact 1D committor q_0*(x) via quadrature on [a, b].

    Solves -U_0'(x) q'(x) + D q''(x) = 0 with q(a) = 0, q(b) = 1:
        q_0*(x) = int_a^x exp(U_0(z)/D) dz / int_a^b exp(U_0(z)/D) dz.
    """
    if D <= 0.0:
        raise ValueError(f"Diffusion D must be positive, got {D}")
    if not (a < b):
        raise ValueError(f"Require a < b, got a={a}, b={b}")

    scalar_input = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
    out = np.empty_like(x_arr, dtype=np.float64)

    if method == "scipy":
        # Shift exponent by max U_0 on [a, b] to prevent overflow
        cand = [a, b] + ([0.0] if a <= 0.0 <= b else []) + ([-1.0] if a <= -1.0 <= b else []) + ([1.0] if a <= 1.0 <= b else [])
        u_max = max(float(potential_u0(c)) for c in cand)

        def integrand(z: float) -> float:
            return float(np.exp(((z * z - 1.0) ** 2 - u_max) / D))

        denom, _ = integrate.quad(integrand, a, b, epsabs=1e-14, epsrel=1e-13, limit=200)
        for idx, xv in enumerate(x_arr):
            if xv <= a:
                out[idx] = 0.0
            elif xv >= b:
                out[idx] = 1.0
            else:
                num, _ = integrate.quad(integrand, a, float(xv), epsabs=1e-14, epsrel=1e-13, limit=200)
                out[idx] = num / denom
    elif method == "mpmath":
        with mp.workdps(dps):
            a_mp = mp.mpf(str(a))
            b_mp = mp.mpf(str(b))
            d_mp = mp.mpf(str(D))

            def integrand_mp(z: mp.mpf) -> mp.mpf:
                return mp.exp(((z * z - 1) ** 2) / d_mp)

            denom_mp = mp.quad(integrand_mp, [a_mp, b_mp])
            for idx, xv in enumerate(x_arr):
                if xv <= a:
                    out[idx] = 0.0
                elif xv >= b:
                    out[idx] = 1.0
                else:
                    num_mp = mp.quad(integrand_mp, [a_mp, mp.mpf(str(float(xv)))])
                    out[idx] = float(num_mp / denom_mp)
    else:
        raise ValueError(f"Unknown quadrature method: {method!r}")

    return float(out[0]) if scalar_input else out


def solve_committor_fd(
    D: float,
    n_grid: int = 401,
    a: float = -0.8,
    b: float = 0.8,
    scheme: Literal["auto", "central", "scharfetter_gummel"] = "auto",
) -> Model0PDEResult:
    """CPU FP64 1D Finite-Difference solver for L q = -U_0'(x) q' + D q'' = 0."""
    if D <= 0.0:
        raise ValueError(f"D must be positive, got {D}")
    if n_grid < 5:
        raise ValueError(f"n_grid must be >= 5, got {n_grid}")

    x = np.linspace(a, b, n_grid, dtype=np.float64)
    h = float(x[1] - x[0])
    drift = np.asarray(drift_u0(x), dtype=np.float64)
    peclet_h = float(np.max(np.abs(drift)) * h / (2.0 * D))

    chosen_scheme = scheme
    if scheme == "auto":
        chosen_scheme = "central" if peclet_h < 1.0 else "scharfetter_gummel"

    n_int = n_grid - 2
    xi = x[1:-1]

    if chosen_scheme == "central":
        bi = np.asarray(drift_u0(xi), dtype=np.float64)
        sub = D / (h * h) - bi / (2.0 * h)
        diag = np.full(n_int, -2.0 * D / (h * h), dtype=np.float64)
        sup = D / (h * h) + bi / (2.0 * h)
    elif chosen_scheme == "scharfetter_gummel":
        u = np.asarray(potential_u0(x), dtype=np.float64)
        du_plus = (u[2:] - u[1:-1]) / D
        du_minus = (u[:-2] - u[1:-1]) / D
        w_plus = (D / (h * h)) * _bernoulli(du_plus)
        w_minus = (D / (h * h)) * _bernoulli(du_minus)
        sub = w_minus
        sup = w_plus
        diag = -(w_plus + w_minus)
    else:
        raise ValueError(f"Unknown scheme: {scheme!r}")

    A_mat = sparse.diags(
        diagonals=[sub[1:], diag, sup[:-1]],
        offsets=[-1, 0, 1],
        shape=(n_int, n_int),
        format="csc",
        dtype=np.float64,
    )
    rhs = np.zeros(n_int, dtype=np.float64)
    # Boundary conditions: q[0] = 0, q[-1] = 1
    rhs[-1] -= sup[-1] * 1.0

    q_int = spsolve(A_mat, rhs)
    residual_linf = float(np.max(np.abs(A_mat @ q_int - rhs)))

    q = np.empty(n_grid, dtype=np.float64)
    q[0] = 0.0
    q[1:-1] = q_int
    q[-1] = 1.0

    return Model0PDEResult(
        x=x,
        q=q,
        D=float(D),
        a=float(a),
        b=float(b),
        h=h,
        peclet_h=peclet_h,
        scheme=chosen_scheme,
        residual_linf=residual_linf,
    )


def simulate_euler_maruyama(
    x0: float,
    D: float,
    dt: float = 0.001,
    n_traj: int = 10000,
    max_steps: int = 2_000_000,
    a: float = -0.8,
    b: float = 0.8,
    rng: np.random.Generator | None = None,
    seed: int = 1001,
    seed_tier: str = "exploratory",
) -> Model0SimResult:
    """CPU FP64 vectorized Euler-Maruyama Monte Carlo simulator for Model 0."""
    if D <= 0.0 or dt <= 0.0:
        raise ValueError("D and dt must be positive.")
    if n_traj <= 0:
        raise ValueError("n_traj must be positive.")
    if rng is None:
        rng = make_rng(seed, tier=seed_tier)

    x = np.full(n_traj, float(x0), dtype=np.float64)
    active = (x > a) & (x < b)
    hit_A = x <= a
    hit_B = x >= b
    steps_taken = np.zeros(n_traj, dtype=np.int64)

    sigma = np.sqrt(2.0 * D * dt)
    total_sde_steps = 0
    total_force_evals = 0

    step = 0
    while np.any(active) and step < max_steps:
        idx = np.flatnonzero(active)
        n_act = idx.size
        xa = x[idx]
        drift = -4.0 * xa * (xa * xa - 1.0)
        noise = sigma * rng.standard_normal(n_act)
        x_new = xa + drift * dt + noise

        x[idx] = x_new
        steps_taken[idx] += 1
        total_sde_steps += n_act
        total_force_evals += n_act

        hit_a_now = x_new <= a
        hit_b_now = x_new >= b
        if np.any(hit_a_now):
            hit_A[idx[hit_a_now]] = True
            active[idx[hit_a_now]] = False
        if np.any(hit_b_now):
            hit_B[idx[hit_b_now]] = True
            active[idx[hit_b_now]] = False
        step += 1

    n_hit_A = int(np.sum(hit_A))
    n_hit_B = int(np.sum(hit_B))
    n_truncated = int(np.sum(active))
    n_completed = n_hit_A + n_hit_B
    p_est = n_hit_B / n_completed if n_completed > 0 else float("nan")
    se = float(np.sqrt(p_est * (1.0 - p_est) / n_completed)) if n_completed > 0 else float("nan")
    ci = wilson_ci_95(n_hit_B, n_completed)

    return Model0SimResult(
        x0=float(x0),
        D=float(D),
        dt=float(dt),
        n_traj=int(n_traj),
        n_hit_A=n_hit_A,
        n_hit_B=n_hit_B,
        n_truncated=n_truncated,
        committor_est=float(p_est),
        se=se,
        ci95_wilson=ci,
        mean_steps=float(np.mean(steps_taken)),
        total_sde_steps=int(total_sde_steps),
        total_force_evals=int(total_force_evals),
    )
