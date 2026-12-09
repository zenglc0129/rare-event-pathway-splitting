"""Shared interfaces, SamplingResult, score functions, and fast Numba Model 1/2 adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numba as nb
import numpy as np

from erebus.diagnostics.prd import compute_prd_summary
from erebus.models.model1_markov_chain import AbsorbingMarkovChain
from erebus.models.model2_langevin2d import (
    Model2PDEResult,
    find_critical_points,
)
from erebus.models.model3_highdim_noneq import (
    C_BATH_X,
    C_BATH_Y,
    LATENT_BOUNDS_HI,
    LATENT_BOUNDS_LO,
    OMEGA_BATH,
    Q_SO8,
    Q_SO8_T,
    Model3Config,
    _nb_advance_batch_model3,
    _nb_trace_single_ams_model3,
    find_model3_minima,
    surrogate_q_tilde_and_grad,
)


@dataclass
class SamplingResult:
    """Unified output dataclass returned by all 7 sampling algorithms."""

    algorithm: str
    is_oracle: bool
    p_hat: float
    p_channels_hat: np.ndarray
    w_channels_hat: np.ndarray
    p_channels_last_hat: np.ndarray
    w_channels_last_hat: np.ndarray
    root_weights: np.ndarray
    m_init: int
    m_surv: int
    m_eff: float
    w_blind_95: float
    n_reactive_paths: int
    total_steps: int
    total_force_evals: int
    wall_time_s: float
    extra: dict[str, Any] = field(default_factory=dict)


def build_sampling_result(
    algorithm: str,
    is_oracle: bool,
    m_init: int,
    n_channels: int,
    hit_weights: np.ndarray,
    hit_channels_first: np.ndarray,
    hit_channels_last: np.ndarray,
    hit_root_ids: np.ndarray,
    total_steps: int,
    total_force_evals: int,
    wall_time_s: float,
    extra: dict[str, Any] | None = None,
) -> SamplingResult:
    """Construct a SamplingResult from absorbed B-hitting trajectories/weights."""
    hw = np.asarray(hit_weights, dtype=np.float64)
    hcf = np.asarray(hit_channels_first, dtype=np.int64)
    hcl = np.asarray(hit_channels_last, dtype=np.int64)
    hroots = np.asarray(hit_root_ids, dtype=np.int64)

    p_hat = float(np.sum(hw))
    p_ch = np.zeros(n_channels, dtype=np.float64)
    p_ch_last = np.zeros(n_channels, dtype=np.float64)
    for c in range(n_channels):
        if hw.size > 0:
            p_ch[c] = float(np.sum(hw[hcf == c]))
            p_ch_last[c] = float(np.sum(hw[hcl == c]))

    if p_hat > 0.0:
        w_ch = p_ch / p_hat
        w_ch_last = p_ch_last / p_hat
    else:
        w_ch = np.full(n_channels, np.nan, dtype=np.float64)
        w_ch_last = np.full(n_channels, np.nan, dtype=np.float64)

    # Root weights scaled by m_init so mean(root_weights) == p_hat
    root_weights = np.zeros(m_init, dtype=np.float64)
    if hw.size > 0:
        root_weights = m_init * np.bincount(hroots, weights=hw, minlength=m_init)

    prd = compute_prd_summary(root_weights, delta=0.05)

    return SamplingResult(
        algorithm=algorithm,
        is_oracle=bool(is_oracle),
        p_hat=p_hat,
        p_channels_hat=p_ch,
        w_channels_hat=w_ch,
        p_channels_last_hat=p_ch_last,
        w_channels_last_hat=w_ch_last,
        root_weights=root_weights,
        m_init=int(m_init),
        m_surv=prd.m_surv,
        m_eff=prd.m_eff,
        w_blind_95=prd.w_blind_95,
        n_reactive_paths=int(hw.size),
        total_steps=int(total_steps),
        total_force_evals=int(total_force_evals),
        wall_time_s=float(wall_time_s),
        extra=extra or {},
    )


# ---------------------------------------------------------------------------
# Numba kernels for Model 2 score evaluation and trajectory propagation
# ---------------------------------------------------------------------------
@nb.njit(cache=True)
def _nb_bilinear_q(
    x: float,
    y: float,
    q_grid: np.ndarray,
    x0_g: float,
    inv_dx_g: float,
    nx_g: int,
    y0_g: float,
    inv_dy_g: float,
    ny_g: int,
) -> float:
    fx = (x - x0_g) * inv_dx_g
    fy = (y - y0_g) * inv_dy_g
    if fx <= 0.0:
        ix = 0
        wx = 0.0
    elif fx >= nx_g - 1:
        ix = nx_g - 2
        wx = 1.0
    else:
        ix = int(fx)
        wx = fx - ix

    if fy <= 0.0:
        iy = 0
        wy = 0.0
    elif fy >= ny_g - 1:
        iy = ny_g - 2
        wy = 1.0
    else:
        iy = int(fy)
        wy = fy - iy

    q00 = q_grid[ix, iy]
    q10 = q_grid[ix + 1, iy]
    q01 = q_grid[ix, iy + 1]
    q11 = q_grid[ix + 1, iy + 1]
    return (
        (1.0 - wx) * (1.0 - wy) * q00
        + wx * (1.0 - wy) * q10
        + (1.0 - wx) * wy * q01
        + wx * wy * q11
    )


@nb.njit(cache=True)
def _nb_bilinear_q_and_grad(
    x: float,
    y: float,
    q_grid: np.ndarray,
    x0_g: float,
    inv_dx_g: float,
    nx_g: int,
    y0_g: float,
    inv_dy_g: float,
    ny_g: int,
) -> tuple[float, float, float]:
    fx = (x - x0_g) * inv_dx_g
    fy = (y - y0_g) * inv_dy_g
    if fx <= 0.0:
        ix = 0
        wx = 0.0
    elif fx >= nx_g - 1:
        ix = nx_g - 2
        wx = 1.0
    else:
        ix = int(fx)
        wx = fx - ix

    if fy <= 0.0:
        iy = 0
        wy = 0.0
    elif fy >= ny_g - 1:
        iy = ny_g - 2
        wy = 1.0
    else:
        iy = int(fy)
        wy = fy - iy

    q00 = q_grid[ix, iy]
    q10 = q_grid[ix + 1, iy]
    q01 = q_grid[ix, iy + 1]
    q11 = q_grid[ix + 1, iy + 1]
    val = (
        (1.0 - wx) * (1.0 - wy) * q00
        + wx * (1.0 - wy) * q10
        + (1.0 - wx) * wy * q01
        + wx * wy * q11
    )
    dqdx = ((1.0 - wy) * (q10 - q00) + wy * (q11 - q01)) * inv_dx_g
    dqdy = ((1.0 - wx) * (q01 - q00) + wx * (q11 - q10)) * inv_dy_g
    return val, dqdx, dqdy


@nb.njit(cache=True)
def _nb_eval_score(
    x: float,
    y: float,
    score_mode: int,
    x_A_geom: float,
    inv_span_x: float,
    q_grid: np.ndarray,
    x0_g: float,
    inv_dx_g: float,
    nx_g: int,
    y0_g: float,
    inv_dy_g: float,
    ny_g: int,
    eps_bias: float,
    eps_quad: float,
) -> float:
    if score_mode == 0:  # geometric
        s = (x - x_A_geom) * inv_span_x
        if s < 0.0:
            return 0.0
        if s > 1.0:
            return 1.0
        return s

    q_val = _nb_bilinear_q(x, y, q_grid, x0_g, inv_dx_g, nx_g, y0_g, inv_dy_g, ny_g)
    if score_mode == 1:  # exact_committor
        if q_val < 0.0:
            return 0.0
        if q_val > 1.0:
            return 1.0
        return q_val

    # perturbed_committor: clip(sigmoid(logit(q*) + eps_bias*y + eps_quad*x*y), 0, 1)
    if q_val <= 1e-15:
        return 0.0
    if q_val >= 1.0 - 1e-15:
        return 1.0
    logit_q = np.log(q_val / (1.0 - q_val))
    arg = logit_q + eps_bias * y + eps_quad * x * y
    if arg > 35.0:
        return 1.0
    if arg < -35.0:
        return 0.0
    return 1.0 / (1.0 + np.exp(-arg))


@nb.njit(cache=True)
def _nb_eval_score_grad(
    x: float,
    y: float,
    score_mode: int,
    inv_span_x: float,
    q_grid: np.ndarray,
    x0_g: float,
    inv_dx_g: float,
    nx_g: int,
    y0_g: float,
    inv_dy_g: float,
    ny_g: int,
    eps_bias: float,
    eps_quad: float,
) -> tuple[float, float]:
    if score_mode == 0:
        return inv_span_x, 0.0
    q_val, dqdx, dqdy = _nb_bilinear_q_and_grad(
        x, y, q_grid, x0_g, inv_dx_g, nx_g, y0_g, inv_dy_g, ny_g
    )
    if score_mode == 1:
        return dqdx, dqdy
    if q_val <= 1e-15 or q_val >= 1.0 - 1e-15:
        return dqdx, dqdy
    logit_q = np.log(q_val / (1.0 - q_val))
    arg = logit_q + eps_bias * y + eps_quad * x * y
    if arg > 35.0 or arg < -35.0:
        return dqdx, dqdy
    sig = 1.0 / (1.0 + np.exp(-arg))
    dsig = sig * (1.0 - sig)
    dlogit_dq = 1.0 / (q_val * (1.0 - q_val))
    gx = dsig * (dlogit_dq * dqdx + eps_quad * y)
    gy = dsig * (dlogit_dq * dqdy + eps_bias + eps_quad * x)
    return gx, gy


@nb.njit(cache=True)
def _nb_step_and_check_model2(
    x: np.ndarray,
    y: np.ndarray,
    fc: np.ndarray,
    lc: np.ndarray,
    outcome: np.ndarray,
    steps: np.ndarray,
    scores: np.ndarray,
    z_x: np.ndarray,
    z_y: np.ndarray,
    l_target: float,
    dt: float,
    sigma: float,
    delta: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    ax: float,
    ay: float,
    r_A2: float,
    bx_pt: float,
    by_pt: float,
    r_B2: float,
    score_mode: int,
    x_A_geom: float,
    inv_span_x: float,
    q_grid: np.ndarray,
    x0_g: float,
    inv_dx_g: float,
    nx_g: int,
    y0_g: float,
    inv_dy_g: float,
    ny_g: int,
    eps_bias: float,
    eps_quad: float,
) -> int:
    """Single Euler-Maruyama step checking A, B, and target level l_target.

    outcome codes: 0 = active, 1 = hit A, 2 = hit B, 3 = reached l_target (< 1.0).
    """
    n = x.size
    for i in range(n):
        xi = x[i]
        yi = y[i]
        xi2 = xi * xi
        yi2 = yi * yi
        drift_x = -2.0 * xi * (2.0 * xi2 + yi2 - 2.0)
        drift_y = -(yi * (yi2 + 2.0 * xi2 - 1.0) + delta)

        xn = xi + drift_x * dt + sigma * z_x[i]
        yn = yi + drift_y * dt + sigma * z_y[i]

        if xn < x_min:
            xn = 2.0 * x_min - xn
            if xn > x_max:
                xn = x_min
        elif xn > x_max:
            xn = 2.0 * x_max - xn
            if xn < x_min:
                xn = x_max

        if yn < y_min:
            yn = 2.0 * y_min - yn
            if yn > y_max:
                yn = y_min
        elif yn > y_max:
            yn = 2.0 * y_max - yn
            if yn < y_min:
                yn = y_max

        if xi < 0.0 and xn >= 0.0:
            denom = xn - xi
            alpha = (-xi / denom) if denom > 0.0 else 1.0
            yc = yi + alpha * (yn - yi)
            sign_c = 1 if yc > 0.0 else -1
            if fc[i] == 0:
                fc[i] = sign_c
            lc[i] = sign_c

        x[i] = xn
        y[i] = yn
        steps[i] += 1

        dA2 = (xn - ax) * (xn - ax) + (yn - ay) * (yn - ay)
        if dA2 <= r_A2:
            outcome[i] = 1
            scores[i] = 0.0
            continue

        dB2 = (xn - bx_pt) * (xn - bx_pt) + (yn - by_pt) * (yn - by_pt)
        if dB2 <= r_B2:
            outcome[i] = 2
            scores[i] = 1.0
            continue

        sc = _nb_eval_score(
            xn, yn, score_mode, x_A_geom, inv_span_x,
            q_grid, x0_g, inv_dx_g, nx_g, y0_g, inv_dy_g, ny_g,
            eps_bias, eps_quad,
        )
        scores[i] = sc
        if l_target < 1.0 and sc >= l_target:
            outcome[i] = 3
    return n


@nb.njit(cache=True)
def _nb_advance_batch_model2(
    x: np.ndarray,
    y: np.ndarray,
    fc: np.ndarray,
    lc: np.ndarray,
    scores: np.ndarray,
    outcome: np.ndarray,
    steps_taken: np.ndarray,
    z_x: np.ndarray,
    z_y: np.ndarray,
    l_target: float,
    max_steps_run: int,
    dt: float,
    sigma: float,
    delta: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    ax: float,
    ay: float,
    r_A2: float,
    bx_pt: float,
    by_pt: float,
    r_B2: float,
    score_mode: int,
    x_A_geom: float,
    inv_span_x: float,
    q_grid: np.ndarray,
    x0_g: float,
    inv_dx_g: float,
    nx_g: int,
    y0_g: float,
    inv_dy_g: float,
    ny_g: int,
    eps_bias: float,
    eps_quad: float,
    z_pos_start: int,
) -> tuple[int, int]:
    """Advance walkers up to max_steps_run or absorption/l_target using chunked z buffer.

    Returns (total_steps_done_this_call, new_z_pos). Returns early if z buffer runs out.
    """
    n = x.size
    z_pos = z_pos_start
    z_cap = z_x.size
    steps_done = 0

    for i in range(n):
        if outcome[i] != 0:
            continue
        xi = x[i]
        yi = y[i]
        fc_i = fc[i]
        lc_i = lc[i]
        sc_i = scores[i]
        st_i = steps_taken[i]

        while st_i < max_steps_run:
            if z_pos >= z_cap:
                x[i] = xi
                y[i] = yi
                fc[i] = fc_i
                lc[i] = lc_i
                scores[i] = sc_i
                steps_taken[i] = st_i
                return steps_done, z_pos

            xi2 = xi * xi
            yi2 = yi * yi
            drift_x = -2.0 * xi * (2.0 * xi2 + yi2 - 2.0)
            drift_y = -(yi * (yi2 + 2.0 * xi2 - 1.0) + delta)

            xn = xi + drift_x * dt + sigma * z_x[z_pos]
            yn = yi + drift_y * dt + sigma * z_y[z_pos]
            z_pos += 1
            st_i += 1
            steps_done += 1

            if xn < x_min:
                xn = 2.0 * x_min - xn
                if xn > x_max:
                    xn = x_min
            elif xn > x_max:
                xn = 2.0 * x_max - xn
                if xn < x_min:
                    xn = x_max

            if yn < y_min:
                yn = 2.0 * y_min - yn
                if yn > y_max:
                    yn = y_min
            elif yn > y_max:
                yn = 2.0 * y_max - yn
                if yn < y_min:
                    yn = y_max

            if xi < 0.0 and xn >= 0.0:
                denom = xn - xi
                alpha = (-xi / denom) if denom > 0.0 else 1.0
                yc = yi + alpha * (yn - yi)
                sign_c = 1 if yc > 0.0 else -1
                if fc_i == 0:
                    fc_i = sign_c
                lc_i = sign_c

            xi = xn
            yi = yn

            dA2 = (xi - ax) * (xi - ax) + (yi - ay) * (yi - ay)
            if dA2 <= r_A2:
                outcome[i] = 1
                sc_i = 0.0
                break

            dB2 = (xi - bx_pt) * (xi - bx_pt) + (yi - by_pt) * (yi - by_pt)
            if dB2 <= r_B2:
                outcome[i] = 2
                sc_i = 1.0
                break

            sc_i = _nb_eval_score(
                xi, yi, score_mode, x_A_geom, inv_span_x,
                q_grid, x0_g, inv_dx_g, nx_g, y0_g, inv_dy_g, ny_g,
                eps_bias, eps_quad,
            )
            if l_target < 1.0 and sc_i >= l_target:
                outcome[i] = 3
                break

        x[i] = xi
        y[i] = yi
        fc[i] = fc_i
        lc[i] = lc_i
        scores[i] = sc_i
        steps_taken[i] = st_i

    return steps_done, z_pos


@nb.njit(cache=True)
def _nb_trace_single_ams_model2(
    x_init: float,
    y_init: float,
    fc_init: int,
    lc_init: int,
    score_init: float,
    z_x: np.ndarray,
    z_y: np.ndarray,
    z_pos: int,
    max_steps: int,
    dt: float,
    sigma: float,
    delta: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    ax: float,
    ay: float,
    r_A2: float,
    bx_pt: float,
    by_pt: float,
    r_B2: float,
    score_mode: int,
    x_A_geom: float,
    inv_span_x: float,
    q_grid: np.ndarray,
    x0_g: float,
    inv_dx_g: float,
    nx_g: int,
    y0_g: float,
    inv_dy_g: float,
    ny_g: int,
    eps_bias: float,
    eps_quad: float,
    env_x: np.ndarray,
    env_y: np.ndarray,
    env_score: np.ndarray,
    env_fc: np.ndarray,
    env_lc: np.ndarray,
    env_len_start: int,
) -> tuple[int, float, float, int, int, int, int, int]:
    """Trace one Model 2 trajectory until A/B, appending strict running-max envelope.

    Returns (outcome, x_curr, y_curr, fc_final, lc_final, env_len, steps_taken, new_z_pos).
    Note: returns outcome=-1 if z buffer ran out before absorption (caller refills and resumes).
    """
    xi = x_init
    yi = y_init
    fc_i = fc_init
    lc_i = lc_init
    env_len = env_len_start
    best_sc = env_score[env_len - 1]
    cap = env_x.size
    steps_taken = 0
    z_cap = z_x.size

    while steps_taken < max_steps:
        if z_pos >= z_cap:
            return -1, xi, yi, fc_i, lc_i, env_len, steps_taken, z_pos

        xi2 = xi * xi
        yi2 = yi * yi
        drift_x = -2.0 * xi * (2.0 * xi2 + yi2 - 2.0)
        drift_y = -(yi * (yi2 + 2.0 * xi2 - 1.0) + delta)

        xn = xi + drift_x * dt + sigma * z_x[z_pos]
        yn = yi + drift_y * dt + sigma * z_y[z_pos]
        z_pos += 1
        steps_taken += 1

        if xn < x_min:
            xn = 2.0 * x_min - xn
            if xn > x_max:
                xn = x_min
        elif xn > x_max:
            xn = 2.0 * x_max - xn
            if xn < x_min:
                xn = x_max

        if yn < y_min:
            yn = 2.0 * y_min - yn
            if yn > y_max:
                yn = y_min
        elif yn > y_max:
            yn = 2.0 * y_max - yn
            if yn < y_min:
                yn = y_max

        if xi < 0.0 and xn >= 0.0:
            denom = xn - xi
            alpha = (-xi / denom) if denom > 0.0 else 1.0
            yc = yi + alpha * (yn - yi)
            sign_c = 1 if yc > 0.0 else -1
            if fc_i == 0:
                fc_i = sign_c
            lc_i = sign_c

        xi = xn
        yi = yn

        dA2 = (xi - ax) * (xi - ax) + (yi - ay) * (yi - ay)
        if dA2 <= r_A2:
            return 1, xi, yi, fc_i, lc_i, env_len, steps_taken, z_pos

        dB2 = (xi - bx_pt) * (xi - bx_pt) + (yi - by_pt) * (yi - by_pt)
        if dB2 <= r_B2:
            return 2, xi, yi, fc_i, lc_i, env_len, steps_taken, z_pos

        sc = _nb_eval_score(
            xi, yi, score_mode, x_A_geom, inv_span_x,
            q_grid, x0_g, inv_dx_g, nx_g, y0_g, inv_dy_g, ny_g,
            eps_bias, eps_quad,
        )
        # Cap non-B scores strictly below 1.0 so max_score == 1.0 iff B-hit
        if sc >= 1.0 - 1e-12:
            sc = 1.0 - 1e-12
        if sc > best_sc:
            best_sc = sc
            if env_len < cap:
                env_x[env_len] = xi
                env_y[env_len] = yi
                env_score[env_len] = sc
                env_fc[env_len] = fc_i
                env_lc[env_len] = lc_i
                env_len += 1

    return 0, xi, yi, fc_i, lc_i, env_len, steps_taken, z_pos


class Model2Adapter:
    """Unified simulation & reaction-coordinate adapter for Model 2 (2D Langevin)."""

    def __init__(
        self,
        x0: tuple[float, float] = (-0.55, -0.10),
        D: float = 0.10,
        delta: float = 0.10,
        dt: float = 0.0005,
        score_type: Literal["geometric", "exact_committor", "perturbed_committor"] = "exact_committor",
        pde_sol: Model2PDEResult | None = None,
        eps_bias: float = 0.0,
        eps_quad: float = 0.0,
        x_bounds: tuple[float, float] = (-1.8, 1.8),
        y_bounds: tuple[float, float] = (-2.0, 2.0),
        r_A: float = 0.2,
        r_B: float = 0.2,
        max_steps: int = 1_000_000,
    ) -> None:
        self.x0 = (float(x0[0]), float(x0[1]))
        self.D = float(D)
        self.delta = float(delta)
        self.dt = float(dt)
        self.sigma = float(np.sqrt(2.0 * self.D * self.dt))
        self.score_type = score_type
        self.eps_bias = float(eps_bias)
        self.eps_quad = float(eps_quad)
        self.x_bounds = (float(x_bounds[0]), float(x_bounds[1]))
        self.y_bounds = (float(y_bounds[0]), float(y_bounds[1]))
        self.r_A = float(r_A)
        self.r_B = float(r_B)
        self.r_A2 = self.r_A * self.r_A
        self.r_B2 = self.r_B * self.r_B
        self.max_steps = int(max_steps)
        self.n_channels = 2  # index 0 = minus (y <= 0), index 1 = plus (y > 0)

        cp = find_critical_points(self.delta)
        self.ax, self.ay = cp.min_A.coords
        self.bx, self.by = cp.min_B.coords
        self.inv_span_x = 1.0 / (self.bx - self.ax)

        if score_type == "geometric":
            self.score_mode = 0
            self.q_grid = np.zeros((2, 2), dtype=np.float64)
            self.x0_g, self.inv_dx_g, self.nx_g = 0.0, 1.0, 2
            self.y0_g, self.inv_dy_g, self.ny_g = 0.0, 1.0, 2
        elif score_type in ("exact_committor", "perturbed_committor"):
            if pde_sol is None:
                raise ValueError(f"pde_sol is required for score_type={score_type!r}")
            self.score_mode = 1 if score_type == "exact_committor" else 2
            self.q_grid = np.ascontiguousarray(pde_sol.q_star, dtype=np.float64)
            self.x0_g = float(pde_sol.x[0])
            self.inv_dx_g = 1.0 / float(pde_sol.x[1] - pde_sol.x[0])
            self.nx_g = int(pde_sol.x.size)
            self.y0_g = float(pde_sol.y[0])
            self.inv_dy_g = 1.0 / float(pde_sol.y[1] - pde_sol.y[0])
            self.ny_g = int(pde_sol.y.size)
        else:
            raise ValueError(f"Unknown score_type: {score_type!r}")

        self.pde_sol = pde_sol
        self._z_buf: np.ndarray | None = None
        self._z_rng: np.random.Generator | None = None
        self._z_pos: int = 0

    def eval_score_scalar(self, x: float, y: float) -> float:
        return float(
            _nb_eval_score(
                x, y, self.score_mode, self.ax, self.inv_span_x,
                self.q_grid, self.x0_g, self.inv_dx_g, self.nx_g,
                self.y0_g, self.inv_dy_g, self.ny_g,
                self.eps_bias, self.eps_quad,
            )
        )

    def eval_score(self, coords: np.ndarray) -> np.ndarray:
        c = np.atleast_2d(np.asarray(coords, dtype=np.float64))
        out = np.empty(c.shape[0], dtype=np.float64)
        for i in range(c.shape[0]):
            out[i] = self.eval_score_scalar(float(c[i, 0]), float(c[i, 1]))
        return out

    def eval_score_grads(self, coords: np.ndarray) -> np.ndarray:
        c = np.atleast_2d(np.asarray(coords, dtype=np.float64))
        grads = np.empty((c.shape[0], 2), dtype=np.float64)
        for i in range(c.shape[0]):
            gx, gy = _nb_eval_score_grad(
                float(c[i, 0]), float(c[i, 1]),
                self.score_mode, self.inv_span_x,
                self.q_grid, self.x0_g, self.inv_dx_g, self.nx_g,
                self.y0_g, self.inv_dy_g, self.ny_g,
                self.eps_bias, self.eps_quad,
            )
            grads[i, 0] = gx
            grads[i, 1] = gy
        return grads

    def init_walkers(self, m_init: int) -> dict[str, np.ndarray]:
        x = np.full(m_init, self.x0[0], dtype=np.float64)
        y = np.full(m_init, self.x0[1], dtype=np.float64)
        init_c = (1 if self.x0[1] > 0.0 else -1) if self.x0[0] >= 0.0 else 0
        fc = np.full(m_init, init_c, dtype=np.int8)
        lc = np.full(m_init, init_c, dtype=np.int8)
        scores = np.full(m_init, self.eval_score_scalar(*self.x0), dtype=np.float64)
        weights = np.full(m_init, 1.0 / m_init, dtype=np.float64)
        root_ids = np.arange(m_init, dtype=np.int64)
        return {
            "coords": np.column_stack([x, y]),
            "fc": fc,
            "lc": lc,
            "scores": scores,
            "weights": weights,
            "root_ids": root_ids,
        }

    @staticmethod
    def fc_to_channel(signs: np.ndarray) -> np.ndarray:
        """Map Model 2 crossing sign (+1 -> ch 1 / plus, -1 -> ch 0 / minus)."""
        return np.where(signs > 0, 1, 0).astype(np.int64)

    def oracle_stratum(self, walkers: dict[str, np.ndarray]) -> np.ndarray:
        """Oracle channel label for CSS_Oracle: true crossing if crossed, else y > 0."""
        fc = walkers["fc"]
        y = walkers["coords"][:, 1]
        return np.where(fc != 0, np.where(fc > 0, 1, 0), np.where(y > 0.0, 1, 0)).astype(np.int64)

    def advance_walkers(
        self,
        walkers: dict[str, np.ndarray],
        rng: np.random.Generator,
        l_target: float = 1.0,
        max_steps_run: int | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int, int]:
        """Advance walkers until hitting A, B, l_target (< 1.0), or max_steps_run.

        Returns (reached_target_walkers, hit_B_walkers, total_steps, total_force_evals).
        """
        n = walkers["weights"].size
        if n == 0:
            empty = {
                "coords": np.empty((0, 2), dtype=np.float64),
                "fc": np.empty(0, dtype=np.int8),
                "lc": np.empty(0, dtype=np.int8),
                "scores": np.empty(0, dtype=np.float64),
                "weights": np.empty(0, dtype=np.float64),
                "root_ids": np.empty(0, dtype=np.int64),
            }
            return empty, dict(empty), 0, 0

        x = walkers["coords"][:, 0].copy()
        y = walkers["coords"][:, 1].copy()
        fc = walkers["fc"].copy()
        lc = walkers["lc"].copy()
        scores = walkers["scores"].copy()
        weights = walkers["weights"].copy()
        root_ids = walkers["root_ids"].copy()

        # Check walkers already at/past l_target or inside A/B before stepping
        dA0 = (x - self.ax) ** 2 + (y - self.ay) ** 2
        dB0 = (x - self.bx) ** 2 + (y - self.by) ** 2
        outcome = np.zeros(n, dtype=np.int8)
        outcome[dA0 <= self.r_A2] = 1
        outcome[(outcome == 0) & (dB0 <= self.r_B2)] = 2
        if l_target < 1.0:
            outcome[(outcome == 0) & (scores >= l_target)] = 3

        limit = self.max_steps if max_steps_run is None else int(max_steps_run)

        hitB_chunks: list[dict[str, np.ndarray]] = []
        targ_chunks: list[dict[str, np.ndarray]] = []
        total_steps = 0
        total_force_evals = 0

        def _flush_done(mask: np.ndarray, out_arr: np.ndarray) -> None:
            for code, dest in ((2, hitB_chunks), (3, targ_chunks)):
                m_c = mask & (out_arr == code)
                if np.any(m_c):
                    dest.append(
                        {
                            "coords": np.column_stack([x[m_c], y[m_c]]),
                            "fc": fc[m_c],
                            "lc": lc[m_c],
                            "scores": scores[m_c],
                            "weights": weights[m_c],
                            "root_ids": root_ids[m_c],
                        }
                    )

        done0 = outcome != 0
        if np.any(done0):
            _flush_done(done0, outcome)

        buf_len = 65536
        # A new stream must never consume normal draws from its predecessor.
        if self._z_rng is not rng or self._z_buf is None:
            self._z_rng = rng
            self._z_buf = rng.standard_normal((2, buf_len))
            self._z_pos = 0

        steps_arr = np.zeros(n, dtype=np.int64)
        while np.any((outcome == 0) & (steps_arr < limit)):
            st_done, new_pos = _nb_advance_batch_model2(
                x, y, fc, lc, scores, outcome, steps_arr,
                self._z_buf[0], self._z_buf[1],
                l_target, limit,
                self.dt, self.sigma, self.delta,
                self.x_bounds[0], self.x_bounds[1],
                self.y_bounds[0], self.y_bounds[1],
                self.ax, self.ay, self.r_A2,
                self.bx, self.by, self.r_B2,
                self.score_mode, self.ax, self.inv_span_x,
                self.q_grid, self.x0_g, self.inv_dx_g, self.nx_g,
                self.y0_g, self.inv_dy_g, self.ny_g,
                self.eps_bias, self.eps_quad,
                self._z_pos,
            )
            total_steps += st_done
            total_force_evals += st_done
            self._z_pos = new_pos
            if new_pos >= buf_len:
                self._z_buf = rng.standard_normal((2, buf_len))
                self._z_pos = 0

        newly_done = (~done0) & (outcome != 0)
        if np.any(newly_done):
            _flush_done(newly_done, outcome)

        # If stopped by max_steps_run (for WE/REVO tau_steps), remaining active walkers return in target
        still_active = outcome == 0
        if max_steps_run is not None and np.any(still_active):
            targ_chunks.append(
                {
                    "coords": np.column_stack([x[still_active], y[still_active]]),
                    "fc": fc[still_active],
                    "lc": lc[still_active],
                    "scores": scores[still_active],
                    "weights": weights[still_active],
                    "root_ids": root_ids[still_active],
                }
            )

        def _concat(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
            if not chunks:
                return {
                    "coords": np.empty((0, 2), dtype=np.float64),
                    "fc": np.empty(0, dtype=np.int8),
                    "lc": np.empty(0, dtype=np.int8),
                    "scores": np.empty(0, dtype=np.float64),
                    "weights": np.empty(0, dtype=np.float64),
                    "root_ids": np.empty(0, dtype=np.int64),
                }
            return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}

        return _concat(targ_chunks), _concat(hitB_chunks), total_steps, total_force_evals

    def trace_ams_trajectory(
        self,
        rng: np.random.Generator,
        x_start: float,
        y_start: float,
        fc_start: int,
        lc_start: int,
        prefix_env: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Trace a single Model 2 trajectory to absorption, returning running-max envelope."""
        buf_len = 65536
        # A new stream must never consume normal draws from its predecessor.
        if self._z_rng is not rng or self._z_buf is None:
            self._z_rng = rng
            self._z_buf = rng.standard_normal((2, buf_len))
            self._z_pos = 0

        cap = 4096
        env_x = np.empty(cap, dtype=np.float64)
        env_y = np.empty(cap, dtype=np.float64)
        env_sc = np.empty(cap, dtype=np.float64)
        env_fc = np.empty(cap, dtype=np.int8)
        env_lc = np.empty(cap, dtype=np.int8)

        if prefix_env is not None:
            px, py, psc, pfc, plc = prefix_env
            plen = px.size
            if plen >= cap:
                cap = plen + 2048
                env_x = np.empty(cap, dtype=np.float64)
                env_y = np.empty(cap, dtype=np.float64)
                env_sc = np.empty(cap, dtype=np.float64)
                env_fc = np.empty(cap, dtype=np.int8)
                env_lc = np.empty(cap, dtype=np.int8)
            env_x[:plen] = px
            env_y[:plen] = py
            env_sc[:plen] = psc
            env_fc[:plen] = pfc
            env_lc[:plen] = plc
            env_len = plen
            sc0 = float(psc[plen - 1])
        else:
            sc0 = min(self.eval_score_scalar(x_start, y_start), 1.0 - 1e-12)
            env_x[0] = x_start
            env_y[0] = y_start
            env_sc[0] = sc0
            env_fc[0] = fc_start
            env_lc[0] = lc_start
            env_len = 1

        # Check immediate absorption
        dA0 = (x_start - self.ax) ** 2 + (y_start - self.ay) ** 2
        dB0 = (x_start - self.bx) ** 2 + (y_start - self.by) ** 2
        if dA0 <= self.r_A2:
            return {
                "outcome": 1,
                "max_score": sc0,
                "fc": fc_start,
                "lc": lc_start,
                "env": (env_x[:env_len], env_y[:env_len], env_sc[:env_len], env_fc[:env_len], env_lc[:env_len]),
                "steps": 0,
            }
        if dB0 <= self.r_B2:
            return {
                "outcome": 2,
                "max_score": 1.0,
                "fc": fc_start,
                "lc": lc_start,
                "env": (env_x[:env_len], env_y[:env_len], env_sc[:env_len], env_fc[:env_len], env_lc[:env_len]),
                "steps": 0,
            }

        cx, cy = float(x_start), float(y_start)
        cfc, clc = int(fc_start), int(lc_start)
        total_steps = 0
        outcome = -1

        while total_steps < self.max_steps:
            out, nx_p, ny_p, nfc, nlc, n_env_len, st, new_pos = _nb_trace_single_ams_model2(
                cx, cy, cfc, clc, sc0,
                self._z_buf[0], self._z_buf[1], self._z_pos,
                self.max_steps - total_steps,
                self.dt, self.sigma, self.delta,
                self.x_bounds[0], self.x_bounds[1],
                self.y_bounds[0], self.y_bounds[1],
                self.ax, self.ay, self.r_A2,
                self.bx, self.by, self.r_B2,
                self.score_mode, self.ax, self.inv_span_x,
                self.q_grid, self.x0_g, self.inv_dx_g, self.nx_g,
                self.y0_g, self.inv_dy_g, self.ny_g,
                self.eps_bias, self.eps_quad,
                env_x, env_y, env_sc, env_fc, env_lc, env_len,
            )
            total_steps += st
            self._z_pos = new_pos
            env_len = n_env_len
            cx, cy = nx_p, ny_p
            cfc, clc = nfc, nlc
            if out != -1:
                outcome = out
                break
            self._z_buf = rng.standard_normal((2, buf_len))
            self._z_pos = 0

        max_score = 1.0 if outcome == 2 else float(env_sc[env_len - 1])
        return {
            "outcome": outcome,
            "max_score": max_score,
            "fc": cfc,
            "lc": clc,
            "env": (env_x[:env_len].copy(), env_y[:env_len].copy(), env_sc[:env_len].copy(), env_fc[:env_len].copy(), env_lc[:env_len].copy()),
            "steps": total_steps,
        }


class Model1Adapter:
    """Unified simulation & reaction-coordinate adapter for Model 1 (Absorbing Markov Chain)."""

    def __init__(
        self,
        chain: AbsorbingMarkovChain,
        start_state: int = 0,
        score_by_state: np.ndarray | None = None,
        max_steps: int = 100_000,
    ) -> None:
        self.chain = chain
        self.start_state = int(start_state)
        self.n_transient = chain.n_transient
        self.n_channels = chain.n_channels
        self.max_steps = int(max_steps)

        exact = chain.solve_exact(start_state=self.start_state)
        self.exact = exact
        if score_by_state is None:
            self.score_by_state = exact.q_star.copy()
        else:
            self.score_by_state = np.asarray(score_by_state, dtype=np.float64)

        P_full = np.hstack([chain.Q, chain.R])
        self.cdf = np.cumsum(P_full, axis=1)
        self.cdf[:, -1] = 1.0

        # Build 2D state embedding [stage, channel] for REVO / IOWS geometry
        coords = np.zeros((self.n_transient, 2), dtype=np.float64)
        for s in range(self.n_transient):
            label = chain.state_labels[s]
            if label == "s0":
                coords[s] = [0.0, 0.0]
            elif label.startswith("ch_"):
                ch_idx = int(label.split("_")[1])
                coords[s] = [1.0, float(ch_idx)]
            elif label.startswith("L") and "_ch" in label:
                parts = label.split("_ch")
                coords[s] = [float(parts[0][1:]), float(parts[1])]
            else:
                coords[s] = [float(self.score_by_state[s]), float(s)]
        self.state_coords = coords

    def eval_score(self, coords_or_states: np.ndarray) -> np.ndarray:
        arr = np.asarray(coords_or_states)
        if arr.ndim == 1:
            return self.score_by_state[arr.astype(np.int64)]
        # Should not normally be needed because walkers carry states explicitly
        return np.zeros(arr.shape[0], dtype=np.float64)

    def eval_score_grads(self, coords: np.ndarray) -> np.ndarray:
        c = np.atleast_2d(coords)
        out = np.zeros((c.shape[0], 2), dtype=np.float64)
        out[:, 0] = 1.0
        return out

    def init_walkers(self, m_init: int) -> dict[str, np.ndarray]:
        states = np.full(m_init, self.start_state, dtype=np.int64)
        return {
            "states": states,
            "coords": self.state_coords[states].copy(),
            "fc": np.zeros(m_init, dtype=np.int8),
            "lc": np.zeros(m_init, dtype=np.int8),
            "scores": np.full(m_init, float(self.score_by_state[self.start_state]), dtype=np.float64),
            "weights": np.full(m_init, 1.0 / m_init, dtype=np.float64),
            "root_ids": np.arange(m_init, dtype=np.int64),
        }

    @staticmethod
    def fc_to_channel(fc: np.ndarray) -> np.ndarray:
        return np.asarray(fc, dtype=np.int64)

    def oracle_stratum(self, walkers: dict[str, np.ndarray]) -> np.ndarray:
        """Oracle channel stratum from state embedding (current channel index)."""
        return np.rint(walkers["coords"][:, 1]).astype(np.int64)

    def advance_walkers(
        self,
        walkers: dict[str, np.ndarray],
        rng: np.random.Generator,
        l_target: float = 1.0,
        max_steps_run: int | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int, int]:
        n = walkers["weights"].size
        if n == 0:
            empty = {
                "states": np.empty(0, dtype=np.int64),
                "coords": np.empty((0, 2), dtype=np.float64),
                "fc": np.empty(0, dtype=np.int8),
                "lc": np.empty(0, dtype=np.int8),
                "scores": np.empty(0, dtype=np.float64),
                "weights": np.empty(0, dtype=np.float64),
                "root_ids": np.empty(0, dtype=np.int64),
            }
            return empty, dict(empty), 0, 0

        states = walkers["states"].copy()
        fc = walkers["fc"].copy()
        lc = walkers["lc"].copy()
        scores = walkers["scores"].copy()
        weights = walkers["weights"].copy()
        root_ids = walkers["root_ids"].copy()
        n_t = self.n_transient
        n_cols = self.cdf.shape[1]

        outcome = np.zeros(n, dtype=np.int8)
        if l_target < 1.0:
            outcome[scores >= l_target] = 3

        hitB_chunks: list[dict[str, np.ndarray]] = []
        targ_chunks: list[dict[str, np.ndarray]] = []
        total_steps = 0

        def _flush(mask: np.ndarray, out_arr: np.ndarray) -> None:
            for code, dest in ((2, hitB_chunks), (3, targ_chunks)):
                mc = mask & (out_arr == code)
                if np.any(mc):
                    st_m = states[mc]
                    dest.append(
                        {
                            "states": st_m,
                            "coords": self.state_coords[st_m],
                            "fc": fc[mc],
                            "lc": lc[mc],
                            "scores": scores[mc],
                            "weights": weights[mc],
                            "root_ids": root_ids[mc],
                        }
                    )

        done0 = outcome != 0
        if np.any(done0):
            _flush(done0, outcome)
            keep = ~done0
            states, fc, lc = states[keep], fc[keep], lc[keep]
            scores, weights, root_ids = scores[keep], weights[keep], root_ids[keep]
            outcome = outcome[keep]

        limit = self.max_steps if max_steps_run is None else int(max_steps_run)
        step = 0
        while states.size > 0 and step < limit:
            u = rng.random(states.size)
            nxt = (u[:, None] >= self.cdf[states]).sum(axis=1)
            nxt = np.minimum(nxt, n_cols - 1)
            total_steps += states.size

            is_abs = nxt >= n_t
            if np.any(is_abs):
                abs_code = nxt[is_abs] - n_t
                hit_A = abs_code == 0
                out_abs = np.where(hit_A, 1, 2).astype(np.int8)
                idx_abs = np.flatnonzero(is_abs)
                outcome[idx_abs] = out_abs
                hitB_sub = ~hit_A
                if np.any(hitB_sub):
                    ch_vals = (abs_code[hitB_sub] - 1).astype(np.int8)
                    fc[idx_abs[hitB_sub]] = ch_vals
                    lc[idx_abs[hitB_sub]] = ch_vals

            if np.any(~is_abs):
                cont_idx = np.flatnonzero(~is_abs)
                cont_st = nxt[~is_abs]
                states[cont_idx] = cont_st
                sc_new = self.score_by_state[cont_st]
                scores[cont_idx] = sc_new
                if l_target < 1.0:
                    reached = sc_new >= l_target
                    if np.any(reached):
                        outcome[cont_idx[reached]] = 3

            done = outcome != 0
            if np.any(done):
                _flush(done, outcome)
                keep = ~done
                states, fc, lc = states[keep], fc[keep], lc[keep]
                scores, weights, root_ids = scores[keep], weights[keep], root_ids[keep]
                outcome = outcome[keep]
            step += 1

        if max_steps_run is not None and states.size > 0:
            targ_chunks.append(
                {
                    "states": states,
                    "coords": self.state_coords[states],
                    "fc": fc,
                    "lc": lc,
                    "scores": scores,
                    "weights": weights,
                    "root_ids": root_ids,
                }
            )

        def _concat(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
            if not chunks:
                return {
                    "states": np.empty(0, dtype=np.int64),
                    "coords": np.empty((0, 2), dtype=np.float64),
                    "fc": np.empty(0, dtype=np.int8),
                    "lc": np.empty(0, dtype=np.int8),
                    "scores": np.empty(0, dtype=np.float64),
                    "weights": np.empty(0, dtype=np.float64),
                    "root_ids": np.empty(0, dtype=np.int64),
                }
            return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}

        return _concat(targ_chunks), _concat(hitB_chunks), total_steps, total_steps

    def trace_ams_trajectory(
        self,
        rng: np.random.Generator,
        start_state: int | None = None,
        prefix_states: np.ndarray | None = None,
        prefix_scores: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Trace one Model 1 trajectory until absorption, recording running-max envelope."""
        s = self.start_state if start_state is None else int(start_state)
        n_t = self.n_transient
        n_cols = self.cdf.shape[1]

        if prefix_states is not None and prefix_scores is not None:
            env_st = list(prefix_states.tolist())
            env_sc = list(prefix_scores.tolist())
            best_sc = env_sc[-1]
        else:
            sc0 = min(float(self.score_by_state[s]), 1.0 - 1e-12)
            env_st = [s]
            env_sc = [sc0]
            best_sc = sc0

        steps = 0
        outcome = 0
        fc_val = 0
        while steps < self.max_steps:
            u = float(rng.random())
            row = self.cdf[s]
            nxt = int(np.searchsorted(row, u, side="right"))
            if nxt >= n_cols:
                nxt = n_cols - 1
            steps += 1
            if nxt >= n_t:
                abs_code = nxt - n_t
                if abs_code == 0:
                    outcome = 1
                else:
                    outcome = 2
                    fc_val = abs_code - 1
                break
            s = nxt
            sc = min(float(self.score_by_state[s]), 1.0 - 1e-12)
            if sc > best_sc:
                best_sc = sc
                env_st.append(s)
                env_sc.append(sc)

        max_score = 1.0 if outcome == 2 else float(env_sc[-1])
        return {
            "outcome": outcome,
            "max_score": max_score,
            "fc": fc_val,
            "lc": fc_val,
            "env_states": np.array(env_st, dtype=np.int64),
            "env_scores": np.array(env_sc, dtype=np.float64),
            "steps": steps,
        }


class Model3Adapter:
    """Unified simulation & PDE-free surrogate adapter for d=8 rotated Model 3."""

    def __init__(
        self,
        cfg: Model3Config,
        max_steps: int = 1_000_000,
    ) -> None:
        self.cfg = cfg
        self.max_steps = int(max_steps)
        self.n_channels = 2  # 0 = minus (y <= 0), 1 = plus (y > 0)
        self.sigma = float(np.sqrt(2.0 * cfg.D * cfg.dt))

        mins = find_model3_minima(cfg)
        self.mins = mins
        self.ax = float(mins.u_A[0])
        self.ay = float(mins.u_A[1])
        self.bx = float(mins.u_B[0])
        self.by = float(mins.u_B[1])
        self.r_A2 = cfg.r_A * cfg.r_A
        self.r_B2 = cfg.r_B * cfg.r_B

        self.X_A = mins.X_A.copy()
        self.X_B = mins.X_B.copy()
        self.X_0 = mins.X_0.copy()
        self.X_mid = 0.5 * (self.X_A + self.X_B)
        diff = self.X_B - self.X_A
        self.d_hat = np.ascontiguousarray(diff / float(np.linalg.norm(diff)), dtype=np.float64)

        self._z_buf: np.ndarray | None = None
        self._z_rng: np.random.Generator | None = None
        self._z_pos: int = 0

    def eval_score(self, coords: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(coords, dtype=np.float64))
        s = (X - self.X_mid[None, :]) @ self.d_hat
        arg = np.clip(self.cfg.beta_surr * s, -35.0, 35.0)
        q = 1.0 / (1.0 + np.exp(-arg))
        q[arg >= 35.0] = 1.0
        q[arg <= -35.0] = 0.0
        return q

    def eval_score_scalar(self, X: np.ndarray) -> float:
        q, _ = surrogate_q_tilde_and_grad(X, self.X_A, self.X_B, self.cfg.beta_surr)
        return q

    def eval_score_grads(self, coords: np.ndarray) -> np.ndarray:
        q = self.eval_score(coords)
        return (self.cfg.beta_surr * q * (1.0 - q))[:, None] * self.d_hat[None, :]

    def init_walkers(self, m_init: int) -> dict[str, np.ndarray]:
        X_mat = np.tile(self.X_0, (m_init, 1))
        init_c = (1 if self.mins.u_0[1] > 0.0 else -1) if self.mins.u_0[0] >= 0.0 else 0
        q0 = self.eval_score_scalar(self.X_0)
        return {
            "coords": X_mat,
            "fc": np.full(m_init, init_c, dtype=np.int8),
            "lc": np.full(m_init, init_c, dtype=np.int8),
            "scores": np.full(m_init, q0, dtype=np.float64),
            "weights": np.full(m_init, 1.0 / m_init, dtype=np.float64),
            "root_ids": np.arange(m_init, dtype=np.int64),
        }

    @staticmethod
    def fc_to_channel(signs: np.ndarray) -> np.ndarray:
        return np.where(signs > 0, 1, 0).astype(np.int64)

    def oracle_stratum(self, walkers: dict[str, np.ndarray]) -> np.ndarray:
        """Oracle channel label for CSS_Oracle using latent y coordinate (Q^T X)."""
        fc = walkers["fc"]
        u = walkers["coords"] @ Q_SO8  # equivalent to (Q^T X^T)^T
        y_lat = u[:, 1]
        return np.where(fc != 0, np.where(fc > 0, 1, 0), np.where(y_lat > 0.0, 1, 0)).astype(np.int64)

    def advance_walkers(
        self,
        walkers: dict[str, np.ndarray],
        rng: np.random.Generator,
        l_target: float = 1.0,
        max_steps_run: int | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int, int]:
        n = walkers["weights"].size
        if n == 0:
            empty = {
                "coords": np.empty((0, 8), dtype=np.float64),
                "fc": np.empty(0, dtype=np.int8),
                "lc": np.empty(0, dtype=np.int8),
                "scores": np.empty(0, dtype=np.float64),
                "weights": np.empty(0, dtype=np.float64),
                "root_ids": np.empty(0, dtype=np.int64),
            }
            return empty, dict(empty), 0, 0

        X_mat = np.ascontiguousarray(walkers["coords"].copy(), dtype=np.float64)
        fc = walkers["fc"].copy()
        lc = walkers["lc"].copy()
        nc = np.zeros(n, dtype=np.int32)
        scores = walkers["scores"].copy()
        weights = walkers["weights"].copy()
        root_ids = walkers["root_ids"].copy()

        # Check walkers already inside A/B or >= l_target
        u_mat = X_mat @ Q_SO8
        dA0 = (u_mat[:, 0] - self.ax) ** 2 + (u_mat[:, 1] - self.ay) ** 2
        dB0 = (u_mat[:, 0] - self.bx) ** 2 + (u_mat[:, 1] - self.by) ** 2
        outcome = np.zeros(n, dtype=np.int8)
        outcome[dA0 <= self.r_A2] = 1
        outcome[(outcome == 0) & (dB0 <= self.r_B2)] = 2
        if l_target < 1.0:
            outcome[(outcome == 0) & (scores >= l_target)] = 3

        limit = self.max_steps if max_steps_run is None else int(max_steps_run)
        hitB_chunks: list[dict[str, np.ndarray]] = []
        targ_chunks: list[dict[str, np.ndarray]] = []
        total_steps = 0

        def _flush(mask: np.ndarray, out_arr: np.ndarray) -> None:
            for code, dest in ((2, hitB_chunks), (3, targ_chunks)):
                mc = mask & (out_arr == code)
                if np.any(mc):
                    dest.append(
                        {
                            "coords": X_mat[mc],
                            "fc": fc[mc],
                            "lc": lc[mc],
                            "scores": scores[mc],
                            "weights": weights[mc],
                            "root_ids": root_ids[mc],
                        }
                    )

        done0 = outcome != 0
        if np.any(done0):
            _flush(done0, outcome)

        buf_rows = 32768
        # A new stream must never consume normal draws from its predecessor.
        if self._z_rng is not rng or self._z_buf is None:
            self._z_rng = rng
            self._z_buf = rng.standard_normal((buf_rows, 8))
            self._z_pos = 0

        steps_arr = np.zeros(n, dtype=np.int64)
        cfg = self.cfg
        while np.any((outcome == 0) & (steps_arr < limit)):
            st_done, new_pos = _nb_advance_batch_model3(
                X_mat, fc, lc, nc, scores, outcome, steps_arr,
                self._z_buf, self._z_pos, l_target, limit,
                cfg.dt, self.sigma, Q_SO8, Q_SO8_T, LATENT_BOUNDS_LO, LATENT_BOUNDS_HI,
                self.ax, self.ay, self.r_A2, self.bx, self.by, self.r_B2,
                cfg.delta, cfg.x_bif, cfg.w_bif, cfg.alpha_asym, cfg.kappa_neck,
                cfg.gamma_bath, cfg.eta, OMEGA_BATH, C_BATH_X, C_BATH_Y,
                self.X_mid, self.d_hat, cfg.beta_surr,
            )
            total_steps += st_done
            self._z_pos = new_pos
            if self._z_pos >= buf_rows:
                self._z_buf = rng.standard_normal((buf_rows, 8))
                self._z_pos = 0

        newly_done = (~done0) & (outcome != 0)
        if np.any(newly_done):
            _flush(newly_done, outcome)

        still_active = outcome == 0
        if max_steps_run is not None and np.any(still_active):
            targ_chunks.append(
                {
                    "coords": X_mat[still_active],
                    "fc": fc[still_active],
                    "lc": lc[still_active],
                    "scores": scores[still_active],
                    "weights": weights[still_active],
                    "root_ids": root_ids[still_active],
                }
            )

        def _concat(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
            if not chunks:
                return {
                    "coords": np.empty((0, 8), dtype=np.float64),
                    "fc": np.empty(0, dtype=np.int8),
                    "lc": np.empty(0, dtype=np.int8),
                    "scores": np.empty(0, dtype=np.float64),
                    "weights": np.empty(0, dtype=np.float64),
                    "root_ids": np.empty(0, dtype=np.int64),
                }
            return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}

        return _concat(targ_chunks), _concat(hitB_chunks), total_steps, total_steps

    def trace_ams_trajectory(
        self,
        rng: np.random.Generator,
        X_start: np.ndarray | None = None,
        fc_start: int = 0,
        lc_start: int = 0,
        prefix_env: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Trace one 8D trajectory to absorption, recording running-max envelope in R^8."""
        buf_rows = 32768
        # A new stream must never consume normal draws from its predecessor.
        if self._z_rng is not rng or self._z_buf is None:
            self._z_rng = rng
            self._z_buf = rng.standard_normal((buf_rows, 8))
            self._z_pos = 0

        X_init = self.X_0.copy() if X_start is None else np.asarray(X_start, dtype=np.float64).copy()
        cap = 4096
        env_X = np.empty((cap, 8), dtype=np.float64)
        env_sc = np.empty(cap, dtype=np.float64)
        env_fc = np.empty(cap, dtype=np.int8)
        env_lc = np.empty(cap, dtype=np.int8)

        if prefix_env is not None:
            pX, psc, pfc, plc = prefix_env
            plen = pX.shape[0]
            if plen >= cap:
                cap = plen + 2048
                env_X = np.empty((cap, 8), dtype=np.float64)
                env_sc = np.empty(cap, dtype=np.float64)
                env_fc = np.empty(cap, dtype=np.int8)
                env_lc = np.empty(cap, dtype=np.int8)
            env_X[:plen] = pX
            env_sc[:plen] = psc
            env_fc[:plen] = pfc
            env_lc[:plen] = plc
            env_len = plen
        else:
            sc0 = min(self.eval_score_scalar(X_init), 1.0 - 1e-12)
            env_X[0] = X_init
            env_sc[0] = sc0
            env_fc[0] = fc_start
            env_lc[0] = lc_start
            env_len = 1

        u0 = Q_SO8_T @ X_init
        dA0 = (u0[0] - self.ax) ** 2 + (u0[1] - self.ay) ** 2
        dB0 = (u0[0] - self.bx) ** 2 + (u0[1] - self.by) ** 2
        if dA0 <= self.r_A2:
            return {
                "outcome": 1,
                "max_score": float(env_sc[env_len - 1]),
                "fc": fc_start,
                "lc": lc_start,
                "env": (env_X[:env_len].copy(), env_sc[:env_len].copy(), env_fc[:env_len].copy(), env_lc[:env_len].copy()),
                "steps": 0,
            }
        if dB0 <= self.r_B2:
            return {
                "outcome": 2,
                "max_score": 1.0,
                "fc": fc_start,
                "lc": lc_start,
                "env": (env_X[:env_len].copy(), env_sc[:env_len].copy(), env_fc[:env_len].copy(), env_lc[:env_len].copy()),
                "steps": 0,
            }

        X_cur = X_init
        cfc, clc = int(fc_start), int(lc_start)
        total_steps = 0
        outcome = 0
        cfg = self.cfg

        while total_steps < self.max_steps:
            out, X_new, nfc, nlc, n_env_len, st, new_pos = _nb_trace_single_ams_model3(
                X_cur, cfc, clc, self._z_buf, self._z_pos,
                self.max_steps - total_steps,
                cfg.dt, self.sigma, Q_SO8, Q_SO8_T, LATENT_BOUNDS_LO, LATENT_BOUNDS_HI,
                self.ax, self.ay, self.r_A2, self.bx, self.by, self.r_B2,
                cfg.delta, cfg.x_bif, cfg.w_bif, cfg.alpha_asym, cfg.kappa_neck,
                cfg.gamma_bath, cfg.eta, OMEGA_BATH, C_BATH_X, C_BATH_Y,
                self.X_mid, self.d_hat, cfg.beta_surr,
                env_X, env_sc, env_fc, env_lc, env_len,
            )
            total_steps += st
            self._z_pos = new_pos
            env_len = n_env_len
            X_cur = X_new
            cfc, clc = nfc, nlc
            if out != -1:
                outcome = out
                break
            self._z_buf = rng.standard_normal((buf_rows, 8))
            self._z_pos = 0

        max_score = 1.0 if outcome == 2 else float(env_sc[env_len - 1])
        return {
            "outcome": outcome,
            "max_score": max_score,
            "fc": cfc,
            "lc": clc,
            "env": (env_X[:env_len].copy(), env_sc[:env_len].copy(), env_fc[:env_len].copy(), env_lc[:env_len].copy()),
            "steps": total_steps,
        }
