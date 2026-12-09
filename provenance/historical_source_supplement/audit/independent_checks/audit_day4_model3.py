"""Clean-room DAY 4 Audit (AGENT-5): Independent Model 3 (d=8) Reproduction, 2D-Limit PDE Check,
Ground Truth Check, and Adversarial Floppy-Bath (omega_1 = 0.04) Hijacking Verification.

STRICT INDEPENDENCE:
- Zero imports from `erebus` or `src/`.
- Uses held-out auditor seeds strictly within 900000..999999:
  - 900200..900263 (R=64 held-out comparison + omega_1=0.04 failure test)
  - 900265..900269 (5-seed held-out pilot budget match)
  - 900270..900299 (R=30 held-out high-budget CSS_Oracle 8D ground truth)
- CPU FP64 for all PDE solves and 8D rotated SDE integration.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import numba as nb
import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp
import scipy.sparse.linalg as spla


OMEGA_BATH_NOMINAL = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=np.float64)
C_BATH_X = np.array([0.6, -0.6, 0.6, -0.6, 0.6, -0.6], dtype=np.float64)
C_BATH_Y = np.array([0.6, 0.6, -0.6, -0.6, 0.6, -0.6], dtype=np.float64)
LO_BOUNDS = np.array([-1.8, -2.0, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5], dtype=np.float64)
HI_BOUNDS = np.array([1.8, 2.0, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5], dtype=np.float64)

CONDITIONS = [
    {"cond_id": "M3_Early_Mod", "x_bif": -0.85, "D": 0.059, "delta": 0.20},
    {"cond_id": "M3_Early_Ext", "x_bif": -0.85, "D": 0.055, "delta": 0.30},
    {"cond_id": "M3_Late_Mod", "x_bif": -0.12, "D": 0.069, "delta": 0.38},
    {"cond_id": "M3_Late_Ext", "x_bif": -0.12, "D": 0.066, "delta": 0.76},
]


# =============================================================================
# 1. Clean-Room SO(8), Potential, Gradient, and Stationary Minima
# =============================================================================
def build_so8(seed: int = 42) -> np.ndarray:
    ss = np.random.SeedSequence(seed)
    rng = np.random.Generator(np.random.PCG64(ss))
    A = rng.standard_normal((8, 8))
    Q, R = np.linalg.qr(A)
    signs = np.where(np.diag(R) >= 0.0, 1.0, -1.0)
    Q = Q * signs[None, :]
    if np.linalg.det(Q) < 0.0:
        Q[:, 0] *= -1.0
    return np.ascontiguousarray(Q, dtype=np.float64)


def potential_v_8d(
    u: np.ndarray, delta: float, x_bif: float, gamma_bath: float, omega: np.ndarray,
    w_bif: float = 0.18, alpha_asym: float = 0.15, kappa_neck: float = 2.0,
) -> float:
    x, y = float(u[0]), float(u[1])
    z = u[2:]
    sig = 0.5 * (1.0 + np.tanh((x - x_bif) / w_bif))
    A_xy = 0.25 * (y * y - 1.0) ** 2 + x * x * y * y + delta * y
    B_y = 0.5 * kappa_neck * (y * y)
    v_core = (x * x - 1.0) ** 2 + alpha_asym * ((x**3) / 3.0 - x) + sig * A_xy + (1.0 - sig) * B_y
    res = z - gamma_bath * (C_BATH_X * x + C_BATH_Y * y)
    return float(v_core + 0.5 * np.sum(omega * res * res))


def grad_v_8d(
    u: np.ndarray, delta: float, x_bif: float, gamma_bath: float, omega: np.ndarray,
    w_bif: float = 0.18, alpha_asym: float = 0.15, kappa_neck: float = 2.0,
) -> np.ndarray:
    x, y = float(u[0]), float(u[1])
    z = u[2:]
    sig = 0.5 * (1.0 + np.tanh((x - x_bif) / w_bif))
    dsig = (2.0 / w_bif) * sig * (1.0 - sig)
    A_xy = 0.25 * (y * y - 1.0) ** 2 + x * x * y * y + delta * y
    B_y = 0.5 * kappa_neck * (y * y)
    dv_dx = 4.0 * x * (x * x - 1.0) + alpha_asym * (x * x - 1.0) + dsig * (A_xy - B_y) + sig * (2.0 * x * y * y)
    dv_dy = sig * (y * (y * y - 1.0) + 2.0 * x * x * y + delta) + (1.0 - sig) * (kappa_neck * y)
    res = z - gamma_bath * (C_BATH_X * x + C_BATH_Y * y)
    w_res = omega * res
    dv_dx -= gamma_bath * float(np.sum(C_BATH_X * w_res))
    dv_dy -= gamma_bath * float(np.sum(C_BATH_Y * w_res))
    g = np.empty(8, dtype=np.float64)
    g[0], g[1], g[2:] = dv_dx, dv_dy, w_res
    return g


def find_minima_8d(
    delta: float, x_bif: float, gamma_bath: float, omega: np.ndarray, Q: np.ndarray,
) -> dict:
    def _solve_well(xg: float, yg: float):
        u0 = np.concatenate([[xg, yg], gamma_bath * (C_BATH_X * xg + C_BATH_Y * yg)])
        res = opt.minimize(
            lambda u: potential_v_8d(u, delta, x_bif, gamma_bath, omega),
            u0,
            jac=lambda u: grad_v_8d(u, delta, x_bif, gamma_bath, omega),
            method="BFGS",
            options={"gtol": 1e-13, "maxiter": 500},
        )
        u_opt = np.asarray(res.x, dtype=np.float64)
        eps = 1e-6
        for _ in range(5):
            gc = grad_v_8d(u_opt, delta, x_bif, gamma_bath, omega)
            if float(np.linalg.norm(gc)) < 1e-14:
                break
            H = np.empty((8, 8), dtype=np.float64)
            for j in range(8):
                e = np.zeros(8); e[j] = eps
                H[:, j] = (grad_v_8d(u_opt + e, delta, x_bif, gamma_bath, omega) - grad_v_8d(u_opt - e, delta, x_bif, gamma_bath, omega)) / (2.0 * eps)
            H = 0.5 * (H + H.T)
            step = np.linalg.solve(H, gc)
            if float(np.linalg.norm(step)) > 0.2:
                break
            u_opt -= step
        H = np.empty((8, 8), dtype=np.float64)
        for j in range(8):
            e = np.zeros(8); e[j] = eps
            H[:, j] = (grad_v_8d(u_opt + e, delta, x_bif, gamma_bath, omega) - grad_v_8d(u_opt - e, delta, x_bif, gamma_bath, omega)) / (2.0 * eps)
        H = 0.5 * (H + H.T)
        return u_opt, float(np.linalg.norm(grad_v_8d(u_opt, delta, x_bif, gamma_bath, omega))), float(np.min(np.linalg.eigvalsh(H)))

    u_A, gnA, eigA = _solve_well(-1.0, -0.5 * delta)
    u_B, gnB, eigB = _solve_well(1.0, -delta)
    x0_l, y0_l = float(u_A[0]) + 0.45, float(u_A[1])
    u_0 = np.concatenate([[x0_l, y0_l], gamma_bath * (C_BATH_X * x0_l + C_BATH_Y * y0_l)])
    return {
        "u_A": u_A, "u_B": u_B, "u_0": u_0,
        "X_A": Q @ u_A, "X_B": Q @ u_B, "X_0": Q @ u_0,
        "grad_norm_A": gnA, "grad_norm_B": gnB,
        "min_hess_eig_A": eigA, "min_hess_eig_B": eigB,
    }


# =============================================================================
# 2. Independent 2D-Limit (gamma_bath=0, eta=0.08) PDE & Exact Backward-PDE Lambda_+^eff
# =============================================================================
def _drift_2d(
    X: np.ndarray, Y: np.ndarray, delta: float, x_bif: float, eta: float = 0.08,
    w_bif: float = 0.18, alpha_asym: float = 0.15, kappa_neck: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    sig = 0.5 * (1.0 + np.tanh((X - x_bif) / w_bif))
    dsig = (2.0 / w_bif) * sig * (1.0 - sig)
    A_xy = 0.25 * (Y * Y - 1.0) ** 2 + X * X * Y * Y + delta * Y
    B_y = 0.5 * kappa_neck * (Y * Y)
    dv_dx = 4.0 * X * (X * X - 1.0) + alpha_asym * (X * X - 1.0) + dsig * (A_xy - B_y) + sig * (2.0 * X * Y * Y)
    dv_dy = sig * (Y * (Y * Y - 1.0) + 2.0 * X * X * Y + delta) + (1.0 - sig) * (kappa_neck * Y)
    fac = eta * np.exp(-(X * X + Y * Y))
    return -dv_dx + fac * (-Y), -dv_dy + fac * X


def _solve_2d_bvp(
    x: np.ndarray, y: np.ndarray, bx: np.ndarray, by: np.ndarray, D: float,
    dir_mask: np.ndarray, dir_vals: np.ndarray,
) -> tuple[np.ndarray, sparse.csc_matrix]:
    nx, ny = x.size, y.size
    dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
    idx2, idy2 = 1.0 / (dx * dx), 1.0 / (dy * dy)
    wx_p = D * idx2 + bx / (2.0 * dx)
    wx_m = D * idx2 - bx / (2.0 * dx)
    wy_p = D * idy2 + by / (2.0 * dy)
    wy_m = D * idy2 - by / (2.0 * dy)
    wx_p[0, :], wx_m[0, :] = 2.0 * D * idx2, 0.0
    wx_m[-1, :], wx_p[-1, :] = 2.0 * D * idx2, 0.0
    wy_p[:, 0], wy_m[:, 0] = 2.0 * D * idy2, 0.0
    wy_m[:, -1], wy_p[:, -1] = 2.0 * D * idy2, 0.0

    free = ~dir_mask
    wxp = np.where(free, wx_p, 0.0)
    wxm = np.where(free, wx_m, 0.0)
    wyp = np.where(free, wy_p, 0.0)
    wym = np.where(free, wy_m, 0.0)
    diag = np.where(free, -(wxp + wxm + wyp + wym), 1.0)

    N = nx * ny
    idx = np.arange(N, dtype=np.int64).reshape(nx, ny)
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [diag.ravel()]
    for msk, rs, cs, ws in (
        (free[:-1, :], idx[:-1, :], idx[1:, :], wxp[:-1, :]),
        (free[1:, :], idx[1:, :], idx[:-1, :], wxm[1:, :]),
        (free[:, :-1], idx[:, :-1], idx[:, 1:], wyp[:, :-1]),
        (free[:, 1:], idx[:, 1:], idx[:, :-1], wym[:, 1:]),
    ):
        if np.any(msk):
            rows.append(rs[msk]); cols.append(cs[msk]); vals.append(ws[msk])
    A_mat = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    df = dir_mask.ravel()
    ff = ~df
    u = np.zeros(N, dtype=np.float64)
    u[df] = dir_vals.ravel()[df]
    A_ff = A_mat[ff, :][:, ff]
    A_fd = A_mat[ff, :][:, df]
    u[ff] = spla.spsolve(A_ff, -A_fd @ u[df])
    return u.reshape(nx, ny), A_mat


def bilinear_2d(xg: np.ndarray, yg: np.ndarray, fld: np.ndarray, xq: float, yq: float) -> float:
    fx = (xq - xg[0]) / (xg[1] - xg[0])
    fy = (yq - yg[0]) / (yg[1] - yg[0])
    ix = int(np.clip(np.floor(fx), 0, xg.size - 2))
    iy = int(np.clip(np.floor(fy), 0, yg.size - 2))
    wx, wy = np.clip(fx - ix, 0.0, 1.0), np.clip(fy - iy, 0.0, 1.0)
    return float(
        (1.0 - wx) * (1.0 - wy) * fld[ix, iy]
        + wx * (1.0 - wy) * fld[ix + 1, iy]
        + (1.0 - wx) * wy * fld[ix, iy + 1]
        + wx * wy * fld[ix + 1, iy + 1]
    )


def verify_2d_limit_pde(D: float, delta: float, x_bif: float, nx_pde: int = 601, nx_lam: int = 361) -> dict:
    mins = find_minima_8d(delta, x_bif, 0.0, OMEGA_BATH_NOMINAL, np.eye(8))
    ax, ay = float(mins["u_A"][0]), float(mins["u_A"][1])
    bx_pt, by_pt = float(mins["u_B"][0]), float(mins["u_B"][1])
    x0_pt = (float(mins["u_0"][0]), float(mins["u_0"][1]))

    # 1. 601x601 reference PDE check
    x = np.linspace(-1.8, 1.8, nx_pde, dtype=np.float64)
    y = np.linspace(-2.0, 2.0, nx_pde, dtype=np.float64)
    ix0 = int(np.argmin(np.abs(x)))
    iy0 = int(np.argmin(np.abs(y)))
    X, Y = np.meshgrid(x, y, indexing="ij")
    bx, by = _drift_2d(X, Y, delta, x_bif, eta=0.08)
    mask_A = (X - ax) ** 2 + (Y - ay) ** 2 <= 0.04
    mask_B = (X - bx_pt) ** 2 + (Y - by_pt) ** 2 <= 0.04
    dv_q = np.zeros((nx_pde, nx_pde)); dv_q[mask_B] = 1.0
    q_star, _ = _solve_2d_bvp(x, y, bx, by, D, mask_A | mask_B, dv_q)

    xl = x[: ix0 + 1]
    mAl = mask_A[: ix0 + 1, :]
    dl = mAl.copy(); dl[-1, :] = True
    q_div = q_star[ix0, :]
    bcp = np.where(y > 1e-12, q_div, 0.0); bcp[iy0] = 0.5 * q_div[iy0]
    bcm = np.where(y < -1e-12, q_div, 0.0); bcm[iy0] = 0.5 * q_div[iy0]
    dvp = np.zeros_like(dl, dtype=np.float64); dvp[-1, :] = bcp
    dvm = np.zeros_like(dl, dtype=np.float64); dvm[-1, :] = bcm
    pp, _ = _solve_2d_bvp(xl, y, bx[: ix0 + 1], by[: ix0 + 1], D, dl, dvp)
    pm, _ = _solve_2d_bvp(xl, y, bx[: ix0 + 1], by[: ix0 + 1], D, dl, dvm)

    p0 = bilinear_2d(x, y, q_star, *x0_pt)
    pp0 = bilinear_2d(xl, y, pp, *x0_pt)
    wp0 = pp0 / p0

    # 2. Exact Backward-PDE Lambda_+^eff at nx_lam x nx_lam (checks Phi_+ <= 1.0 & martingale error)
    xs = np.linspace(-1.8, 1.8, nx_lam, dtype=np.float64)
    ys = np.linspace(-2.0, 2.0, nx_lam, dtype=np.float64)
    ixs0 = int(np.argmin(np.abs(xs)))
    iys0 = int(np.argmin(np.abs(ys)))
    Xs, Ys = np.meshgrid(xs, ys, indexing="ij")
    bxs, bys = _drift_2d(Xs, Ys, delta, x_bif, eta=0.08)
    mAs = (Xs - ax) ** 2 + (Ys - ay) ** 2 <= 0.04
    mBs = (Xs - bx_pt) ** 2 + (Ys - by_pt) ** 2 <= 0.04
    dvqs = np.zeros((nx_lam, nx_lam)); dvqs[mBs] = 1.0
    qs, _ = _solve_2d_bvp(xs, ys, bxs, bys, D, mAs | mBs, dvqs)
    xls = xs[: ixs0 + 1]
    mAsl = mAs[: ixs0 + 1, :]
    dls = mAsl.copy(); dls[-1, :] = True
    qds = qs[ixs0, :]
    ind_sig = np.where(ys > 1e-12, 1.0, 0.0); ind_sig[iys0] = 0.5
    dvps = np.zeros_like(dls, dtype=np.float64); dvps[-1, :] = ind_sig * qds
    pps, _ = _solve_2d_bvp(xls, ys, bxs[: ixs0 + 1], bys[: ixs0 + 1], D, dls, dvps)

    p0s = bilinear_2d(xs, ys, qs, *x0_pt)
    pp0s = bilinear_2d(xls, ys, pps, *x0_pt)
    wp0s = pp0s / p0s
    ql = qs[: ixs0 + 1, :]
    chil = np.where(ql > 1e-15, np.clip(pps / np.maximum(ql, 1e-15), 0.0, 1.0), 0.5)

    levels = np.concatenate([[p0s], np.geomspace(p0s * 1.4, 0.95, 20), [1.0]])
    phi_vals = np.zeros_like(levels)
    mart_errs = np.zeros_like(levels)

    bxl, byl = bxs[: ixs0 + 1], bys[: ixs0 + 1]
    for i in range(1, levels.size - 1):
        ell = float(levels[i])
        sig_col = np.zeros_like(mAsl, dtype=bool); sig_col[-1, :] = True
        in_iso = ql >= ell
        dm = mAsl | sig_col | in_iso
        dv_g = np.zeros_like(ql); dv_g[in_iso] = chil[in_iso] ** 2; dv_g[-1, :] = ind_sig * np.minimum(1.0, qds / ell)
        dv_m = np.zeros_like(ql); dv_m[in_iso] = chil[in_iso]; dv_m[-1, :] = ind_sig * np.minimum(1.0, qds / ell)
        dv_r = np.zeros_like(ql); dv_r[in_iso] = 1.0; dv_r[-1, :] = np.minimum(1.0, qds / ell)

        g_sol, _ = _solve_2d_bvp(xls, ys, bxl, byl, D, dm, dv_g)
        m_sol, _ = _solve_2d_bvp(xls, ys, bxl, byl, D, dm, dv_m)
        r_sol, _ = _solve_2d_bvp(xls, ys, bxl, byl, D, dm, dv_r)

        gv = bilinear_2d(xls, ys, g_sol, *x0_pt)
        mv = bilinear_2d(xls, ys, m_sol, *x0_pt)
        rv = bilinear_2d(xls, ys, r_sol, *x0_pt)
        e2 = gv / rv
        e1 = mv / rv
        mart_errs[i] = abs(e1 - wp0s)
        phi_vals[i] = np.clip((e2 - wp0s * wp0s) / (wp0s * (1.0 - wp0s)), 0.0, 1.2)
    phi_vals[-1] = 1.0
    lam_true = float(np.trapezoid(phi_vals, np.log(levels)))

    return {
        "p_2d_601": p0,
        "w_plus_2d_601": wp0,
        "q_on_sigma_min": float(np.min(q_div)),
        "q_on_sigma_max": float(np.max(q_div)),
        "cons_err_linf": float(np.max(np.abs(pp + pm - ql))) if False else float(np.max(np.abs(pp + pm - q_star[: ix0 + 1]))),
        "lambda_plus_eff_exact_pde": lam_true,
        "abs_ln_p": float(-np.log(p0)),
        "lambda_ratio_exact": lam_true / float(-np.log(p0)),
        "max_phi_plus": float(np.max(phi_vals)),
        "max_mart_err": float(np.max(mart_errs)),
    }


# =============================================================================
# 3. Clean-Room Numba FP64 8D Rotated Stepper + AMS_surr / IOWS_surr / CSS_Oracle
# =============================================================================
@nb.njit(cache=True)
def _cr3_step_state(
    X_cur: np.ndarray, u_cur: np.ndarray, b_u: np.ndarray, b_X: np.ndarray,
    X_new: np.ndarray, u_new: np.ndarray, z_row: np.ndarray,
    dt: float, sigma: float, Q: np.ndarray, QT: np.ndarray,
    delta: float, x_bif: float, gamma_bath: float, eta: float, omega: np.ndarray,
    cx: np.ndarray, cy: np.ndarray, lo: np.ndarray, hi: np.ndarray,
) -> tuple[float, float]:
    x_prev, y_prev = u_cur[0], u_cur[1]
    sig = 0.5 * (1.0 + np.tanh((x_prev - x_bif) / 0.18))
    dsig = (2.0 / 0.18) * sig * (1.0 - sig)
    x2, y2 = x_prev * x_prev, y_prev * y_prev
    A_xy = 0.25 * (y2 - 1.0) * (y2 - 1.0) + x2 * y2 + delta * y_prev
    B_y = 0.5 * 2.0 * y2
    dv_dx = 4.0 * x_prev * (x2 - 1.0) + 0.15 * (x2 - 1.0) + dsig * (A_xy - B_y) + sig * (2.0 * x_prev * y2)
    dv_dy = sig * (y_prev * (y2 - 1.0) + 2.0 * x2 * y_prev + delta) + (1.0 - sig) * (2.0 * y_prev)

    bx_sum, by_sum = 0.0, 0.0
    for m in range(6):
        res = u_cur[2 + m] - gamma_bath * (cx[m] * x_prev + cy[m] * y_prev)
        wr = omega[m] * res
        b_u[2 + m] = -wr
        bx_sum += cx[m] * wr
        by_sum += cy[m] * wr
    dv_dx -= gamma_bath * bx_sum
    dv_dy -= gamma_bath * by_sum
    fac = eta * np.exp(-(x2 + y2))
    b_u[0] = -dv_dx + fac * (-y_prev)
    b_u[1] = -dv_dy + fac * x_prev

    for i in range(8):
        s = 0.0
        for j in range(8):
            s += Q[i, j] * b_u[j]
        X_new[i] = X_cur[i] + s * dt + sigma * z_row[i]

    for i in range(8):
        s = 0.0
        for j in range(8):
            s += QT[i, j] * X_new[j]
        if s < lo[i]:
            s = 2.0 * lo[i] - s
            if s > hi[i]:
                s = lo[i]
        elif s > hi[i]:
            s = 2.0 * hi[i] - s
            if s < lo[i]:
                s = hi[i]
        u_new[i] = s

    for i in range(8):
        s = 0.0
        for j in range(8):
            s += Q[i, j] * u_new[j]
        X_cur[i] = s
        u_cur[i] = u_new[i]
    return x_prev, y_prev


@nb.njit(cache=True)
def _cr3_surr_score(X: np.ndarray, X_mid: np.ndarray, d_hat: np.ndarray) -> float:
    s = 0.0
    for j in range(8):
        s += (X[j] - X_mid[j]) * d_hat[j]
    arg = 5.0 * s
    if arg > 35.0:
        return 1.0
    if arg < -35.0:
        return 0.0
    return 1.0 / (1.0 + np.exp(-arg))


@nb.njit(cache=True)
def _cr3_trace_ams(
    X_init: np.ndarray, fc_init: int, lc_init: int,
    z_buf: np.ndarray, z_pos: int, max_steps: int, dt: float, sigma: float,
    Q: np.ndarray, QT: np.ndarray, ax: float, ay: float, bx: float, by: float,
    delta: float, x_bif: float, gamma_bath: float, eta: float,
    omega: np.ndarray, cx: np.ndarray, cy: np.ndarray, lo: np.ndarray, hi: np.ndarray,
    X_mid: np.ndarray, d_hat: np.ndarray,
    env_X: np.ndarray, env_sc: np.ndarray, env_fc: np.ndarray, env_lc: np.ndarray, elen: int,
) -> tuple[int, np.ndarray, int, int, int, int, int]:
    X_cur = X_init.copy()
    u_cur = np.empty(8, dtype=np.float64)
    for i in range(8):
        s = 0.0
        for j in range(8):
            s += QT[i, j] * X_cur[j]
        u_cur[i] = s
    b_u = np.empty(8, dtype=np.float64)
    b_X = np.empty(8, dtype=np.float64)
    X_new = np.empty(8, dtype=np.float64)
    u_new = np.empty(8, dtype=np.float64)

    fci, lci = fc_init, lc_init
    best = env_sc[elen - 1]
    cap = env_X.shape[0]
    steps = 0
    z_cap = z_buf.shape[0]
    while steps < max_steps:
        if z_pos >= z_cap:
            return -1, X_cur, fci, lci, elen, steps, z_pos
        xp, yp = _cr3_step_state(
            X_cur, u_cur, b_u, b_X, X_new, u_new, z_buf[z_pos], dt, sigma,
            Q, QT, delta, x_bif, gamma_bath, eta, omega, cx, cy, lo, hi,
        )
        z_pos += 1
        steps += 1
        xn, yn = u_cur[0], u_cur[1]
        if xp < 0.0 and xn >= 0.0:
            denom = xn - xp
            alpha = (-xp / denom) if denom > 0.0 else 1.0
            yc = yp + alpha * (yn - yp)
            sgn = 1 if yc > 0.0 else -1
            if fci == 0:
                fci = sgn
            lci = sgn
        if (xn - ax) * (xn - ax) + (yn - ay) * (yn - ay) <= 0.04:
            return 1, X_cur, fci, lci, elen, steps, z_pos
        if (xn - bx) * (xn - bx) + (yn - by) * (yn - by) <= 0.04:
            return 2, X_cur, fci, lci, elen, steps, z_pos
        sc = _cr3_surr_score(X_cur, X_mid, d_hat)
        if sc >= 1.0 - 1e-12:
            sc = 1.0 - 1e-12
        if sc > best:
            best = sc
            if elen < cap:
                for d in range(8):
                    env_X[elen, d] = X_cur[d]
                env_sc[elen] = sc
                env_fc[elen] = fci
                env_lc[elen] = lci
                elen += 1
    return 0, X_cur, fci, lci, elen, steps, z_pos


@nb.njit(cache=True)
def _cr3_advance_to_level(
    X_mat: np.ndarray, fc: np.ndarray, lc: np.ndarray, sc: np.ndarray, out: np.ndarray,
    z_buf: np.ndarray, z_pos: int, l_target: float, max_steps: int, dt: float, sigma: float,
    Q: np.ndarray, QT: np.ndarray, ax: float, ay: float, bx: float, by: float,
    delta: float, x_bif: float, gamma_bath: float, eta: float,
    omega: np.ndarray, cx: np.ndarray, cy: np.ndarray, lo: np.ndarray, hi: np.ndarray,
    X_mid: np.ndarray, d_hat: np.ndarray,
) -> tuple[int, int]:
    n = X_mat.shape[0]
    steps_done = 0
    z_cap = z_buf.shape[0]
    X_cur = np.empty(8, dtype=np.float64)
    u_cur = np.empty(8, dtype=np.float64)
    b_u = np.empty(8, dtype=np.float64)
    b_X = np.empty(8, dtype=np.float64)
    X_new = np.empty(8, dtype=np.float64)
    u_new = np.empty(8, dtype=np.float64)

    for i in range(n):
        if out[i] != 0:
            continue
        for d in range(8):
            X_cur[d] = X_mat[i, d]
        for r in range(8):
            s = 0.0
            for c in range(8):
                s += QT[r, c] * X_cur[c]
            u_cur[r] = s
        fci, lci, sci = fc[i], lc[i], sc[i]
        st = 0
        while st < max_steps:
            if z_pos >= z_cap:
                for d in range(8):
                    X_mat[i, d] = X_cur[d]
                fc[i], lc[i], sc[i] = fci, lci, sci
                return steps_done, z_pos
            xp, yp = _cr3_step_state(
                X_cur, u_cur, b_u, b_X, X_new, u_new, z_buf[z_pos], dt, sigma,
                Q, QT, delta, x_bif, gamma_bath, eta, omega, cx, cy, lo, hi,
            )
            z_pos += 1
            st += 1
            steps_done += 1
            xn, yn = u_cur[0], u_cur[1]
            if xp < 0.0 and xn >= 0.0:
                denom = xn - xp
                alpha = (-xp / denom) if denom > 0.0 else 1.0
                yc = yp + alpha * (yn - yp)
                sgn = 1 if yc > 0.0 else -1
                if fci == 0:
                    fci = sgn
                lci = sgn
            if (xn - ax) * (xn - ax) + (yn - ay) * (yn - ay) <= 0.04:
                out[i] = 1
                sci = 0.0
                break
            if (xn - bx) * (xn - bx) + (yn - by) * (yn - by) <= 0.04:
                out[i] = 2
                sci = 1.0
                break
            sci = _cr3_surr_score(X_cur, X_mid, d_hat)
            if l_target < 1.0 and sci >= l_target:
                out[i] = 3
                break
        for d in range(8):
            X_mat[i, d] = X_cur[d]
        fc[i], lc[i], sc[i] = fci, lci, sci
    return steps_done, z_pos


def make_levels_surr(q0: float) -> list[float]:
    lo = min(0.25, max(q0 * 1.35, 1e-3))
    interior = list(np.geomspace(lo, 0.35, 6))
    return sorted({float(v) for v in interior + [0.55, 0.80] if v > q0 + 1e-12 and v < 1.0}) + [1.0]


def _systematic_counts(kappa: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = kappa.size
    if n == 0:
        return np.empty(0, dtype=np.int64)
    cum = np.cumsum(kappa)
    tot = float(cum[-1])
    if tot <= 0.0:
        return np.zeros(n, dtype=np.int64)
    u = float(rng.random())
    n_ticks = max(0, int(np.ceil(tot - u)))
    if n_ticks == 0:
        return np.zeros(n, dtype=np.int64)
    ticks = u + np.arange(n_ticks, dtype=np.float64)
    idx = np.minimum(np.searchsorted(cum, ticks, side="right"), n - 1)
    return np.bincount(idx, minlength=n).astype(np.int64)


def run_cr3_ams(
    mins: dict, D: float, delta: float, x_bif: float, omega: np.ndarray, Q: np.ndarray,
    N_ams: int, seed: int, gamma_bath: float = 0.25, eta: float = 0.08, dt: float = 5e-4,
) -> dict:
    assert 900000 <= seed <= 999999
    rng = np.random.default_rng(seed)
    QT = np.ascontiguousarray(Q.T, dtype=np.float64)
    ax, ay = float(mins["u_A"][0]), float(mins["u_A"][1])
    bx, by = float(mins["u_B"][0]), float(mins["u_B"][1])
    X_A, X_B, X_0 = mins["X_A"], mins["X_B"], mins["X_0"]
    X_mid = 0.5 * (X_A + X_B)
    d_hat = (X_B - X_A) / float(np.linalg.norm(X_B - X_A))
    sigma = float(np.sqrt(2.0 * D * dt))
    max_steps = 1_000_000
    buf_rows = 32768
    z_buf = rng.standard_normal((buf_rows, 8))
    z_pos = 0

    def trace_traj(X_init, fci, lci, prefix=None):
        nonlocal z_buf, z_pos
        cap = 4096
        if prefix is not None:
            pX, psc, pfc, plc = prefix
            plen = psc.size
            if plen >= cap:
                cap = plen + 2048
            eX = np.empty((cap, 8), dtype=np.float64)
            esc = np.empty(cap, dtype=np.float64)
            efc = np.empty(cap, dtype=np.int8)
            elc = np.empty(cap, dtype=np.int8)
            eX[:plen], esc[:plen], efc[:plen], elc[:plen] = pX, psc, pfc, plc
            elen = plen
        else:
            sc0 = min(float(_cr3_surr_score(X_init, X_mid, d_hat)), 1.0 - 1e-12)
            eX = np.empty((cap, 8), dtype=np.float64)
            esc = np.empty(cap, dtype=np.float64)
            efc = np.empty(cap, dtype=np.int8)
            elc = np.empty(cap, dtype=np.int8)
            eX[0], esc[0], efc[0], elc[0] = X_init, sc0, fci, lci
            elen = 1
        Xc = X_init.copy()
        cfc, clc = int(fci), int(lci)
        tot_st = 0
        out = 0
        while tot_st < max_steps:
            o, Xn, nfc, nlc, nlen, st, nzp = _cr3_trace_ams(
                Xc, cfc, clc, z_buf, z_pos, max_steps - tot_st, dt, sigma,
                Q, QT, ax, ay, bx, by, delta, x_bif, gamma_bath, eta,
                omega, C_BATH_X, C_BATH_Y, LO_BOUNDS, HI_BOUNDS,
                X_mid, d_hat, eX, esc, efc, elc, elen,
            )
            tot_st += st
            z_pos = nzp
            elen = nlen
            Xc, cfc, clc = Xn, nfc, nlc
            if o != -1:
                out = o
                break
            z_buf = rng.standard_normal((buf_rows, 8))
            z_pos = 0
        msc = 1.0 if out == 2 else float(esc[elen - 1])
        return out, msc, cfc, clc, (eX[:elen].copy(), esc[:elen].copy(), efc[:elen].copy(), elc[:elen].copy()), tot_st

    trajs = []
    tot_fe = 0
    for r in range(N_ams):
        out, msc, fcv, lcv, env, st = trace_traj(X_0, 0, 0)
        tot_fe += st
        trajs.append([out, msc, fcv, lcv, env, r])

    w_global = 1.0
    max_sc = np.array([t[1] for t in trajs], dtype=np.float64)
    for _ in range(50000):
        L_m = float(np.sort(max_sc)[0])
        if L_m >= 1.0:
            break
        kill = np.flatnonzero(max_sc <= L_m)
        surv = np.flatnonzero(max_sc > L_m)
        if surv.size == 0:
            w_global = 0.0
            break
        w_global *= surv.size / float(N_ams)
        parents = rng.choice(surv, size=kill.size, replace=True)
        for ki, pi in zip(kill, parents):
            pX, psc, pfc, plc = trajs[int(pi)][4]
            isp = int(np.searchsorted(psc, L_m, side="right"))
            if isp >= psc.size:
                isp = psc.size - 1
            out, msc, fcv, lcv, env, st = trace_traj(
                pX[isp], int(pfc[isp]), int(plc[isp]),
                prefix=(pX[: isp + 1], psc[: isp + 1], pfc[: isp + 1], plc[: isp + 1]),
            )
            tot_fe += st
            trajs[int(ki)] = [out, msc, fcv, lcv, env, trajs[int(pi)][5]]
            max_sc[int(ki)] = msc

    hw, hfc, hlc, hroots = [], [], [], []
    for t in trajs:
        if t[0] == 2:
            hw.append(w_global / N_ams)
            hfc.append(1 if t[2] > 0 else 0)
            hlc.append(1 if t[3] > 0 else 0)
            hroots.append(t[5])
    hw = np.array(hw, dtype=np.float64)
    hfc = np.array(hfc, dtype=np.int64)
    hlc = np.array(hlc, dtype=np.int64)
    p_hat = float(np.sum(hw))
    pp_hat = float(np.sum(hw[hfc == 1])) if hw.size > 0 else 0.0
    ppl_hat = float(np.sum(hw[hlc == 1])) if hw.size > 0 else 0.0
    rw = np.bincount(np.array(hroots, dtype=np.int64), weights=hw, minlength=N_ams) if hw.size > 0 else np.zeros(N_ams)
    m_eff = float((np.sum(rw) ** 2) / np.sum(rw ** 2)) if np.sum(rw) > 0 else 0.0
    return {
        "p_hat": p_hat, "p_plus_hat": pp_hat, "p_plus_last_hat": ppl_hat,
        "w_plus_hat": (pp_hat / p_hat) if p_hat > 0 else np.nan,
        "force_evals": tot_fe, "m_eff": m_eff,
    }


def run_cr3_level_splitting(
    mins: dict, D: float, delta: float, x_bif: float, omega: np.ndarray, Q: np.ndarray,
    m_init: int, levels: list[float], seed: int, mode: str = "iows",
    gamma_bath: float = 0.25, eta: float = 0.08, dt: float = 5e-4,
) -> dict:
    """Clean-room level splitting: mode='iows' (PDE-free tangent PCA) or mode='css_oracle'."""
    assert 900000 <= seed <= 999999
    rng = np.random.default_rng(seed)
    QT = np.ascontiguousarray(Q.T, dtype=np.float64)
    ax, ay = float(mins["u_A"][0]), float(mins["u_A"][1])
    bx, by = float(mins["u_B"][0]), float(mins["u_B"][1])
    X_A, X_B, X_0 = mins["X_A"], mins["X_B"], mins["X_0"]
    X_mid = 0.5 * (X_A + X_B)
    d_hat = (X_B - X_A) / float(np.linalg.norm(X_B - X_A))
    sigma = float(np.sqrt(2.0 * D * dt))
    max_steps = 1_000_000
    buf_rows = 32768
    z_buf = rng.standard_normal((buf_rows, 8))
    z_pos = 0

    X_mat = np.tile(X_0, (m_init, 1))
    fc = np.zeros(m_init, dtype=np.int8)
    lc = np.zeros(m_init, dtype=np.int8)
    sc0 = float(_cr3_surr_score(X_0, X_mid, d_hat))
    sc = np.full(m_init, sc0, dtype=np.float64)
    w = np.full(m_init, 1.0 / m_init, dtype=np.float64)
    roots = np.arange(m_init, dtype=np.int64)

    hit_w, hit_fc, hit_lc, hit_roots = [], [], [], []
    tot_fe = 0
    pca_align_y, pca_align_z1 = [], []

    for lv in levels:
        n = w.size
        if n == 0:
            break
        u_cur = X_mat @ Q
        dA = (u_cur[:, 0] - ax) ** 2 + (u_cur[:, 1] - ay) ** 2
        dB = (u_cur[:, 0] - bx) ** 2 + (u_cur[:, 1] - by) ** 2
        out = np.zeros(n, dtype=np.int8)
        out[dA <= 0.04] = 1
        out[(out == 0) & (dB <= 0.04)] = 2
        if lv < 1.0:
            out[(out == 0) & (sc >= lv)] = 3

        while np.any(out == 0):
            st, nzp = _cr3_advance_to_level(
                X_mat, fc, lc, sc, out, z_buf, z_pos, float(lv), max_steps, dt, sigma,
                Q, QT, ax, ay, bx, by, delta, x_bif, gamma_bath, eta,
                omega, C_BATH_X, C_BATH_Y, LO_BOUNDS, HI_BOUNDS, X_mid, d_hat,
            )
            tot_fe += st
            z_pos = nzp
            if z_pos >= buf_rows:
                z_buf = rng.standard_normal((buf_rows, 8))
                z_pos = 0

        mB = out == 2
        if np.any(mB):
            hit_w.append(w[mB])
            hit_fc.append(np.where(fc[mB] > 0, 1, 0))
            hit_lc.append(np.where(lc[mB] > 0, 1, 0))
            hit_roots.append(roots[mB])

        mT = out == 3
        if lv >= 1.0 or not np.any(mT):
            w = w[mT]
            continue

        X_mat, fc, lc, sc, w, roots = X_mat[mT], fc[mT], lc[mT], sc[mT], w[mT], roots[mT]
        n_s = w.size
        if n_s == 0:
            break

        if mode == "css_oracle":
            u_s = X_mat @ Q
            strata = np.where(fc != 0, np.where(fc > 0, 1, 0), np.where(u_s[:, 1] > 0.0, 1, 0)).astype(np.int64)
            u_str = np.unique(strata)
            G = u_str.size
            per_b = max(1.0, float(m_init) / float(G))
            kappa = np.empty(n_s, dtype=np.float64)
            counts = np.zeros(n_s, dtype=np.int64)
            for g in u_str:
                idx = np.flatnonzero(strata == g)
                wg = w[idx]; wgs = float(np.sum(wg))
                k_g = per_b * (wg / wgs) if wgs > 0 else np.full(idx.size, per_b / idx.size)
                k_g = np.clip(k_g, 0.1, 16.0)
                if float(np.sum(k_g)) < 1.0:
                    k_g *= 1.0 / float(np.sum(k_g))
                kappa[idx] = k_g
                counts[idx] = _systematic_counts(k_g, rng)
        else:
            # IOWS_surr: purely in rotated observed R^8 using analytical grad q_tilde + tangent PCA
            if n_s <= 1:
                z_tr = np.zeros(n_s, dtype=np.float64)
            else:
                grads = (5.0 * sc * (1.0 - sc))[:, None] * d_hat[None, :]
                mg = np.mean(grads, axis=0)
                gn = float(np.linalg.norm(mg))
                centered = X_mat - np.mean(X_mat, axis=0, keepdims=True)
                if gn > 1e-12:
                    gh = mg / gn
                    proj = centered - np.outer(centered @ gh, gh)
                else:
                    proj = centered
                _, _, vt = np.linalg.svd(proj, full_matrices=False)
                v1_X = vt[0]
                z_tr = proj @ v1_X
                # Diagnostic only: measure latent alignment of v1_X with y and z1
                v1_u = QT @ v1_X
                pca_align_y.append(abs(float(v1_u[1])))
                pca_align_z1.append(abs(float(v1_u[2])))

            zmin, zmax = float(np.min(z_tr)), float(np.max(z_tr))
            if zmax - zmin <= 1e-14:
                strata = np.zeros(n_s, dtype=np.int64)
            else:
                edges = np.linspace(zmin, zmax, 7, dtype=np.float64)
                strata = np.searchsorted(edges[1:-1], z_tr, side="right").astype(np.int64)
            u_str = np.unique(strata)
            G = u_str.size
            sw = np.array([float(np.sum(w[strata == g])) for g in u_str], dtype=np.float64)
            wtot = float(np.sum(sw))
            prop = sw / wtot if wtot > 0 else np.full(G, 1.0 / G)
            blended = 0.65 * prop + 0.35 * (1.0 / G)
            s_budgets = np.ones(G) if m_init <= G else 1.0 + float(m_init - G) * blended

            cc = np.bincount(roots, minlength=m_init)
            c_occ = np.maximum(1, cc[roots]).astype(np.float64)
            kappa = np.empty(n_s, dtype=np.float64)
            counts = np.zeros(n_s, dtype=np.int64)
            for gp, g in enumerate(u_str):
                idx = np.flatnonzero(strata == g)
                prio = w[idx] / (c_occ[idx] ** 0.25)
                ps = float(np.sum(prio))
                k_g = s_budgets[gp] * prio / ps if ps > 0 else np.full(idx.size, s_budgets[gp] / idx.size)
                k_g = np.clip(k_g, 0.2, 8.0)
                ks = float(np.sum(k_g))
                if ks < 1.0:
                    k_g = k_g * (1.0 / ks)
                kappa[idx] = k_g
                counts[idx] = _systematic_counts(k_g, rng)

        w_new = np.repeat(w / kappa, counts)
        X_mat = np.repeat(X_mat, counts, axis=0)
        fc = np.repeat(fc, counts)
        lc = np.repeat(lc, counts)
        sc = np.repeat(sc, counts)
        roots = np.repeat(roots, counts)
        w = w_new

    hw = np.concatenate(hit_w) if hit_w else np.empty(0, dtype=np.float64)
    hfc = np.concatenate(hit_fc) if hit_fc else np.empty(0, dtype=np.int64)
    hlc = np.concatenate(hit_lc) if hit_lc else np.empty(0, dtype=np.int64)
    hroots = np.concatenate(hit_roots) if hit_roots else np.empty(0, dtype=np.int64)
    p_hat = float(np.sum(hw))
    pp_hat = float(np.sum(hw[hfc == 1])) if hw.size > 0 else 0.0
    ppl_hat = float(np.sum(hw[hlc == 1])) if hw.size > 0 else 0.0
    rw = np.bincount(hroots, weights=hw, minlength=m_init) if hw.size > 0 else np.zeros(m_init)
    m_eff = float((np.sum(rw) ** 2) / np.sum(rw ** 2)) if np.sum(rw) > 0 else 0.0
    return {
        "p_hat": p_hat, "p_plus_hat": pp_hat, "p_plus_last_hat": ppl_hat,
        "w_plus_hat": (pp_hat / p_hat) if p_hat > 0 else np.nan,
        "force_evals": tot_fe, "m_eff": m_eff,
        "mean_pca_align_y": float(np.mean(pca_align_y)) if pca_align_y else np.nan,
        "mean_pca_align_z1": float(np.mean(pca_align_z1)) if pca_align_z1 else np.nan,
    }


def summarize_reps(reps: list[dict], p_ref: float, pp_ref: float, wp_ref: float) -> dict:
    p_arr = np.array([r["p_hat"] for r in reps], dtype=np.float64)
    pp_arr = np.array([r["p_plus_hat"] for r in reps], dtype=np.float64)
    ppl_arr = np.array([r["p_plus_last_hat"] for r in reps], dtype=np.float64)
    wp_arr = np.array([r["w_plus_hat"] for r in reps], dtype=np.float64)
    fe_arr = np.array([r["force_evals"] for r in reps], dtype=np.float64)
    me_arr = np.array([r["m_eff"] for r in reps], dtype=np.float64)
    valid = ~np.isnan(wp_arr)
    R = len(reps)
    miss_p = int(np.sum(pp_arr == 0.0))
    out = {
        "R": R,
        "p_mean": float(np.mean(p_arr)),
        "p_se": float(np.std(p_arr, ddof=1) / np.sqrt(R)),
        "rel_bias_p": float((np.mean(p_arr) - p_ref) / p_ref),
        "rel_rmse_p": float(np.sqrt(np.mean((p_arr - p_ref) ** 2)) / p_ref),
        "p_plus_mean": float(np.mean(pp_arr)),
        "p_plus_se": float(np.std(pp_arr, ddof=1) / np.sqrt(R)),
        "rel_bias_p_plus": float((np.mean(pp_arr) - pp_ref) / pp_ref),
        "p_plus_rel_rmse": float(np.sqrt(np.mean((pp_arr - pp_ref) ** 2)) / pp_ref),
        "w_plus_cond_mean": float(np.mean(wp_arr[valid])),
        "rel_var_w_plus_cond": float(np.var(wp_arr[valid], ddof=1) / (wp_ref ** 2)),
        "miss_plus_count": miss_p,
        "miss_plus_freq": miss_p / R,
        "m_eff_mean": float(np.mean(me_arr)),
        "mean_force_evals": float(np.mean(fe_arr)),
    }
    if "mean_pca_align_y" in reps[0] and not np.isnan(reps[0]["mean_pca_align_y"]):
        out["mean_pca_align_y"] = float(np.mean([r["mean_pca_align_y"] for r in reps]))
        out["mean_pca_align_z1"] = float(np.mean([r["mean_pca_align_z1"] for r in reps]))
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=== AGENT-5 CLEAN-ROOM DAY 4 MODEL 3 AUDIT ===", flush=True)

    with open(r"d:\prl1\data\processed\day4_model3_results.json", "r", encoding="utf-8") as f:
        d4 = json.load(f)

    # 1. SO(8) + Minima + 2D-limit PDE verification across all 4 conditions
    Q = build_so8(42)
    ortho_err = float(np.max(np.abs(Q.T @ Q - np.eye(8))))
    det_q = float(np.linalg.det(Q))
    print(f"[SO(8)] ortho_err={ortho_err:.2e}, det={det_q:.12f}", flush=True)

    minima_checks = {}
    pde_checks = {}
    for c in CONDITIONS:
        cid = c["cond_id"]
        mins = find_minima_8d(c["delta"], c["x_bif"], 0.25, OMEGA_BATH_NOMINAL, Q)
        a3m = d4["results"][cid]["ground_truth_8d"]["minima"]
        diff_uA = float(np.max(np.abs(mins["u_A"] - np.array(a3m["u_A"]))))
        diff_uB = float(np.max(np.abs(mins["u_B"] - np.array(a3m["u_B"]))))
        minima_checks[cid] = {
            "diff_uA_linf": diff_uA, "diff_uB_linf": diff_uB,
            "grad_norm_A": mins["grad_norm_A"], "grad_norm_B": mins["grad_norm_B"],
            "min_hess_eig_A": mins["min_hess_eig_A"], "min_hess_eig_B": mins["min_hess_eig_B"],
        }

        pde_res = verify_2d_limit_pde(c["D"], c["delta"], c["x_bif"], nx_pde=601, nx_lam=361)
        a3p = d4["results"][cid]["pde_2d_limit"]
        pde_checks[cid] = {
            **pde_res,
            "agent3_p_2d": a3p["p_2d"],
            "agent3_w_plus_2d": a3p["w_plus_2d"],
            "agent3_lambda_plus_eff": a3p["lambda_plus_eff"],
            "agent3_max_phi_plus": float(np.max(a3p["phi_plus"])),
            "rel_diff_p_2d": abs(pde_res["p_2d_601"] - a3p["p_2d"]) / a3p["p_2d"],
            "rel_diff_w_plus_2d": abs(pde_res["w_plus_2d_601"] - a3p["w_plus_2d"]) / a3p["w_plus_2d"],
        }
        print(
            f"[2D PDE {cid:12s}] p={pde_res['p_2d_601']:.4e} (rel={pde_checks[cid]['rel_diff_p_2d']:.2e}) | "
            f"w+={pde_res['w_plus_2d_601']:.4f} (rel={pde_checks[cid]['rel_diff_w_plus_2d']:.2e}) | "
            f"q_sig=[{pde_res['q_on_sigma_min']:.3f},{pde_res['q_on_sigma_max']:.3f}] | "
            f"True Lam+={pde_res['lambda_plus_eff_exact_pde']:.3f} (max_Phi={pde_res['max_phi_plus']:.3f}, mart={pde_res['max_mart_err']:.2e}) "
            f"vs A3={a3p['lambda_plus_eff']:.3f} (A3_max_Phi={pde_checks[cid]['agent3_max_phi_plus']:.3f})",
            flush=True,
        )

    # 2. Independent M3_Early_Ext 8D Ground Truth via Clean-Room CSS_Oracle (R=30, m_init=1024, seeds 900270..900299)
    c_ee = CONDITIONS[1]
    mins_ee = find_minima_8d(c_ee["delta"], c_ee["x_bif"], 0.25, OMEGA_BATH_NOMINAL, Q)
    q0_ee = float(_cr3_surr_score(mins_ee["X_0"], 0.5 * (mins_ee["X_A"] + mins_ee["X_B"]), (mins_ee["X_B"] - mins_ee["X_A"]) / float(np.linalg.norm(mins_ee["X_B"] - mins_ee["X_A"]))))
    lvls_ee = make_levels_surr(q0_ee)
    gt_seeds = list(range(900270, 900300))
    css_gt_reps = [
        run_cr3_level_splitting(mins_ee, c_ee["D"], c_ee["delta"], c_ee["x_bif"], OMEGA_BATH_NOMINAL, Q, 1024, lvls_ee, s, mode="css_oracle")
        for s in gt_seeds
    ]
    a3_gt_ee = d4["results"]["M3_Early_Ext"]["ground_truth_8d"]
    gt_p_arr = np.array([r["p_hat"] for r in css_gt_reps])
    gt_pp_arr = np.array([r["p_plus_hat"] for r in css_gt_reps])
    gt_ppl_arr = np.array([r["p_plus_last_hat"] for r in css_gt_reps])
    indep_p = float(np.mean(gt_p_arr))
    indep_p_se = float(np.std(gt_p_arr, ddof=1) / np.sqrt(len(gt_seeds)))
    indep_pp = float(np.mean(gt_pp_arr))
    indep_pp_se = float(np.std(gt_pp_arr, ddof=1) / np.sqrt(len(gt_seeds)))
    indep_wp = indep_pp / indep_p
    z_gt_p = (indep_p - a3_gt_ee["css_p"]) / np.sqrt(indep_p_se**2 + a3_gt_ee["css_p_se"]**2)
    z_gt_pp = (indep_pp - a3_gt_ee["p_plus_true"]) / indep_pp_se
    print(
        f"[8D GT Early_Ext R=30 CSS m=1024] indep_p={indep_p:.4e}+/-{indep_p_se:.2e} vs A3_CSS={a3_gt_ee['css_p']:.4e} (z={z_gt_p:+.2f}) | "
        f"indep_w+={indep_wp:.4f} vs A3_true={a3_gt_ee['w_plus_true']:.4f}",
        flush=True,
    )

    # 3. Clean-Room R=64 Held-Out (900200..900263) AMS_surr vs IOWS_surr on M3_Early_Ext and M3_Late_Ext
    seeds_64 = list(range(900200, 900264))
    pilot_seeds = list(range(900265, 900270))
    repro_summary = {}

    for c in (CONDITIONS[1], CONDITIONS[3]):  # M3_Early_Ext and M3_Late_Ext
        cid = c["cond_id"]
        mins_c = find_minima_8d(c["delta"], c["x_bif"], 0.25, OMEGA_BATH_NOMINAL, Q)
        d_vec = mins_c["X_B"] - mins_c["X_A"]
        q0_c = float(_cr3_surr_score(mins_c["X_0"], 0.5 * (mins_c["X_A"] + mins_c["X_B"]), d_vec / float(np.linalg.norm(d_vec))))
        lvls_c = make_levels_surr(q0_c)

        fe_ams_p = float(np.mean([run_cr3_ams(mins_c, c["D"], c["delta"], c["x_bif"], OMEGA_BATH_NOMINAL, Q, 160, s)["force_evals"] for s in pilot_seeds]))
        fe_iows_p = float(np.mean([run_cr3_level_splitting(mins_c, c["D"], c["delta"], c["x_bif"], OMEGA_BATH_NOMINAL, Q, 240, lvls_c, s, mode="iows")["force_evals"] for s in pilot_seeds]))
        m_iows = int(round(240 * fe_ams_p / fe_iows_p))

        gt_ref = d4["results"][cid]["ground_truth_8d"]
        ams_reps = [run_cr3_ams(mins_c, c["D"], c["delta"], c["x_bif"], OMEGA_BATH_NOMINAL, Q, 160, s) for s in seeds_64]
        iows_reps = [run_cr3_level_splitting(mins_c, c["D"], c["delta"], c["x_bif"], OMEGA_BATH_NOMINAL, Q, m_iows, lvls_c, s, mode="iows") for s in seeds_64]

        s_ams = summarize_reps(ams_reps, gt_ref["p_true"], gt_ref["p_plus_true"], gt_ref["w_plus_true"])
        s_iows = summarize_reps(iows_reps, gt_ref["p_true"], gt_ref["p_plus_true"], gt_ref["w_plus_true"])
        repro_summary[cid] = {"m_iows": m_iows, "AMS_surr": s_ams, "IOWS_surr": s_iows}
        print(
            f"[Held-Out {cid:12s} R=64] AMS_surr : FE={s_ams['mean_force_evals']:.0f}, p_rb={s_ams['rel_bias_p']:+.3f}, "
            f"miss+={s_ams['miss_plus_count']}/64 ({s_ams['miss_plus_freq']:.3f}), m_eff={s_ams['m_eff_mean']:.2f}",
            flush=True,
        )
        print(
            f"[Held-Out {cid:12s} R=64] IOWS_surr: FE={s_iows['mean_force_evals']:.0f} (rb={(s_iows['mean_force_evals']-s_ams['mean_force_evals'])/s_ams['mean_force_evals']:+.3f}), "
            f"p_rb={s_iows['rel_bias_p']:+.3f}, miss+={s_iows['miss_plus_count']}/64 ({s_iows['miss_plus_freq']:.3f}), "
            f"m_eff={s_iows['m_eff_mean']:.2f}, align(|y|={s_iows['mean_pca_align_y']:.3f}, |z1|={s_iows['mean_pca_align_z1']:.3f})",
            flush=True,
        )

    # 4. Adversarial Floppy-Bath (omega_1 = 0.04) Failure Verification in Full Rotated 8D M3_Early_Ext
    omega_floppy = OMEGA_BATH_NOMINAL.copy()
    omega_floppy[0] = 0.04
    mins_fl = find_minima_8d(c_ee["delta"], c_ee["x_bif"], 0.25, omega_floppy, Q)
    d_fl = mins_fl["X_B"] - mins_fl["X_A"]
    q0_fl = float(_cr3_surr_score(mins_fl["X_0"], 0.5 * (mins_fl["X_A"] + mins_fl["X_B"]), d_fl / float(np.linalg.norm(d_fl))))
    lvls_fl = make_levels_surr(q0_fl)

    fe_ams_fl_p = float(np.mean([run_cr3_ams(mins_fl, c_ee["D"], c_ee["delta"], c_ee["x_bif"], omega_floppy, Q, 160, s)["force_evals"] for s in pilot_seeds]))
    fe_iows_fl_p = float(np.mean([run_cr3_level_splitting(mins_fl, c_ee["D"], c_ee["delta"], c_ee["x_bif"], omega_floppy, Q, 240, lvls_fl, s, mode="iows")["force_evals"] for s in pilot_seeds]))
    m_iows_fl = int(round(240 * fe_ams_fl_p / fe_iows_fl_p))

    ams_fl_reps = [run_cr3_ams(mins_fl, c_ee["D"], c_ee["delta"], c_ee["x_bif"], omega_floppy, Q, 160, s) for s in seeds_64]
    iows_fl_reps = [run_cr3_level_splitting(mins_fl, c_ee["D"], c_ee["delta"], c_ee["x_bif"], omega_floppy, Q, m_iows_fl, lvls_fl, s, mode="iows") for s in seeds_64]
    # Use Early_Ext nominal GT p_true, w_plus_true as baseline check (orthogonal z1 does not shift reaction barrier in x,y)
    gt_ee_ref = d4["results"]["M3_Early_Ext"]["ground_truth_8d"]
    s_ams_fl = summarize_reps(ams_fl_reps, gt_ee_ref["p_true"], gt_ee_ref["p_plus_true"], gt_ee_ref["w_plus_true"])
    s_iows_fl = summarize_reps(iows_fl_reps, gt_ee_ref["p_true"], gt_ee_ref["p_plus_true"], gt_ee_ref["w_plus_true"])
    print(
        f"[Floppy-Bath 8D omega1=0.04 R=64] AMS_surr : FE={s_ams_fl['mean_force_evals']:.0f}, miss+={s_ams_fl['miss_plus_count']}/64 ({s_ams_fl['miss_plus_freq']:.3f}), m_eff={s_ams_fl['m_eff_mean']:.2f}",
        flush=True,
    )
    print(
        f"[Floppy-Bath 8D omega1=0.04 R=64] IOWS_surr: FE={s_iows_fl['mean_force_evals']:.0f}, miss+={s_iows_fl['miss_plus_count']}/64 ({s_iows_fl['miss_plus_freq']:.3f}), "
        f"m_eff={s_iows_fl['m_eff_mean']:.2f}, align(|y|={s_iows_fl['mean_pca_align_y']:.3f}, |z1|={s_iows_fl['mean_pca_align_z1']:.3f})",
        flush=True,
    )

    out_payload = {
        "so8_check": {"ortho_linf": ortho_err, "det": det_q},
        "minima_checks": minima_checks,
        "pde_2d_checks": pde_checks,
        "indep_gt_early_ext": {
            "seeds": [900270, 900299],
            "css_m_init": 1024,
            "indep_p": indep_p,
            "indep_p_se": indep_p_se,
            "indep_p_plus": indep_pp,
            "indep_p_plus_se": indep_pp_se,
            "indep_w_plus": indep_wp,
            "indep_w_plus_last": float(np.mean(gt_ppl_arr) / indep_p),
            "z_diff_vs_a3_css_p": float(z_gt_p),
            "z_diff_vs_a3_p_plus_true": float(z_gt_pp),
        },
        "held_out_repro_R64": repro_summary,
        "floppy_bath_omega1_0p04_R64": {
            "omega_1": 0.04,
            "D_over_omega1": float(c_ee["D"] / 0.04),
            "m_iows": m_iows_fl,
            "AMS_surr": s_ams_fl,
            "IOWS_surr": s_iows_fl,
        },
        "total_wall_s": time.perf_counter() - t0,
    }
    out_path = Path(r"d:\prl1\audit\independent_checks\audit_day4_results.json")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"Saved independent Day 4 audit JSON: {out_path} in {out_payload['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
