"""Model 3: d=8 rotated coupled non-equilibrium Langevin system & 2D-limit PDE solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numba as nb
import numpy as np
from scipy import optimize, sparse
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import splu, spsolve

from erebus.models.model0_double_well import wilson_ci_95
from erebus.utils.logging_manifest import make_rng

# Fixed bath frequencies and symmetric mixed couplings in [-0.6, +0.6]
OMEGA_BATH = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=np.float64)
C_BATH_X = np.array([0.6, -0.6, 0.6, -0.6, 0.6, -0.6], dtype=np.float64)
C_BATH_Y = np.array([0.6, 0.6, -0.6, -0.6, 0.6, -0.6], dtype=np.float64)

LATENT_BOUNDS_LO = np.array([-1.8, -2.0, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5], dtype=np.float64)
LATENT_BOUNDS_HI = np.array([1.8, 2.0, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5], dtype=np.float64)


def make_so8_rotation(seed: int = 42) -> np.ndarray:
    """Construct fixed deterministic orthogonal SO(8) rotation matrix Q (det(Q) = +1)."""
    ss = np.random.SeedSequence(seed)
    rng = np.random.Generator(np.random.PCG64(ss))
    A = rng.standard_normal((8, 8))
    Q, R = np.linalg.qr(A)
    signs = np.where(np.diag(R) >= 0.0, 1.0, -1.0)
    Q = Q * signs[None, :]
    if np.linalg.det(Q) < 0.0:
        Q[:, 0] *= -1.0
    return np.ascontiguousarray(Q, dtype=np.float64)


Q_SO8 = make_so8_rotation(seed=42)
Q_SO8_T = np.ascontiguousarray(Q_SO8.T, dtype=np.float64)


@dataclass(frozen=True)
class Model3Config:
    """Parameter specification for Model 3 (d=8 rotated coupled non-equilibrium Langevin)."""

    D: float = 0.060
    delta: float = 0.12
    x_bif: float = -0.85
    w_bif: float = 0.18
    alpha_asym: float = 0.15
    kappa_neck: float = 2.0
    gamma_bath: float = 0.25
    eta: float = 0.08
    r_A: float = 0.20
    r_B: float = 0.20
    dt: float = 5e-4
    beta_surr: float = 5.0


@dataclass(frozen=True)
class Model3Minima:
    """8D stationary minima u_A, u_B and observed X_A, X_B, X_0."""

    u_A: np.ndarray
    u_B: np.ndarray
    u_0: np.ndarray
    X_A: np.ndarray
    X_B: np.ndarray
    X_0: np.ndarray
    grad_norm_A: float
    grad_norm_B: float
    min_hess_eig_A: float
    min_hess_eig_B: float


@dataclass
class Model3PDEResult:
    """2D-limit (gamma_bath=0) non-self-adjoint Central FD PDE solution."""

    x: np.ndarray
    y: np.ndarray
    D: float
    delta: float
    x_bif: float
    eta: float
    min_A: tuple[float, float]
    min_B: tuple[float, float]
    q_star: np.ndarray
    p_plus: np.ndarray
    p_minus: np.ndarray
    ix_zero: int
    iy_zero: int
    peclet_max: float
    residual_q_linf: float
    conservation_err_linf: float
    q_on_sigma_min: float
    q_on_sigma_max: float
    _q_interp: RegularGridInterpolator
    _pp_interp: RegularGridInterpolator
    _pm_interp: RegularGridInterpolator

    def eval_point(self, x0: float, y0: float) -> dict[str, float]:
        pt = np.array([[x0, y0]], dtype=np.float64)
        q_val = float(self._q_interp(pt)[0])
        pp_val = float(self._pp_interp(pt)[0])
        pm_val = float(self._pm_interp(pt)[0])
        wp = pp_val / q_val if q_val > 0.0 else float("nan")
        wm = pm_val / q_val if q_val > 0.0 else float("nan")
        return {"p": q_val, "p_plus": pp_val, "p_minus": pm_val, "w_plus": wp, "w_minus": wm}


@dataclass(frozen=True)
class Model3CommitmentProfile:
    """2D-limit commitment profile chi_+(x,y), Phi_+(l), and Lambda_+^eff."""

    x0: tuple[float, float]
    p: float
    w_plus: float
    levels: np.ndarray
    phi_plus: np.ndarray
    mean_chi_plus: np.ndarray
    lambda_plus_eff: float
    abs_ln_p: float
    level_diagnostics: tuple[dict, ...] = ()


@dataclass(frozen=True)
class Model3SimResult:
    """Direct Monte Carlo simulation result for 8D Model 3."""

    D: float
    delta: float
    x_bif: float
    gamma_bath: float
    eta: float
    dt: float
    n_traj: int
    n_hit_A: int
    n_hit_B: int
    n_hit_B_plus: int
    n_hit_B_minus: int
    n_hit_B_plus_last: int
    n_hit_B_minus_last: int
    n_truncated: int
    p_hat: float
    p_ci95_wilson: tuple[float, float]
    p_plus_hat: float
    p_plus_ci95_wilson: tuple[float, float]
    p_minus_hat: float
    w_plus_hat: float
    w_plus_ci95_wilson: tuple[float, float]
    w_plus_last_hat: float
    recrossing_fraction: float
    channel_flip_fraction: float
    mean_steps: float
    total_sde_steps: int
    total_force_evals: int


def potential_v_core(
    x: np.ndarray | float,
    y: np.ndarray | float,
    delta: float,
    x_bif: float,
    w_bif: float = 0.18,
    alpha_asym: float = 0.15,
    kappa_neck: float = 2.0,
) -> np.ndarray | float:
    """2D asymmetric bifurcating core potential V_core(x, y)."""
    sig = 0.5 * (1.0 + np.tanh((x - x_bif) / w_bif))
    A_xy = 0.25 * (y * y - 1.0) ** 2 + (x * x) * (y * y) + delta * y
    B_y = 0.5 * kappa_neck * (y * y)
    return (x * x - 1.0) ** 2 + alpha_asym * ((x**3) / 3.0 - x) + sig * A_xy + (1.0 - sig) * B_y


def potential_v_8d(u: np.ndarray, cfg: Model3Config) -> float:
    """Full 8D potential V(u) = V_core(x, y) + V_bath(x, y, z) in latent coordinates."""
    x, y = float(u[0]), float(u[1])
    z = u[2:]
    v_core = float(
        potential_v_core(
            x, y, cfg.delta, cfg.x_bif, cfg.w_bif, cfg.alpha_asym, cfg.kappa_neck
        )
    )
    res = z - cfg.gamma_bath * (C_BATH_X * x + C_BATH_Y * y)
    v_bath = 0.5 * float(np.sum(OMEGA_BATH * res * res))
    return v_core + v_bath


def grad_v_8d(u: np.ndarray, cfg: Model3Config) -> np.ndarray:
    """Exact analytical gradient of V(u) in latent R^8."""
    x, y = float(u[0]), float(u[1])
    z = u[2:]
    sig = 0.5 * (1.0 + np.tanh((x - cfg.x_bif) / cfg.w_bif))
    dsig = (2.0 / cfg.w_bif) * sig * (1.0 - sig)
    A_xy = 0.25 * (y * y - 1.0) ** 2 + (x * x) * (y * y) + cfg.delta * y
    B_y = 0.5 * cfg.kappa_neck * (y * y)

    dv_dx = (
        4.0 * x * (x * x - 1.0)
        + cfg.alpha_asym * (x * x - 1.0)
        + dsig * (A_xy - B_y)
        + sig * (2.0 * x * y * y)
    )
    dv_dy = sig * (y * (y * y - 1.0) + 2.0 * x * x * y + cfg.delta) + (1.0 - sig) * (
        cfg.kappa_neck * y
    )

    res = z - cfg.gamma_bath * (C_BATH_X * x + C_BATH_Y * y)
    w_res = OMEGA_BATH * res
    dv_dx -= cfg.gamma_bath * float(np.sum(C_BATH_X * w_res))
    dv_dy -= cfg.gamma_bath * float(np.sum(C_BATH_Y * w_res))

    g = np.empty(8, dtype=np.float64)
    g[0] = dv_dx
    g[1] = dv_dy
    g[2:] = w_res
    return g


def drift_latent_8d(u: np.ndarray, cfg: Model3Config) -> np.ndarray:
    """Total latent drift b(u) = -grad_u V(u) + (f_neq(x, y), 0_6)."""
    b = -grad_v_8d(u, cfg)
    x, y = float(u[0]), float(u[1])
    fac = cfg.eta * np.exp(-(x * x + y * y))
    b[0] += fac * (-y)
    b[1] += fac * x
    return b


def drift_observed_8d(X: np.ndarray, cfg: Model3Config) -> np.ndarray:
    """Observed R^8 drift b_X(X) = Q b(Q^T X)."""
    u = Q_SO8_T @ X
    return Q_SO8 @ drift_latent_8d(u, cfg)


def find_model3_minima(cfg: Model3Config) -> Model3Minima:
    """Locate exact 8D minima u_A, u_B via L-BFGS-B + FD Hessian verification, and X_0."""
    def _opt_well(x_guess: float, y_guess: float) -> tuple[np.ndarray, float, float]:
        z0 = cfg.gamma_bath * (C_BATH_X * x_guess + C_BATH_Y * y_guess)
        u_init = np.concatenate([[x_guess, y_guess], z0])
        res = optimize.minimize(
            lambda u: potential_v_8d(u, cfg),
            u_init,
            jac=lambda u: grad_v_8d(u, cfg),
            method="BFGS",
            options={"gtol": 1e-13, "maxiter": 500},
        )
        u_opt = np.asarray(res.x, dtype=np.float64)
        eps = 1e-6
        # Polish with exact-Hessian Newton steps to achieve machine-precision gradient norm
        for _ in range(5):
            g_cur = grad_v_8d(u_opt, cfg)
            if float(np.linalg.norm(g_cur)) < 1e-14:
                break
            H_cur = np.empty((8, 8), dtype=np.float64)
            for j in range(8):
                e = np.zeros(8, dtype=np.float64)
                e[j] = eps
                H_cur[:, j] = (grad_v_8d(u_opt + e, cfg) - grad_v_8d(u_opt - e, cfg)) / (2.0 * eps)
            H_cur = 0.5 * (H_cur + H_cur.T)
            step = np.linalg.solve(H_cur, g_cur)
            if float(np.linalg.norm(step)) > 0.2:
                break
            u_opt = u_opt - step

        gnorm = float(np.linalg.norm(grad_v_8d(u_opt, cfg)))
        # Numerical Hessian in R^8 to verify strict minimum
        H = np.empty((8, 8), dtype=np.float64)
        for j in range(8):
            e = np.zeros(8, dtype=np.float64)
            e[j] = eps
            H[:, j] = (grad_v_8d(u_opt + e, cfg) - grad_v_8d(u_opt - e, cfg)) / (2.0 * eps)
        H = 0.5 * (H + H.T)
        min_eig = float(np.min(np.linalg.eigvalsh(H)))
        return u_opt, gnorm, min_eig

    u_A, gnA, eigA = _opt_well(-1.0, -cfg.delta * 0.5)
    u_B, gnB, eigB = _opt_well(1.0, -cfg.delta)

    x0_lat = float(u_A[0]) + 0.45
    y0_lat = float(u_A[1])
    z0_lat = cfg.gamma_bath * (C_BATH_X * x0_lat + C_BATH_Y * y0_lat)
    u_0 = np.concatenate([[x0_lat, y0_lat], z0_lat])

    return Model3Minima(
        u_A=u_A,
        u_B=u_B,
        u_0=u_0,
        X_A=Q_SO8 @ u_A,
        X_B=Q_SO8 @ u_B,
        X_0=Q_SO8 @ u_0,
        grad_norm_A=gnA,
        grad_norm_B=gnB,
        min_hess_eig_A=eigA,
        min_hess_eig_B=eigB,
    )


def surrogate_q_tilde_and_grad(
    X: np.ndarray,
    X_A: np.ndarray,
    X_B: np.ndarray,
    beta_surr: float = 5.0,
) -> tuple[float, np.ndarray]:
    """PDE-free analytical surrogate q_tilde(X) = sigmoid(beta * s(X)) and grad_X q_tilde."""
    diff = X_B - X_A
    norm_d = float(np.linalg.norm(diff))
    d_hat = diff / norm_d
    mid = 0.5 * (X_A + X_B)
    s = float(np.dot(X - mid, d_hat))
    arg = beta_surr * s
    if arg > 35.0:
        q = 1.0
    elif arg < -35.0:
        q = 0.0
    else:
        q = 1.0 / (1.0 + float(np.exp(-arg)))
    grad = (beta_surr * q * (1.0 - q)) * d_hat
    return q, grad


# ---------------------------------------------------------------------------
# 2D-limit (gamma_bath = 0) non-self-adjoint Central FD PDE Solver
# ---------------------------------------------------------------------------
def _drift_2d_limit(
    X: np.ndarray,
    Y: np.ndarray,
    delta: float,
    x_bif: float,
    w_bif: float,
    alpha_asym: float,
    kappa_neck: float,
    eta: float,
) -> tuple[np.ndarray, np.ndarray]:
    sig = 0.5 * (1.0 + np.tanh((X - x_bif) / w_bif))
    dsig = (2.0 / w_bif) * sig * (1.0 - sig)
    A_xy = 0.25 * (Y * Y - 1.0) ** 2 + (X * X) * (Y * Y) + delta * Y
    B_y = 0.5 * kappa_neck * (Y * Y)

    dv_dx = (
        4.0 * X * (X * X - 1.0)
        + alpha_asym * (X * X - 1.0)
        + dsig * (A_xy - B_y)
        + sig * (2.0 * X * Y * Y)
    )
    dv_dy = sig * (Y * (Y * Y - 1.0) + 2.0 * X * X * Y + delta) + (1.0 - sig) * (
        kappa_neck * Y
    )
    fac = eta * np.exp(-(X * X + Y * Y))
    bx = -dv_dx + fac * (-Y)
    by = -dv_dy + fac * X
    return bx, by


def _assemble_2d_central_nonselfadjoint(
    x: np.ndarray,
    y: np.ndarray,
    D: float,
    bx: np.ndarray,
    by: np.ndarray,
    dirichlet_mask: np.ndarray,
) -> sparse.csc_matrix:
    nx, ny = x.size, y.size
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    wx_plus = D * inv_dx2 + bx / (2.0 * dx)
    wx_minus = D * inv_dx2 - bx / (2.0 * dx)
    wy_plus = D * inv_dy2 + by / (2.0 * dy)
    wy_minus = D * inv_dy2 - by / (2.0 * dy)

    # Reflecting Neumann BC on outer walls
    wx_plus[0, :], wx_minus[0, :] = 2.0 * D * inv_dx2, 0.0
    wx_minus[-1, :], wx_plus[-1, :] = 2.0 * D * inv_dx2, 0.0
    wy_plus[:, 0], wy_minus[:, 0] = 2.0 * D * inv_dy2, 0.0
    wy_minus[:, -1], wy_plus[:, -1] = 2.0 * D * inv_dy2, 0.0

    interior = ~dirichlet_mask
    wx_p = np.where(interior, wx_plus, 0.0)
    wx_m = np.where(interior, wx_minus, 0.0)
    wy_p = np.where(interior, wy_plus, 0.0)
    wy_m = np.where(interior, wy_minus, 0.0)
    diag = np.where(interior, -(wx_p + wx_m + wy_p + wy_m), 1.0)

    N = nx * ny
    idx = np.arange(N, dtype=np.int64).reshape(nx, ny)
    rows = [idx.ravel()]
    cols = [idx.ravel()]
    vals = [diag.ravel()]

    for mask, r_sl, c_sl, w_sl in (
        (interior[:-1, :], idx[:-1, :], idx[1:, :], wx_p[:-1, :]),
        (interior[1:, :], idx[1:, :], idx[:-1, :], wx_m[1:, :]),
        (interior[:, :-1], idx[:, :-1], idx[:, 1:], wy_p[:, :-1]),
        (interior[:, 1:], idx[:, 1:], idx[:, :-1], wy_m[:, 1:]),
    ):
        if np.any(mask):
            rows.append(r_sl[mask])
            cols.append(c_sl[mask])
            vals.append(w_sl[mask])

    return sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N, N),
        dtype=np.float64,
    ).tocsc()


def _solve_dir_elim(
    A_mat: sparse.csc_matrix,
    dir_mask: np.ndarray,
    dir_vals: np.ndarray,
) -> tuple[np.ndarray, float]:
    df = dir_mask.ravel()
    ff = ~df
    u = np.zeros(df.size, dtype=np.float64)
    u[df] = dir_vals.ravel()[df]
    A_ff = A_mat[ff, :][:, ff].tocsc()
    A_fd = A_mat[ff, :][:, df]
    rhs = -A_fd @ u[df]
    uf = spsolve(A_ff, rhs)
    res = float(np.max(np.abs(A_ff @ uf - rhs)))
    u[ff] = uf
    return u, res


def solve_model3_2d_pde(
    D: float,
    delta: float,
    x_bif: float,
    w_bif: float = 0.18,
    alpha_asym: float = 0.15,
    kappa_neck: float = 2.0,
    eta: float = 0.08,
    nx: int = 601,
    ny: int = 601,
    r_A: float = 0.20,
    r_B: float = 0.20,
    absorption_centers: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> Model3PDEResult:
    """Solve 2D-limit (gamma_bath=0) non-self-adjoint Central FD Backward Kolmogorov PDE."""
    cfg0 = Model3Config(
        D=D, delta=delta, x_bif=x_bif, w_bif=w_bif,
        alpha_asym=alpha_asym, kappa_neck=kappa_neck,
        gamma_bath=0.0, eta=eta, r_A=r_A, r_B=r_B,
    )
    if absorption_centers is None:
        mins = find_model3_minima(cfg0)
        ax, ay = float(mins.u_A[0]), float(mins.u_A[1])
        bx_pt, by_pt = float(mins.u_B[0]), float(mins.u_B[1])
    else:
        (ax, ay), (bx_pt, by_pt) = absorption_centers

    x = np.linspace(-1.8, 1.8, nx, dtype=np.float64)
    y = np.linspace(-2.0, 2.0, ny, dtype=np.float64)
    dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
    ix_zero = int(np.argmin(np.abs(x)))
    if abs(x[ix_zero]) > 1e-12:
        raise ValueError("Use odd nx so x=0 is exact.")
    iy_zero = int(np.argmin(np.abs(y)))

    X, Y = np.meshgrid(x, y, indexing="ij")
    bx, by = _drift_2d_limit(X, Y, delta, x_bif, w_bif, alpha_asym, kappa_neck, eta)
    pe_max = float(max(np.max(np.abs(bx)) * dx / (2.0 * D), np.max(np.abs(by)) * dy / (2.0 * D)))

    mask_A = (X - ax) ** 2 + (Y - ay) ** 2 <= r_A**2
    mask_B = (X - bx_pt) ** 2 + (Y - by_pt) ** 2 <= r_B**2
    mask_AB = mask_A | mask_B

    A_q = _assemble_2d_central_nonselfadjoint(x, y, D, bx, by, mask_AB)
    dv_q = np.zeros((nx, ny), dtype=np.float64)
    dv_q[mask_B] = 1.0
    q_flat, res_q = _solve_dir_elim(A_q, mask_AB, dv_q)
    q_star = q_flat.reshape(nx, ny)
    if float(np.min(q_star)) < -1e-12:
        raise RuntimeError(f"Negative q*={float(np.min(q_star)):.3e} at (D={D}, x_bif={x_bif})")

    # Left-domain channel PDEs on x <= 0
    x_left = x[: ix_zero + 1]
    bx_l, by_l = bx[: ix_zero + 1, :], by[: ix_zero + 1, :]
    mask_A_l = mask_A[: ix_zero + 1, :]
    dir_l = mask_A_l.copy()
    dir_l[-1, :] = True
    A_l = _assemble_2d_central_nonselfadjoint(x_left, y, D, bx_l, by_l, dir_l)

    q_div = q_star[ix_zero, :]
    bc_p = np.where(y > 1e-12, q_div, 0.0)
    bc_m = np.where(y < -1e-12, q_div, 0.0)
    if abs(y[iy_zero]) <= 1e-12:
        bc_p[iy_zero] = 0.5 * q_div[iy_zero]
        bc_m[iy_zero] = 0.5 * q_div[iy_zero]

    dv_p = np.zeros_like(bc_p)[None, :] * np.ones((x_left.size, 1))
    dv_p[-1, :] = bc_p
    p_plus = _solve_dir_elim(A_l, dir_l, dv_p)[0].reshape(x_left.size, ny)

    dv_m = np.zeros_like(dv_p)
    dv_m[-1, :] = bc_m
    p_minus = _solve_dir_elim(A_l, dir_l, dv_m)[0].reshape(x_left.size, ny)

    cons_err = float(np.max(np.abs(p_plus + p_minus - q_star[: ix_zero + 1, :])))

    return Model3PDEResult(
        x=x,
        y=y,
        D=D,
        delta=delta,
        x_bif=x_bif,
        eta=eta,
        min_A=(ax, ay),
        min_B=(bx_pt, by_pt),
        q_star=q_star,
        p_plus=p_plus,
        p_minus=p_minus,
        ix_zero=ix_zero,
        iy_zero=iy_zero,
        peclet_max=pe_max,
        residual_q_linf=res_q,
        conservation_err_linf=cons_err,
        q_on_sigma_min=float(np.min(q_div)),
        q_on_sigma_max=float(np.max(q_div)),
        _q_interp=RegularGridInterpolator((x, y), q_star, method="linear", bounds_error=False, fill_value=None),
        _pp_interp=RegularGridInterpolator((x_left, y), p_plus, method="linear", bounds_error=False, fill_value=None),
        _pm_interp=RegularGridInterpolator((x_left, y), p_minus, method="linear", bounds_error=False, fill_value=None),
    )


def compute_model3_2d_commitment_profile(
    pde_sol: Model3PDEResult,
    w_bif: float = 0.18,
    alpha_asym: float = 0.15,
    kappa_neck: float = 2.0,
    n_levels: int = 22,
    x0: tuple[float, float] | None = None,
    record_diagnostics: bool = False,
) -> Model3CommitmentProfile:
    """Compute 2D-limit Phi_+(l) and Lambda_+^eff = int_p^1 Phi_+(l) dl/l via exact left-domain Backward-PDE.

    Uses the exact non-reversible left-domain (x <= 0) Doob-h weighted Backward Kolmogorov BVP
    on the same grid as ``pde_sol``: exiting at {q* >= l} or Sigma={x=0} carries future reactive
    survival weight q*(x,y)/l, eliminating both O(h) overshoot on {q* >= l} and unweighted
    Sigma-crossing bias when q*(0,y) < l, enforcing martingale consistency and Phi_+(l) in [0, 1].
    """
    if x0 is None:
        x0 = (pde_sol.min_A[0] + 0.45, pde_sol.min_A[1])
    pts0 = pde_sol.eval_point(*x0)
    p = float(pts0["p"])
    w_plus = float(pts0["w_plus"])
    denom_var = w_plus * (1.0 - w_plus)

    x, y = pde_sol.x, pde_sol.y
    ix0 = pde_sol.ix_zero
    x_l = x[: ix0 + 1]
    nxl, nyl = x_l.size, y.size
    q_l = pde_sol.q_star[: ix0 + 1, :]
    p_plus = pde_sol.p_plus

    with np.errstate(divide="ignore", invalid="ignore"):
        chi_l = np.where(q_l > 1e-15, np.clip(p_plus / np.maximum(q_l, 1e-15), 0.0, 1.0), 0.5)
    ind_sig = np.where(y > 1e-12, 1.0, np.where(y < -1e-12, 0.0, 0.5))
    chi_l[-1, :] = ind_sig

    X_l, Y_l = np.meshgrid(x_l, y, indexing="ij")
    mask_A_l = (X_l - pde_sol.min_A[0]) ** 2 + (Y_l - pde_sol.min_A[1]) ** 2 <= 0.20**2
    bx_l, by_l = _drift_2d_limit(
        X_l, Y_l, pde_sol.delta, pde_sol.x_bif, w_bif, alpha_asym, kappa_neck, pde_sol.eta
    )
    A_base = _assemble_2d_central_nonselfadjoint(x_l, y, pde_sol.D, bx_l, by_l, mask_A_l)

    fx = (x0[0] - x_l[0]) / float(x_l[1] - x_l[0])
    fy = (x0[1] - y[0]) / float(y[1] - y[0])
    ix = int(np.clip(np.floor(fx), 0, nxl - 2))
    iy = int(np.clip(np.floor(fy), 0, nyl - 2))
    wx, wy = float(np.clip(fx - ix, 0.0, 1.0)), float(np.clip(fy - iy, 0.0, 1.0))

    def _interp_x0(arr: np.ndarray) -> float:
        return float(
            (1.0 - wx) * (1.0 - wy) * arr[ix, iy]
            + wx * (1.0 - wy) * arr[ix + 1, iy]
            + (1.0 - wx) * wy * arr[ix, iy + 1]
            + wx * wy * arr[ix + 1, iy + 1]
        )

    q_smax = float(np.max(q_l[-1, :]))
    q_cell_max = float(np.max(q_l[ix : ix + 2, iy : iy + 2]))
    p_start = min(0.85, max(p * 1.4, q_cell_max + 1e-6))
    interior = np.geomspace(p_start, 0.95, max(5, n_levels - 2))
    all_levels = np.concatenate([[p], interior, [1.0]])

    phi_vals = np.empty_like(all_levels)
    mean_vals = np.empty_like(all_levels)
    phi_vals[0] = 0.0
    mean_vals[0] = w_plus
    phi_vals[-1] = 1.0 if denom_var > 0.0 else 0.0
    mean_vals[-1] = w_plus
    diagnostics = [{"status": "not_evaluated"} for _ in all_levels] if record_diagnostics else []
    if record_diagnostics:
        diagnostics[0] = {"status": "launch_identity"}
        diagnostics[-1] = {"status": "terminal_identity"}

    sig_col = np.zeros_like(mask_A_l, dtype=bool)
    sig_col[-1, :] = True

    for idx_l in range(1, all_levels.size - 1):
        ell = float(all_levels[idx_l])
        if ell >= q_smax - 1e-12:
            if record_diagnostics:
                diagnostics[idx_l] = {"status": "saturated_identity"}
            mean_vals[idx_l] = w_plus
            phi_vals[idx_l] = 1.0 if denom_var > 0.0 else 0.0
            continue
        in_iso = q_l >= ell
        dm = mask_A_l | sig_col | in_iso
        if np.any(dm[ix : ix + 2, iy : iy + 2]):
            if record_diagnostics:
                diagnostics[idx_l] = {"status": "launch_cell_touches_mask"}
            phi_vals[idx_l] = 0.0
            mean_vals[idx_l] = w_plus
            continue

        free = (~dm).ravel()
        A_ff = A_base[free, :][:, free].tocsc()
        A_fd = A_base[free, :]

        # Exact Doob-h survival weight q*(x,y)/ell on both {q* >= ell} and Sigma={x=0}
        w_b = q_l / ell
        dv_g = np.zeros_like(q_l)
        dv_g[in_iso] = (chi_l[in_iso] ** 2) * w_b[in_iso]
        dv_g[-1, :] = ind_sig * w_b[-1, :]

        dv_m = np.zeros_like(q_l)
        dv_m[in_iso] = chi_l[in_iso] * w_b[in_iso]
        dv_m[-1, :] = ind_sig * w_b[-1, :]

        dv_r = np.zeros_like(q_l)
        dv_r[in_iso] = w_b[in_iso]
        dv_r[-1, :] = w_b[-1, :]

        lu = splu(A_ff)
        rhs = -(A_fd @ np.column_stack([dv_g.ravel(), dv_m.ravel(), dv_r.ravel()]))
        sol_f = lu.solve(rhs)

        def _eval_sol(dv: np.ndarray, s_col: np.ndarray) -> float:
            out_flat = dv.ravel().copy()
            out_flat[free] = s_col
            return _interp_x0(out_flat.reshape(nxl, nyl))

        gv = _eval_sol(dv_g, sol_f[:, 0])
        mv = _eval_sol(dv_m, sol_f[:, 1])
        rv = _eval_sol(dv_r, sol_f[:, 2])
        if record_diagnostics:
            residual_norm = np.max(np.abs(A_ff @ sol_f - rhs), axis=0)
            matrix_norm = float(np.max(np.asarray(abs(A_ff).sum(axis=1))))
            scales = matrix_norm * np.max(np.abs(sol_f), axis=0) + np.max(np.abs(rhs), axis=0)
            relative_residual = residual_norm / np.maximum(scales, np.finfo(np.float64).tiny)
            diagnostics[idx_l] = {
                "status": "solved" if rv > 0 else "invalid_normalizer",
                "first_moment_numerator": mv,
                "second_moment_numerator": gv,
                "normalizer": rv,
                "expected_normalizer": p / ell,
                "normalizer_relative_error": abs(rv * ell / p - 1.0),
                "backward_residuals_second_first_norm": relative_residual.tolist(),
                "absolute_residuals_second_first_norm": residual_norm.tolist(),
            }
        if rv <= 0.0:
            phi_vals[idx_l] = 0.0
            mean_vals[idx_l] = w_plus
            continue
        e2 = gv / rv
        e1 = mv / rv
        denom_e1 = e1 * (1.0 - e1)
        if record_diagnostics and denom_e1 <= 1e-15:
            diagnostics[idx_l]["status"] = "degenerate_channel_denominator"
        mean_vals[idx_l] = e1
        phi_vals[idx_l] = ((e2 - e1 * e1) / denom_e1) if denom_e1 > 1e-15 else 0.0

    lam_eff = float(np.trapezoid(phi_vals, np.log(all_levels)))
    return Model3CommitmentProfile(
        x0=x0,
        p=p,
        w_plus=w_plus,
        levels=all_levels,
        phi_plus=phi_vals,
        mean_chi_plus=mean_vals,
        lambda_plus_eff=lam_eff,
        abs_ln_p=float(-np.log(p)),
        level_diagnostics=tuple(diagnostics),
    )


# ---------------------------------------------------------------------------
# Fast Numba CPU FP64 kernels for 8D Model 3 dynamics in rotated R^8
# ---------------------------------------------------------------------------
@nb.njit(cache=True)
def _nb_reflect_latent(u: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> None:
    for d in range(8):
        if u[d] < lo[d]:
            u[d] = 2.0 * lo[d] - u[d]
            if u[d] > hi[d]:
                u[d] = lo[d]
        elif u[d] > hi[d]:
            u[d] = 2.0 * hi[d] - u[d]
            if u[d] < lo[d]:
                u[d] = hi[d]


@nb.njit(cache=True)
def _nb_drift_latent_8d(
    u: np.ndarray,
    delta: float,
    x_bif: float,
    w_bif: float,
    alpha_asym: float,
    kappa_neck: float,
    gamma_bath: float,
    eta: float,
    omega: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    out_b: np.ndarray,
) -> None:
    x = u[0]
    y = u[1]
    sig = 0.5 * (1.0 + np.tanh((x - x_bif) / w_bif))
    dsig = (2.0 / w_bif) * sig * (1.0 - sig)
    x2 = x * x
    y2 = y * y
    A_xy = 0.25 * (y2 - 1.0) * (y2 - 1.0) + x2 * y2 + delta * y
    B_y = 0.5 * kappa_neck * y2

    dv_dx = 4.0 * x * (x2 - 1.0) + alpha_asym * (x2 - 1.0) + dsig * (A_xy - B_y) + sig * (2.0 * x * y2)
    dv_dy = sig * (y * (y2 - 1.0) + 2.0 * x2 * y + delta) + (1.0 - sig) * (kappa_neck * y)

    bath_x = 0.0
    bath_y = 0.0
    for m in range(6):
        res = u[2 + m] - gamma_bath * (cx[m] * x + cy[m] * y)
        w_res = omega[m] * res
        out_b[2 + m] = -w_res
        bath_x += cx[m] * w_res
        bath_y += cy[m] * w_res

    dv_dx -= gamma_bath * bath_x
    dv_dy -= gamma_bath * bath_y

    fac = eta * np.exp(-(x2 + y2))
    out_b[0] = -dv_dx + fac * (-y)
    out_b[1] = -dv_dy + fac * x


@nb.njit(cache=True)
def _nb_matvec8(M: np.ndarray, v: np.ndarray, out: np.ndarray) -> None:
    for i in range(8):
        s = 0.0
        for j in range(8):
            s += M[i, j] * v[j]
        out[i] = s


@nb.njit(cache=True)
def _nb_surrogate_score(
    X: np.ndarray,
    X_mid: np.ndarray,
    d_hat: np.ndarray,
    beta_surr: float,
) -> float:
    s = 0.0
    for j in range(8):
        s += (X[j] - X_mid[j]) * d_hat[j]
    arg = beta_surr * s
    if arg > 35.0:
        return 1.0
    if arg < -35.0:
        return 0.0
    return 1.0 / (1.0 + np.exp(-arg))


@nb.njit(cache=True)
def _nb_advance_batch_model3(
    X_mat: np.ndarray,
    fc: np.ndarray,
    lc: np.ndarray,
    n_cross: np.ndarray,
    scores: np.ndarray,
    outcome: np.ndarray,
    steps_taken: np.ndarray,
    z_buf: np.ndarray,
    z_pos_start: int,
    l_target: float,
    max_steps_run: int,
    dt: float,
    sigma: float,
    Q: np.ndarray,
    QT: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    ax: float,
    ay: float,
    r_A2: float,
    bx_pt: float,
    by_pt: float,
    r_B2: float,
    delta: float,
    x_bif: float,
    w_bif: float,
    alpha_asym: float,
    kappa_neck: float,
    gamma_bath: float,
    eta: float,
    omega: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    X_mid: np.ndarray,
    d_hat: np.ndarray,
    beta_surr: float,
) -> tuple[int, int]:
    """Advance N walkers in observed R^8 until A, B, l_target (< 1.0), or max_steps_run."""
    n = X_mat.shape[0]
    z_pos = z_pos_start
    z_cap = z_buf.shape[0]
    steps_done = 0

    X_cur = np.empty(8, dtype=np.float64)
    u_cur = np.empty(8, dtype=np.float64)
    b_u = np.empty(8, dtype=np.float64)
    b_X = np.empty(8, dtype=np.float64)
    X_new = np.empty(8, dtype=np.float64)
    u_new = np.empty(8, dtype=np.float64)

    for i in range(n):
        if outcome[i] != 0:
            continue
        for d in range(8):
            X_cur[d] = X_mat[i, d]
        _nb_matvec8(QT, X_cur, u_cur)
        fc_i = fc[i]
        lc_i = lc[i]
        nc_i = n_cross[i]
        sc_i = scores[i]
        st_i = steps_taken[i]

        while st_i < max_steps_run:
            if z_pos >= z_cap:
                for d in range(8):
                    X_mat[i, d] = X_cur[d]
                fc[i] = fc_i
                lc[i] = lc_i
                n_cross[i] = nc_i
                scores[i] = sc_i
                steps_taken[i] = st_i
                return steps_done, z_pos

            x_prev = u_cur[0]
            y_prev = u_cur[1]
            _nb_drift_latent_8d(
                u_cur, delta, x_bif, w_bif, alpha_asym, kappa_neck,
                gamma_bath, eta, omega, cx, cy, b_u,
            )
            _nb_matvec8(Q, b_u, b_X)
            for d in range(8):
                X_new[d] = X_cur[d] + b_X[d] * dt + sigma * z_buf[z_pos, d]
            z_pos += 1
            st_i += 1
            steps_done += 1

            # Enforce reflecting latent box and map back to observed R^8
            _nb_matvec8(QT, X_new, u_new)
            _nb_reflect_latent(u_new, lo, hi)
            _nb_matvec8(Q, u_new, X_cur)
            for d in range(8):
                u_cur[d] = u_new[d]

            x_n = u_cur[0]
            y_n = u_cur[1]
            if x_prev < 0.0 and x_n >= 0.0:
                denom = x_n - x_prev
                alpha = (-x_prev / denom) if denom > 0.0 else 1.0
                yc = y_prev + alpha * (y_n - y_prev)
                sign_c = 1 if yc > 0.0 else -1
                if fc_i == 0:
                    fc_i = sign_c
                lc_i = sign_c
                nc_i += 1
            elif x_prev >= 0.0 and x_n < 0.0:
                nc_i += 1

            dA2 = (x_n - ax) * (x_n - ax) + (y_n - ay) * (y_n - ay)
            if dA2 <= r_A2:
                outcome[i] = 1
                sc_i = 0.0
                break

            dB2 = (x_n - bx_pt) * (x_n - bx_pt) + (y_n - by_pt) * (y_n - by_pt)
            if dB2 <= r_B2:
                outcome[i] = 2
                sc_i = 1.0
                break

            sc_i = _nb_surrogate_score(X_cur, X_mid, d_hat, beta_surr)
            if l_target < 1.0 and sc_i >= l_target:
                outcome[i] = 3
                break

        for d in range(8):
            X_mat[i, d] = X_cur[d]
        fc[i] = fc_i
        lc[i] = lc_i
        n_cross[i] = nc_i
        scores[i] = sc_i
        steps_taken[i] = st_i

    return steps_done, z_pos


@nb.njit(cache=True)
def _nb_trace_single_ams_model3(
    X_init: np.ndarray,
    fc_init: int,
    lc_init: int,
    z_buf: np.ndarray,
    z_pos_start: int,
    max_steps: int,
    dt: float,
    sigma: float,
    Q: np.ndarray,
    QT: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    ax: float,
    ay: float,
    r_A2: float,
    bx_pt: float,
    by_pt: float,
    r_B2: float,
    delta: float,
    x_bif: float,
    w_bif: float,
    alpha_asym: float,
    kappa_neck: float,
    gamma_bath: float,
    eta: float,
    omega: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    X_mid: np.ndarray,
    d_hat: np.ndarray,
    beta_surr: float,
    env_X: np.ndarray,
    env_score: np.ndarray,
    env_fc: np.ndarray,
    env_lc: np.ndarray,
    env_len_start: int,
) -> tuple[int, np.ndarray, int, int, int, int, int]:
    """Trace one 8D trajectory to A/B recording strict running-max envelope in R^8."""
    X_cur = X_init.copy()
    u_cur = np.empty(8, dtype=np.float64)
    _nb_matvec8(QT, X_cur, u_cur)
    b_u = np.empty(8, dtype=np.float64)
    b_X = np.empty(8, dtype=np.float64)
    X_new = np.empty(8, dtype=np.float64)
    u_new = np.empty(8, dtype=np.float64)

    fc_i = fc_init
    lc_i = lc_init
    env_len = env_len_start
    best_sc = env_score[env_len - 1]
    cap = env_X.shape[0]
    steps_taken = 0
    z_pos = z_pos_start
    z_cap = z_buf.shape[0]

    while steps_taken < max_steps:
        if z_pos >= z_cap:
            return -1, X_cur, fc_i, lc_i, env_len, steps_taken, z_pos

        x_prev = u_cur[0]
        y_prev = u_cur[1]
        _nb_drift_latent_8d(
            u_cur, delta, x_bif, w_bif, alpha_asym, kappa_neck,
            gamma_bath, eta, omega, cx, cy, b_u,
        )
        _nb_matvec8(Q, b_u, b_X)
        for d in range(8):
            X_new[d] = X_cur[d] + b_X[d] * dt + sigma * z_buf[z_pos, d]
        z_pos += 1
        steps_taken += 1

        _nb_matvec8(QT, X_new, u_new)
        _nb_reflect_latent(u_new, lo, hi)
        _nb_matvec8(Q, u_new, X_cur)
        for d in range(8):
            u_cur[d] = u_new[d]

        x_n = u_cur[0]
        y_n = u_cur[1]
        if x_prev < 0.0 and x_n >= 0.0:
            denom = x_n - x_prev
            alpha = (-x_prev / denom) if denom > 0.0 else 1.0
            yc = y_prev + alpha * (y_n - y_prev)
            sign_c = 1 if yc > 0.0 else -1
            if fc_i == 0:
                fc_i = sign_c
            lc_i = sign_c

        dA2 = (x_n - ax) * (x_n - ax) + (y_n - ay) * (y_n - ay)
        if dA2 <= r_A2:
            return 1, X_cur, fc_i, lc_i, env_len, steps_taken, z_pos

        dB2 = (x_n - bx_pt) * (x_n - bx_pt) + (y_n - by_pt) * (y_n - by_pt)
        if dB2 <= r_B2:
            return 2, X_cur, fc_i, lc_i, env_len, steps_taken, z_pos

        sc = _nb_surrogate_score(X_cur, X_mid, d_hat, beta_surr)
        if sc >= 1.0 - 1e-12:
            sc = 1.0 - 1e-12
        if sc > best_sc:
            best_sc = sc
            if env_len < cap:
                for d in range(8):
                    env_X[env_len, d] = X_cur[d]
                env_score[env_len] = sc
                env_fc[env_len] = fc_i
                env_lc[env_len] = lc_i
                env_len += 1

    return 0, X_cur, fc_i, lc_i, env_len, steps_taken, z_pos


def simulate_model3_dmc(
    cfg: Model3Config,
    n_traj: int = 100_000,
    max_steps: int = 1_000_000,
    batch_size: int = 100_000,
    rng: np.random.Generator | None = None,
    seed: int = 1800,
    seed_tier: str = "exploratory",
) -> Model3SimResult:
    """Fast Numba CPU FP64 Direct Monte Carlo simulator for 8D Model 3."""
    if rng is None:
        rng = make_rng(seed, tier=seed_tier)

    mins = find_model3_minima(cfg)
    ax, ay = float(mins.u_A[0]), float(mins.u_A[1])
    bx_pt, by_pt = float(mins.u_B[0]), float(mins.u_B[1])
    r_A2, r_B2 = cfg.r_A**2, cfg.r_B**2
    sigma = float(np.sqrt(2.0 * cfg.D * cfg.dt))
    diff_AB = mins.X_B - mins.X_A
    d_hat = diff_AB / float(np.linalg.norm(diff_AB))
    X_mid = 0.5 * (mins.X_A + mins.X_B)

    outcome_all = np.zeros(n_traj, dtype=np.int8)
    fc_all = np.zeros(n_traj, dtype=np.int8)
    lc_all = np.zeros(n_traj, dtype=np.int8)
    nc_all = np.zeros(n_traj, dtype=np.int32)
    steps_all = np.zeros(n_traj, dtype=np.int64)

    buf_rows = 32768
    z_buf = rng.standard_normal((buf_rows, 8))
    z_pos = 0
    total_steps = 0

    init_c = (1 if mins.u_0[1] > 0.0 else -1) if mins.u_0[0] >= 0.0 else 0

    for start in range(0, n_traj, batch_size):
        m = min(batch_size, n_traj - start)
        X_mat = np.tile(mins.X_0, (m, 1))
        fc = np.full(m, init_c, dtype=np.int8)
        lc = np.full(m, init_c, dtype=np.int8)
        nc = np.zeros(m, dtype=np.int32)
        scores = np.zeros(m, dtype=np.float64)
        outcome = np.zeros(m, dtype=np.int8)
        steps = np.zeros(m, dtype=np.int64)

        while np.any((outcome == 0) & (steps < max_steps)):
            st_done, new_pos = _nb_advance_batch_model3(
                X_mat, fc, lc, nc, scores, outcome, steps,
                z_buf, z_pos, 1.0, max_steps,
                cfg.dt, sigma, Q_SO8, Q_SO8_T, LATENT_BOUNDS_LO, LATENT_BOUNDS_HI,
                ax, ay, r_A2, bx_pt, by_pt, r_B2,
                cfg.delta, cfg.x_bif, cfg.w_bif, cfg.alpha_asym, cfg.kappa_neck,
                cfg.gamma_bath, cfg.eta, OMEGA_BATH, C_BATH_X, C_BATH_Y,
                X_mid, d_hat, cfg.beta_surr,
            )
            total_steps += st_done
            z_pos = new_pos
            if z_pos >= buf_rows:
                z_buf = rng.standard_normal((buf_rows, 8))
                z_pos = 0

        sl = slice(start, start + m)
        outcome_all[sl] = outcome
        fc_all[sl] = fc
        lc_all[sl] = lc
        nc_all[sl] = nc
        steps_all[sl] = steps

    n_hit_A = int(np.sum(outcome_all == 1))
    hitB = outcome_all == 2
    n_hit_B = int(np.sum(hitB))
    n_trunc = int(np.sum(outcome_all == 0))
    n_comp = n_hit_A + n_hit_B

    n_Bp = int(np.sum(hitB & (fc_all > 0)))
    n_Bm = int(np.sum(hitB & (fc_all <= 0)))
    n_Bp_last = int(np.sum(hitB & (lc_all > 0)))
    n_Bm_last = int(np.sum(hitB & (lc_all <= 0)))

    p_hat = n_hit_B / n_comp if n_comp > 0 else float("nan")
    pp_hat = n_Bp / n_comp if n_comp > 0 else float("nan")
    pm_hat = n_Bm / n_comp if n_comp > 0 else float("nan")
    wp_hat = n_Bp / n_hit_B if n_hit_B > 0 else float("nan")
    wp_last = n_Bp_last / n_hit_B if n_hit_B > 0 else float("nan")

    if n_hit_B > 0:
        rec_frac = float(np.mean(nc_all[hitB] > 1))
        flip_frac = float(np.mean((fc_all[hitB] > 0) != (lc_all[hitB] > 0)))
    else:
        rec_frac, flip_frac = float("nan"), float("nan")

    return Model3SimResult(
        D=cfg.D,
        delta=cfg.delta,
        x_bif=cfg.x_bif,
        gamma_bath=cfg.gamma_bath,
        eta=cfg.eta,
        dt=cfg.dt,
        n_traj=n_traj,
        n_hit_A=n_hit_A,
        n_hit_B=n_hit_B,
        n_hit_B_plus=n_Bp,
        n_hit_B_minus=n_Bm,
        n_hit_B_plus_last=n_Bp_last,
        n_hit_B_minus_last=n_Bm_last,
        n_truncated=n_trunc,
        p_hat=p_hat,
        p_ci95_wilson=wilson_ci_95(n_hit_B, n_comp),
        p_plus_hat=pp_hat,
        p_plus_ci95_wilson=wilson_ci_95(n_Bp, n_comp),
        p_minus_hat=pm_hat,
        w_plus_hat=wp_hat,
        w_plus_ci95_wilson=wilson_ci_95(n_Bp, n_hit_B) if n_hit_B > 0 else (0.0, 1.0),
        w_plus_last_hat=wp_last,
        recrossing_fraction=rec_frac,
        channel_flip_fraction=flip_frac,
        mean_steps=float(np.mean(steps_all)),
        total_sde_steps=total_steps,
        total_force_evals=total_steps,
    )
