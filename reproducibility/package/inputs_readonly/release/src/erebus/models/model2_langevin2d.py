"""Model 2: 2D dual-channel overdamped Langevin system, PDE committor/channel solver, and CPU/GPU SDEs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numba as nb
import numpy as np
import torch
from scipy import sparse
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import spsolve

from erebus.models.model0_double_well import _bernoulli, wilson_ci_95
from erebus.utils.logging_manifest import make_rng, make_torch_generator

SADDLE_NODE_THRESHOLD = 2.0 / (3.0 * np.sqrt(3.0))  # ~0.3849001794597505


@dataclass(frozen=True)
class CriticalPoint:
    """Single critical point of U(x, y) classified by Hessian eigenvalues."""

    name: str
    coords: tuple[float, float]
    energy: float
    grad_norm: float
    hessian_eigs: tuple[float, float]
    morse_index: int
    kind: Literal["minimum", "saddle", "hilltop"]


@dataclass(frozen=True)
class CriticalPointsResult:
    """Full critical-point analysis for Model 2 at a given delta."""

    delta: float
    below_saddle_node: bool
    min_A: CriticalPoint
    min_B: CriticalPoint
    saddle_minus: CriticalPoint
    saddle_plus: CriticalPoint | None
    hilltop: CriticalPoint | None
    barrier_minus: float
    barrier_plus: float | None


@dataclass
class Model2PDEResult:
    """CPU FP64 2D Backward Kolmogorov PDE solution for q*, p_+, and p_-."""

    x: np.ndarray
    y: np.ndarray
    D: float
    delta: float
    r_A: float
    r_B: float
    min_A: tuple[float, float]
    min_B: tuple[float, float]
    q_star: np.ndarray
    p_plus: np.ndarray
    p_minus: np.ndarray
    mask_A: np.ndarray
    mask_B: np.ndarray
    ix_zero: int
    iy_zero: int
    peclet_hx: float
    peclet_hy: float
    peclet_max: float
    scheme: str
    residual_q_linf: float
    residual_p_plus_linf: float
    residual_p_minus_linf: float
    conservation_err_linf: float
    _q_interp: RegularGridInterpolator
    _p_plus_interp: RegularGridInterpolator
    _p_minus_interp: RegularGridInterpolator

    def eval_q_star(self, pts: np.ndarray | tuple[float, float]) -> np.ndarray | float:
        arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        vals = self._q_interp(arr)
        return float(vals[0]) if np.ndim(pts) == 1 else vals

    def eval_p_plus(self, pts: np.ndarray | tuple[float, float]) -> np.ndarray | float:
        arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        vals = self._p_plus_interp(arr)
        return float(vals[0]) if np.ndim(pts) == 1 else vals

    def eval_p_minus(self, pts: np.ndarray | tuple[float, float]) -> np.ndarray | float:
        arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        vals = self._p_minus_interp(arr)
        return float(vals[0]) if np.ndim(pts) == 1 else vals

    def eval_point(self, x0: float, y0: float) -> dict[str, float]:
        q_val = float(self.eval_q_star((x0, y0)))
        pp_val = float(self.eval_p_plus((x0, y0)))
        pm_val = float(self.eval_p_minus((x0, y0)))
        w_plus = pp_val / q_val if q_val > 0.0 else float("nan")
        w_minus = pm_val / q_val if q_val > 0.0 else float("nan")
        return {
            "p": q_val,
            "p_plus": pp_val,
            "p_minus": pm_val,
            "w_plus": w_plus,
            "w_minus": w_minus,
        }


@dataclass(frozen=True)
class Model2CommitmentProfile:
    """Isocommittor channel commitment profile chi_+, Phi_+(l), and Lambda_+^eff."""

    x0: tuple[float, float]
    p: float
    p_plus: float
    w_plus: float
    chi_plus_grid: np.ndarray
    levels: np.ndarray
    phi_plus: np.ndarray
    var_chi_plus: np.ndarray
    mean_chi_plus: np.ndarray
    lambda_plus_eff: float
    hitting_densities: dict[float, tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class Model2SimResult:
    """Direct Monte Carlo simulation output for Model 2."""

    backend: str
    dtype: str
    x0: tuple[float, float]
    D: float
    delta: float
    dt: float
    n_traj: int
    n_hit_A: int
    n_hit_B: int
    n_hit_B_plus: int
    n_hit_B_minus: int
    n_truncated: int
    p_hat: float
    p_se: float
    p_ci95_wilson: tuple[float, float]
    p_plus_hat: float
    p_plus_se: float
    p_plus_ci95_wilson: tuple[float, float]
    p_minus_hat: float
    p_minus_se: float
    p_minus_ci95_wilson: tuple[float, float]
    w_plus_hat: float
    w_plus_se: float
    w_plus_ci95_wilson: tuple[float, float]
    mean_steps: float
    total_sde_steps: int
    total_force_evals: int
    n_hit_B_plus_last: int = 0
    n_hit_B_minus_last: int = 0
    p_plus_last_hat: float = float("nan")
    p_minus_last_hat: float = float("nan")
    w_plus_last_hat: float = float("nan")
    recrossing_fraction: float = float("nan")
    channel_flip_fraction: float = float("nan")


def potential_u2(x: np.ndarray | float, y: np.ndarray | float, delta: float = 0.0) -> np.ndarray | float:
    """Model 2 potential: U(x,y) = (x^2 - 1)^2 + 0.25 (y^2 - 1)^2 + x^2 y^2 + delta * y."""
    x2 = x * x
    y2 = y * y
    return (x2 - 1.0) ** 2 + 0.25 * (y2 - 1.0) ** 2 + x2 * y2 + delta * y


def grad_u2(
    x: np.ndarray | float,
    y: np.ndarray | float,
    delta: float = 0.0,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Exact analytical gradient (dU/dx, dU/dy) of Model 2."""
    x2 = x * x
    y2 = y * y
    gx = 2.0 * x * (2.0 * x2 + y2 - 2.0)
    gy = y * (y2 + 2.0 * x2 - 1.0) + delta
    return gx, gy


def hessian_u2(x: float, y: float) -> np.ndarray:
    """Exact analytical 2x2 Hessian of U(x, y) in FP64."""
    x2 = x * x
    y2 = y * y
    uxx = 12.0 * x2 + 2.0 * y2 - 4.0
    uxy = 4.0 * x * y
    uyy = 3.0 * y2 + 2.0 * x2 - 1.0
    return np.array([[uxx, uxy], [uxy, uyy]], dtype=np.float64)


def _newton_critical_point(
    x_init: float,
    y_init: float,
    delta: float,
    tol: float = 1e-14,
    max_iter: int = 100,
) -> tuple[float, float, float]:
    """2D Newton-Raphson solver for grad U(x, y) = 0 in CPU FP64."""
    x = float(x_init)
    y = float(y_init)
    for _ in range(max_iter):
        gx, gy = grad_u2(x, y, delta)
        gnorm = float(np.hypot(gx, gy))
        if gnorm < tol:
            return x, y, gnorm
        H = hessian_u2(x, y)
        step = np.linalg.solve(H, np.array([gx, gy], dtype=np.float64))
        x -= float(step[0])
        y -= float(step[1])
    gx, gy = grad_u2(x, y, delta)
    return x, y, float(np.hypot(gx, gy))


def _classify_point(name: str, x: float, y: float, delta: float, grad_norm: float) -> CriticalPoint:
    H = hessian_u2(x, y)
    eigs = np.linalg.eigvalsh(H)
    morse = int(np.sum(eigs < 0.0))
    if morse == 0:
        kind: Literal["minimum", "saddle", "hilltop"] = "minimum"
    elif morse == 1:
        kind = "saddle"
    else:
        kind = "hilltop"
    return CriticalPoint(
        name=name,
        coords=(float(x), float(y)),
        energy=float(potential_u2(x, y, delta)),
        grad_norm=float(grad_norm),
        hessian_eigs=(float(eigs[0]), float(eigs[1])),
        morse_index=morse,
        kind=kind,
    )


def find_critical_points(delta: float) -> CriticalPointsResult:
    """Find and classify all critical points of U(x, y; delta) via Newton-Raphson."""
    delta = float(delta)
    if abs(delta) >= 1.4:
        raise ValueError(f"|delta| too large for double-well structure: {delta}")

    # Minima exist for |delta| < sqrt(2), analytically at (+-sqrt(1 - delta^2/2), -delta)
    xa_g = -np.sqrt(max(1.0 - 0.5 * delta * delta, 0.01))
    xb_g = np.sqrt(max(1.0 - 0.5 * delta * delta, 0.01))
    xa, ya, gna = _newton_critical_point(xa_g, -delta, delta)
    xb, yb, gnb = _newton_critical_point(xb_g, -delta, delta)
    min_A = _classify_point("min_A", xa, ya, delta, gna)
    min_B = _classify_point("min_B", xb, yb, delta, gnb)

    # Along x = 0: cubic y^3 - y + delta = 0
    roots = np.roots([1.0, 0.0, -1.0, delta])
    real_roots = sorted([float(r.real) for r in roots if abs(r.imag) < 1e-10])
    below_sn = abs(delta) < SADDLE_NODE_THRESHOLD - 1e-12

    if len(real_roots) == 3:
        y_minus, y_zero, y_plus = real_roots[0], real_roots[1], real_roots[2]
        xm, ym, gnm = _newton_critical_point(0.0, y_minus, delta)
        xh, yh, gnh = _newton_critical_point(0.0, y_zero, delta)
        xp, yp, gnp = _newton_critical_point(0.0, y_plus, delta)
        saddle_minus = _classify_point("S_minus", xm, ym, delta, gnm)
        hilltop = _classify_point("M0", xh, yh, delta, gnh)
        saddle_plus = _classify_point("S_plus", xp, yp, delta, gnp)
    else:
        # Above saddle-node threshold: only one real root on x = 0
        y_single = real_roots[0]
        xm, ym, gnm = _newton_critical_point(0.0, y_single, delta)
        saddle_minus = _classify_point("S_minus", xm, ym, delta, gnm)
        hilltop = None
        saddle_plus = None

    barrier_minus = saddle_minus.energy - min_A.energy
    barrier_plus = (saddle_plus.energy - min_A.energy) if saddle_plus is not None else None

    return CriticalPointsResult(
        delta=delta,
        below_saddle_node=below_sn,
        min_A=min_A,
        min_B=min_B,
        saddle_minus=saddle_minus,
        saddle_plus=saddle_plus,
        hilltop=hilltop,
        barrier_minus=float(barrier_minus),
        barrier_plus=float(barrier_plus) if barrier_plus is not None else None,
    )


def verify_saddle_node_threshold(eps: float = 1e-4) -> dict[str, object]:
    """Verify saddle-node bifurcation at |delta_c| = 2 / (3 * sqrt(3))."""
    below = find_critical_points(SADDLE_NODE_THRESHOLD - eps)
    above = find_critical_points(SADDLE_NODE_THRESHOLD + eps)
    below_neg = find_critical_points(-(SADDLE_NODE_THRESHOLD - eps))
    above_neg = find_critical_points(-(SADDLE_NODE_THRESHOLD + eps))
    return {
        "theoretical_threshold": float(SADDLE_NODE_THRESHOLD),
        "below_has_two_saddles": (below.saddle_plus is not None and below.hilltop is not None),
        "above_loses_upper_saddle": (above.saddle_plus is None and above.hilltop is None),
        "neg_below_has_two_saddles": (below_neg.saddle_plus is not None and below_neg.hilltop is not None),
        "neg_above_loses_saddle": (above_neg.saddle_plus is None and above_neg.hilltop is None),
    }


def _assemble_2d_kolmogorov_matrix(
    x: np.ndarray,
    y: np.ndarray,
    D: float,
    delta: float,
    dirichlet_mask: np.ndarray,
    scheme: Literal["scharfetter_gummel", "central"] = "scharfetter_gummel",
) -> tuple[sparse.csc_matrix, np.ndarray]:
    """Assemble sparse CPU FP64 matrix for L u = -grad U . grad u + D Delta u = 0.

    dirichlet_mask: boolean array of shape (nx, ny) where Dirichlet BC holds.
    Outer boundary points not in dirichlet_mask satisfy reflecting Neumann du/dn = 0.
    """
    nx, ny = x.size, y.size
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    X, Y = np.meshgrid(x, y, indexing="ij")
    U = potential_u2(X, Y, delta)
    gx, gy = grad_u2(X, Y, delta)
    bx = -gx
    by = -gy

    N = nx * ny
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    if scheme == "scharfetter_gummel":
        # Interior couplings along x (for 0 <= i < nx-1) and y (for 0 <= j < ny-1)
        wx_plus = np.zeros((nx, ny), dtype=np.float64)
        wx_minus = np.zeros((nx, ny), dtype=np.float64)
        wy_plus = np.zeros((nx, ny), dtype=np.float64)
        wy_minus = np.zeros((nx, ny), dtype=np.float64)

        wx_plus[:-1, :] = D * inv_dx2 * _bernoulli((U[1:, :] - U[:-1, :]) / D)
        wx_minus[1:, :] = D * inv_dx2 * _bernoulli((U[:-1, :] - U[1:, :]) / D)
        wy_plus[:, :-1] = D * inv_dy2 * _bernoulli((U[:, 1:] - U[:, :-1]) / D)
        wy_minus[:, 1:] = D * inv_dy2 * _bernoulli((U[:, :-1] - U[:, 1:]) / D)

        # Reflecting Neumann BC at outer walls: du/dn = 0 -> drift normal term vanishes,
        # leaving 2*D/h^2 * (u_inward - u_wall)
        wx_plus[0, :] = 2.0 * D * inv_dx2
        wx_minus[-1, :] = 2.0 * D * inv_dx2
        wy_plus[:, 0] = 2.0 * D * inv_dy2
        wy_minus[:, -1] = 2.0 * D * inv_dy2
    elif scheme == "central":
        wx_plus = D * inv_dx2 + bx / (2.0 * dx)
        wx_minus = D * inv_dx2 - bx / (2.0 * dx)
        wy_plus = D * inv_dy2 + by / (2.0 * dy)
        wy_minus = D * inv_dy2 - by / (2.0 * dy)

        wx_plus[0, :] = 2.0 * D * inv_dx2
        wx_minus[0, :] = 0.0
        wx_minus[-1, :] = 2.0 * D * inv_dx2
        wx_plus[-1, :] = 0.0
        wy_plus[:, 0] = 2.0 * D * inv_dy2
        wy_minus[:, 0] = 0.0
        wy_minus[:, -1] = 2.0 * D * inv_dy2
        wy_plus[:, -1] = 0.0
    else:
        raise ValueError(f"Unknown discretization scheme: {scheme!r}")

    # Zero out couplings for Dirichlet rows, set diagonal = 1.0
    interior = ~dirichlet_mask
    wx_p = np.where(interior, wx_plus, 0.0)
    wx_m = np.where(interior, wx_minus, 0.0)
    wy_p = np.where(interior, wy_plus, 0.0)
    wy_m = np.where(interior, wy_minus, 0.0)

    diag = np.where(interior, -(wx_p + wx_m + wy_p + wy_m), 1.0)

    idx = np.arange(N, dtype=np.int64).reshape(nx, ny)
    rows: list[np.ndarray] = [idx.ravel()]
    cols: list[np.ndarray] = [idx.ravel()]
    vals: list[np.ndarray] = [diag.ravel()]

    # +x neighbor
    mask_xp = interior[:-1, :]
    if np.any(mask_xp):
        rows.append(idx[:-1, :][mask_xp])
        cols.append(idx[1:, :][mask_xp])
        vals.append(wx_p[:-1, :][mask_xp])

    # -x neighbor
    mask_xm = interior[1:, :]
    if np.any(mask_xm):
        rows.append(idx[1:, :][mask_xm])
        cols.append(idx[:-1, :][mask_xm])
        vals.append(wx_m[1:, :][mask_xm])

    # +y neighbor
    mask_yp = interior[:, :-1]
    if np.any(mask_yp):
        rows.append(idx[:, :-1][mask_yp])
        cols.append(idx[:, 1:][mask_yp])
        vals.append(wy_p[:, :-1][mask_yp])

    # -y neighbor
    mask_ym = interior[:, 1:]
    if np.any(mask_ym):
        rows.append(idx[:, 1:][mask_ym])
        cols.append(idx[:, :-1][mask_ym])
        vals.append(wy_m[:, 1:][mask_ym])

    A_mat = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N, N),
        dtype=np.float64,
    ).tocsc()
    return A_mat, idx


def _solve_dirichlet_system(
    A_mat: sparse.csc_matrix,
    dirichlet_mask: np.ndarray,
    dirichlet_values: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Solve A u = 0 on ~dirichlet_mask with exact Dirichlet values on dirichlet_mask."""
    dir_flat = dirichlet_mask.ravel()
    free_flat = ~dir_flat
    u = np.zeros(dir_flat.size, dtype=np.float64)
    u[dir_flat] = dirichlet_values.ravel()[dir_flat]

    A_ff = A_mat[free_flat, :][:, free_flat].tocsc()
    A_fd = A_mat[free_flat, :][:, dir_flat]
    rhs_f = -A_fd @ u[dir_flat]
    u_free = spsolve(A_ff, rhs_f)
    res = float(np.max(np.abs(A_ff @ u_free - rhs_f)))
    u[free_flat] = u_free
    return u, res


def solve_model2_pde(
    D: float,
    delta: float = 0.0,
    nx: int = 201,
    ny: int = 201,
    x_bounds: tuple[float, float] = (-1.8, 1.8),
    y_bounds: tuple[float, float] = (-2.0, 2.0),
    r_A: float = 0.2,
    r_B: float = 0.2,
    scheme: Literal["central", "scharfetter_gummel", "auto"] = "central",
) -> Model2PDEResult:
    """Solve CPU FP64 2D Backward Kolmogorov PDEs for q*(x,y) and channel probs p_+, p_-(x,y)."""
    if D <= 0.0:
        raise ValueError(f"D must be positive, got {D}")
    if nx < 11 or ny < 11:
        raise ValueError("nx and ny must be >= 11.")

    x = np.linspace(x_bounds[0], x_bounds[1], nx, dtype=np.float64)
    y = np.linspace(y_bounds[0], y_bounds[1], ny, dtype=np.float64)
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])

    ix_zero = int(np.argmin(np.abs(x)))
    if abs(x[ix_zero]) > 1e-12:
        raise ValueError(
            f"Grid must contain x = 0 exactly (use odd nx symmetric around 0). Closest x={x[ix_zero]}"
        )
    iy_zero = int(np.argmin(np.abs(y)))

    X, Y = np.meshgrid(x, y, indexing="ij")
    gx, gy = grad_u2(X, Y, delta)
    peclet_hx = float(np.max(np.abs(gx)) * dx / (2.0 * D))
    peclet_hy = float(np.max(np.abs(gy)) * dy / (2.0 * D))
    peclet_max = max(peclet_hx, peclet_hy)

    chosen_scheme: Literal["scharfetter_gummel", "central"]
    if scheme == "auto":
        chosen_scheme = "scharfetter_gummel" if peclet_max >= 0.9 else "central"
    else:
        chosen_scheme = scheme

    cp = find_critical_points(delta)
    ax, ay = cp.min_A.coords
    bx_pt, by_pt = cp.min_B.coords

    mask_A = (X - ax) ** 2 + (Y - ay) ** 2 <= r_A**2
    mask_B = (X - bx_pt) ** 2 + (Y - by_pt) ** 2 <= r_B**2
    mask_AB = mask_A | mask_B

    # 1. Global committor L q* = 0 on Omega \ (A U B)
    A_q, _ = _assemble_2d_kolmogorov_matrix(x, y, D, delta, mask_AB, scheme=chosen_scheme)
    dir_vals_q = np.zeros((nx, ny), dtype=np.float64)
    dir_vals_q[mask_B] = 1.0
    q_flat, res_q = _solve_dirichlet_system(A_q, mask_AB, dir_vals_q)
    q_star = q_flat.reshape(nx, ny)
    if float(np.min(q_star)) < -1e-12:
        raise RuntimeError(
            f"PDE solver produced negative q*={float(np.min(q_star)):.3e} < -1e-12 "
            f"(scheme={chosen_scheme}, Pe_max={peclet_max:.3f}); refine grid or check D."
        )

    # 2. Left-domain channel PDEs L p_+- = 0 on (Omega cap {x <= 0}) \ A
    x_left = x[: ix_zero + 1]
    nx_left = x_left.size
    mask_A_left = mask_A[: ix_zero + 1, :]
    dir_left = mask_A_left.copy()
    dir_left[-1, :] = True  # Dirichlet on x = 0

    A_left, _ = _assemble_2d_kolmogorov_matrix(
        x_left, y, D, delta, dir_left, scheme=chosen_scheme
    )

    q_div = q_star[ix_zero, :]
    bc_plus = np.where(y > 1e-12, q_div, 0.0)
    bc_minus = np.where(y < -1e-12, q_div, 0.0)
    if abs(y[iy_zero]) <= 1e-12:
        # Measure-zero dividing point (0, 0): symmetric 0.5/0.5 split preserves exact conservation
        bc_plus[iy_zero] = 0.5 * q_div[iy_zero]
        bc_minus[iy_zero] = 0.5 * q_div[iy_zero]

    dir_vals_pp = np.zeros((nx_left, ny), dtype=np.float64)
    dir_vals_pp[-1, :] = bc_plus
    dir_vals_pp[mask_A_left] = 0.0
    pp_flat, res_pp = _solve_dirichlet_system(A_left, dir_left, dir_vals_pp)
    p_plus = pp_flat.reshape(nx_left, ny)

    dir_vals_pm = np.zeros((nx_left, ny), dtype=np.float64)
    dir_vals_pm[-1, :] = bc_minus
    dir_vals_pm[mask_A_left] = 0.0
    pm_flat, res_pm = _solve_dirichlet_system(A_left, dir_left, dir_vals_pm)
    p_minus = pm_flat.reshape(nx_left, ny)

    cons_err = float(np.max(np.abs(p_plus + p_minus - q_star[: ix_zero + 1, :])))

    q_interp = RegularGridInterpolator((x, y), q_star, method="linear", bounds_error=False, fill_value=None)
    pp_interp = RegularGridInterpolator((x_left, y), p_plus, method="linear", bounds_error=False, fill_value=None)
    pm_interp = RegularGridInterpolator((x_left, y), p_minus, method="linear", bounds_error=False, fill_value=None)

    return Model2PDEResult(
        x=x,
        y=y,
        D=float(D),
        delta=float(delta),
        r_A=float(r_A),
        r_B=float(r_B),
        min_A=cp.min_A.coords,
        min_B=cp.min_B.coords,
        q_star=q_star,
        p_plus=p_plus,
        p_minus=p_minus,
        mask_A=mask_A,
        mask_B=mask_B,
        ix_zero=ix_zero,
        iy_zero=iy_zero,
        peclet_hx=peclet_hx,
        peclet_hy=peclet_hy,
        peclet_max=peclet_max,
        scheme=chosen_scheme,
        residual_q_linf=res_q,
        residual_p_plus_linf=res_pp,
        residual_p_minus_linf=res_pm,
        conservation_err_linf=cons_err,
        _q_interp=q_interp,
        _p_plus_interp=pp_interp,
        _p_minus_interp=pm_interp,
    )


def compute_model2_commitment_profile(
    pde_sol: Model2PDEResult,
    x0: tuple[float, float] = (-0.55, -0.10),
    n_levels: int = 25,
) -> Model2CommitmentProfile:
    """Compute chi_+(x,y), reactive hitting densities eta_l on Sigma_l, Phi_+(l), and Lambda_+^eff.

    chi_+(x, y) = p_+(x, y) / q*(x, y) for x < 0 (where q* > 0), and 1_{y > 0} for x >= 0.
    For l in (p, 0.5), eta_l on Sigma_l is computed via exact discrete adjoint Green's solve
    on {q* < l} \\ A; for l in [0.5, 1], Phi_+(l) = 1.0 identically under first-crossing C_+.
    """
    x = pde_sol.x
    y = pde_sol.y
    nx, ny = x.size, y.size
    ix0 = pde_sol.ix_zero
    q_star = pde_sol.q_star
    p_plus = pde_sol.p_plus

    # Full-grid chi_+(x, y)
    chi_grid = np.zeros((nx, ny), dtype=np.float64)
    q_left = q_star[:ix0, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        chi_left = np.where(q_left > 1e-15, p_plus[:ix0, :] / q_left, 0.5)
    chi_grid[:ix0, :] = np.clip(chi_left, 0.0, 1.0)
    chi_right_1d = np.where(y > 1e-12, 1.0, np.where(y < -1e-12, 0.0, 0.5))
    chi_grid[ix0:, :] = chi_right_1d[None, :]

    pts0 = pde_sol.eval_point(*x0)
    p = float(pts0["p"])
    pp0 = float(pts0["p_plus"])
    w_plus = float(pts0["w_plus"])
    denom_var = w_plus * (1.0 - w_plus)

    # Assemble left-domain generator (or downsampled <= 201x201 if grid is huge)
    stride = 1
    if nx > 251:
        stride = max(1, (nx - 1) // 200)
        # Ensure exact x=0 index remains in subgrid
        while (ix0 % stride) != 0 or ((nx - 1) % stride) != 0:
            stride += 1
    x_sub = x[: ix0 + 1 : stride]
    y_sub = y[::stride]
    q_sub = q_star[: ix0 + 1 : stride, ::stride]
    chi_sub = chi_grid[: ix0 + 1 : stride, ::stride]
    mask_A_sub = pde_sol.mask_A[: ix0 + 1 : stride, ::stride]
    nxs, nys = x_sub.size, y_sub.size

    scheme_sub: Literal["central", "scharfetter_gummel"] = (
        "scharfetter_gummel" if pde_sol.scheme == "scharfetter_gummel" else "central"
    )
    A_left_sub, _ = _assemble_2d_kolmogorov_matrix(
        x_sub, y_sub, pde_sol.D, pde_sol.delta, mask_A_sub, scheme=scheme_sub
    )

    # Bilinear point-source vector e_x0 on (x_sub, y_sub)
    dx_s = float(x_sub[1] - x_sub[0])
    dy_s = float(y_sub[1] - y_sub[0])
    fx = (x0[0] - x_sub[0]) / dx_s
    fy = (x0[1] - y_sub[0]) / dy_s
    ix = int(np.clip(np.floor(fx), 0, nxs - 2))
    iy = int(np.clip(np.floor(fy), 0, nys - 2))
    wx = float(np.clip(fx - ix, 0.0, 1.0))
    wy = float(np.clip(fy - iy, 0.0, 1.0))
    e_x0 = np.zeros((nxs, nys), dtype=np.float64)
    e_x0[ix, iy] = (1.0 - wx) * (1.0 - wy)
    e_x0[ix + 1, iy] = wx * (1.0 - wy)
    e_x0[ix, iy + 1] = (1.0 - wx) * wy
    e_x0[ix + 1, iy + 1] = wx * wy
    e_x0_flat = e_x0.ravel()

    # Log-spaced levels strictly outside e_x0 support up to 0.495 (pre-Sigma) plus [0.5, 1.0]
    q_stencil_max = float(np.max(q_sub[e_x0 > 0.0]))
    p_start = min(0.45, max(p * 1.08, q_stencil_max + 1e-6))
    pre_levels = np.geomspace(p_start, 0.495, max(5, n_levels - 2))
    post_levels = np.array([0.5, 0.75, 1.0], dtype=np.float64)
    all_levels = np.concatenate([[p], pre_levels, post_levels])

    phi_vals = np.empty_like(all_levels)
    var_vals = np.empty_like(all_levels)
    mean_vals = np.empty_like(all_levels)
    hitting_densities: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    X_sub, Y_sub = np.meshgrid(x_sub, y_sub, indexing="ij")
    coords_sub = np.column_stack([X_sub.ravel(), Y_sub.ravel()])
    chi_sub_flat = chi_sub.ravel()

    # At l = p (exact starting point x0): chi_+ is deterministic = w_plus -> Var = 0
    phi_vals[0] = 0.0
    var_vals[0] = 0.0
    mean_vals[0] = w_plus

    for idx_l in range(1, all_levels.size):
        ell = float(all_levels[idx_l])
        if ell >= 0.5 - 1e-12:
            # Post-Sigma: under first-crossing C_+, chi_+ in {0, 1} with mean w_plus
            mean_vals[idx_l] = w_plus
            var_vals[idx_l] = denom_var
            phi_vals[idx_l] = 1.0 if denom_var > 0.0 else 0.0
            continue

        in_dom = (~mask_A_sub) & (q_sub < ell)
        in_flat = in_dom.ravel()
        # Ensure x0 support is in domain
        if not np.all(in_flat[e_x0_flat > 0.0]):
            phi_vals[idx_l] = 0.0
            var_vals[idx_l] = 0.0
            mean_vals[idx_l] = w_plus
            continue

        sigma_mask = (~mask_A_sub) & (q_sub >= ell)
        sigma_flat = sigma_mask.ravel()
        A_ff = A_left_sub[in_flat, :][:, in_flat].tocsc()
        A_fd = A_left_sub[in_flat, :][:, sigma_flat]

        g_free = spsolve(A_ff.T, e_x0_flat[in_flat])
        w_sig = -(A_fd.T @ g_free)
        # Keep only positive boundary weights on active interface
        w_sig = np.maximum(w_sig, 0.0)
        w_sum = float(np.sum(w_sig))
        if w_sum <= 0.0:
            mean_vals[idx_l] = w_plus
            var_vals[idx_l] = 0.0
            phi_vals[idx_l] = 0.0
            continue

        eta = w_sig / w_sum
        nz = eta > 1e-14
        eta_nz = eta[nz]
        eta_nz = eta_nz / np.sum(eta_nz)
        chi_sig = chi_sub_flat[sigma_flat][nz]

        mu_chi = float(np.sum(eta_nz * chi_sig))
        var_chi = float(np.sum(eta_nz * (chi_sig - mu_chi) ** 2))
        mean_vals[idx_l] = mu_chi
        var_vals[idx_l] = var_chi
        phi_vals[idx_l] = (var_chi / denom_var) if denom_var > 1e-15 else 0.0
        hitting_densities[ell] = (coords_sub[sigma_flat][nz], eta_nz)

    # Integral Lambda_+^eff = int_p^1 Phi_+(l) dl / l = int_{ln p}^0 Phi_+(e^u) du
    log_l = np.log(all_levels)
    lambda_eff = float(np.trapezoid(phi_vals, log_l))

    return Model2CommitmentProfile(
        x0=(float(x0[0]), float(x0[1])),
        p=p,
        p_plus=pp0,
        w_plus=w_plus,
        chi_plus_grid=chi_grid,
        levels=all_levels,
        phi_plus=phi_vals,
        var_chi_plus=var_vals,
        mean_chi_plus=mean_vals,
        lambda_plus_eff=lambda_eff,
        hitting_densities=hitting_densities,
    )


@nb.njit(cache=True)
def _numba_langevin2d_step_kernel(
    x: np.ndarray,
    y: np.ndarray,
    crossed: np.ndarray,
    y_cross: np.ndarray,
    y_last_cross: np.ndarray,
    n_crossings: np.ndarray,
    outcome: np.ndarray,
    steps: np.ndarray,
    z_x: np.ndarray,
    z_y: np.ndarray,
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
) -> int:
    """Single Euler-Maruyama step over currently compacted active walkers in CPU FP64."""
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

        # Reflecting outer box Omega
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

        # Linear-interpolated crossing detection at x = 0 (first & last)
        if xi < 0.0 and xn >= 0.0:
            denom = xn - xi
            alpha = (-xi / denom) if denom > 0.0 else 1.0
            yc = yi + alpha * (yn - yi)
            if crossed[i] == 0:
                y_cross[i] = yc
                crossed[i] = 1
            y_last_cross[i] = yc
            n_crossings[i] += 1
        elif xi >= 0.0 and xn < 0.0:
            n_crossings[i] += 1

        x[i] = xn
        y[i] = yn
        steps[i] += 1

        # Exact stopping in A or B
        dA2 = (xn - ax) * (xn - ax) + (yn - ay) * (yn - ay)
        if dA2 <= r_A2:
            outcome[i] = 1
        else:
            dB2 = (xn - bx_pt) * (xn - bx_pt) + (yn - by_pt) * (yn - by_pt)
            if dB2 <= r_B2:
                outcome[i] = 2
    return n


def _summarize_model2_outcomes(
    backend: str,
    dtype_str: str,
    x0: tuple[float, float],
    D: float,
    delta: float,
    dt: float,
    n_traj: int,
    outcome_all: np.ndarray,
    crossed_all: np.ndarray,
    y_cross_all: np.ndarray,
    y_last_cross_all: np.ndarray,
    n_crossings_all: np.ndarray,
    steps_all: np.ndarray,
    total_sde_steps: int,
    total_force_evals: int,
) -> Model2SimResult:
    n_hit_A = int(np.sum(outcome_all == 1))
    hit_B_mask = outcome_all == 2
    n_hit_B = int(np.sum(hit_B_mask))
    n_truncated = int(np.sum(outcome_all == 0))
    n_completed = n_hit_A + n_hit_B

    # If started at x0[0] >= 0, crossed_all is already initialized to 1 with y0
    b_plus_mask = hit_B_mask & (crossed_all == 1) & (y_cross_all > 0.0)
    b_minus_mask = hit_B_mask & (crossed_all == 1) & (y_cross_all <= 0.0)
    n_hit_B_plus = int(np.sum(b_plus_mask))
    n_hit_B_minus = int(np.sum(b_minus_mask))

    b_plus_last_mask = hit_B_mask & (crossed_all == 1) & (y_last_cross_all > 0.0)
    b_minus_last_mask = hit_B_mask & (crossed_all == 1) & (y_last_cross_all <= 0.0)
    n_hit_B_plus_last = int(np.sum(b_plus_last_mask))
    n_hit_B_minus_last = int(np.sum(b_minus_last_mask))

    p_hat = n_hit_B / n_completed if n_completed > 0 else float("nan")
    p_se = float(np.sqrt(p_hat * (1.0 - p_hat) / n_completed)) if n_completed > 0 else float("nan")
    p_ci = wilson_ci_95(n_hit_B, n_completed)

    pp_hat = n_hit_B_plus / n_completed if n_completed > 0 else float("nan")
    pp_se = float(np.sqrt(pp_hat * (1.0 - pp_hat) / n_completed)) if n_completed > 0 else float("nan")
    pp_ci = wilson_ci_95(n_hit_B_plus, n_completed)

    pm_hat = n_hit_B_minus / n_completed if n_completed > 0 else float("nan")
    pm_se = float(np.sqrt(pm_hat * (1.0 - pm_hat) / n_completed)) if n_completed > 0 else float("nan")
    pm_ci = wilson_ci_95(n_hit_B_minus, n_completed)

    w_plus_hat = n_hit_B_plus / n_hit_B if n_hit_B > 0 else float("nan")
    w_plus_se = float(np.sqrt(w_plus_hat * (1.0 - w_plus_hat) / n_hit_B)) if n_hit_B > 0 else float("nan")
    w_plus_ci = wilson_ci_95(n_hit_B_plus, n_hit_B)

    pp_last_hat = n_hit_B_plus_last / n_completed if n_completed > 0 else float("nan")
    pm_last_hat = n_hit_B_minus_last / n_completed if n_completed > 0 else float("nan")
    w_plus_last_hat = n_hit_B_plus_last / n_hit_B if n_hit_B > 0 else float("nan")

    if n_hit_B > 0:
        recross_frac = float(np.mean(n_crossings_all[hit_B_mask] > 1))
        flip_mask = (y_cross_all[hit_B_mask] > 0.0) != (y_last_cross_all[hit_B_mask] > 0.0)
        flip_frac = float(np.mean(flip_mask))
    else:
        recross_frac = float("nan")
        flip_frac = float("nan")

    return Model2SimResult(
        backend=backend,
        dtype=dtype_str,
        x0=(float(x0[0]), float(x0[1])),
        D=float(D),
        delta=float(delta),
        dt=float(dt),
        n_traj=int(n_traj),
        n_hit_A=n_hit_A,
        n_hit_B=n_hit_B,
        n_hit_B_plus=n_hit_B_plus,
        n_hit_B_minus=n_hit_B_minus,
        n_truncated=n_truncated,
        p_hat=float(p_hat),
        p_se=p_se,
        p_ci95_wilson=p_ci,
        p_plus_hat=float(pp_hat),
        p_plus_se=pp_se,
        p_plus_ci95_wilson=pp_ci,
        p_minus_hat=float(pm_hat),
        p_minus_se=pm_se,
        p_minus_ci95_wilson=pm_ci,
        w_plus_hat=float(w_plus_hat),
        w_plus_se=w_plus_se,
        w_plus_ci95_wilson=w_plus_ci,
        mean_steps=float(np.mean(steps_all)),
        total_sde_steps=int(total_sde_steps),
        total_force_evals=int(total_force_evals),
        n_hit_B_plus_last=n_hit_B_plus_last,
        n_hit_B_minus_last=n_hit_B_minus_last,
        p_plus_last_hat=float(pp_last_hat),
        p_minus_last_hat=float(pm_last_hat),
        w_plus_last_hat=float(w_plus_last_hat),
        recrossing_fraction=recross_frac,
        channel_flip_fraction=flip_frac,
    )


def simulate_model2_cpu(
    x0: tuple[float, float],
    D: float,
    delta: float = 0.0,
    dt: float = 0.001,
    n_traj: int = 100_000,
    max_steps: int = 1_000_000,
    x_bounds: tuple[float, float] = (-1.8, 1.8),
    y_bounds: tuple[float, float] = (-2.0, 2.0),
    r_A: float = 0.2,
    r_B: float = 0.2,
    batch_size: int = 100_000,
    rng: np.random.Generator | None = None,
    seed: int = 1001,
    seed_tier: str = "exploratory",
) -> Model2SimResult:
    """CPU FP64 Numba-accelerated overdamped Langevin simulator for Model 2."""
    if D <= 0.0 or dt <= 0.0:
        raise ValueError("D and dt must be positive.")
    if rng is None:
        rng = make_rng(seed, tier=seed_tier)

    cp = find_critical_points(delta)
    ax, ay = cp.min_A.coords
    bx_pt, by_pt = cp.min_B.coords
    r_A2 = r_A * r_A
    r_B2 = r_B * r_B
    sigma = float(np.sqrt(2.0 * D * dt))
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    y_min, y_max = float(y_bounds[0]), float(y_bounds[1])

    outcome_all = np.zeros(n_traj, dtype=np.int8)
    crossed_all = np.zeros(n_traj, dtype=np.int8)
    y_cross_all = np.zeros(n_traj, dtype=np.float64)
    y_last_cross_all = np.zeros(n_traj, dtype=np.float64)
    n_crossings_all = np.zeros(n_traj, dtype=np.int32)
    steps_all = np.zeros(n_traj, dtype=np.int64)

    init_crossed = 1 if float(x0[0]) >= 0.0 else 0
    init_y_cross = float(x0[1]) if init_crossed else 0.0

    total_sde_steps = 0
    total_force_evals = 0

    for start in range(0, n_traj, batch_size):
        m = min(batch_size, n_traj - start)
        x = np.full(m, float(x0[0]), dtype=np.float64)
        y = np.full(m, float(x0[1]), dtype=np.float64)
        crossed = np.full(m, init_crossed, dtype=np.int8)
        y_cross = np.full(m, init_y_cross, dtype=np.float64)
        y_last_cross = np.full(m, init_y_cross, dtype=np.float64)
        n_crossings = np.zeros(m, dtype=np.int32)
        outcome = np.zeros(m, dtype=np.int8)
        steps = np.zeros(m, dtype=np.int64)
        orig_idx = np.arange(start, start + m, dtype=np.int64)

        # Handle edge case where x0 already lies inside A or B
        dA0 = (x - ax) ** 2 + (y - ay) ** 2
        dB0 = (x - bx_pt) ** 2 + (y - by_pt) ** 2
        if np.any(dA0 <= r_A2) or np.any(dB0 <= r_B2):
            outcome = np.where(dA0 <= r_A2, 1, np.where(dB0 <= r_B2, 2, 0)).astype(np.int8)
            done = outcome != 0
            if np.any(done):
                done_orig = orig_idx[done]
                outcome_all[done_orig] = outcome[done]
                crossed_all[done_orig] = crossed[done]
                y_cross_all[done_orig] = y_cross[done]
                y_last_cross_all[done_orig] = y_last_cross[done]
                keep = ~done
                x, y = x[keep], y[keep]
                crossed, y_cross = crossed[keep], y_cross[keep]
                y_last_cross, n_crossings = y_last_cross[keep], n_crossings[keep]
                outcome, steps, orig_idx = outcome[keep], steps[keep], orig_idx[keep]

        step = 0
        while x.size > 0 and step < max_steps:
            n_act = x.size
            z = rng.standard_normal((2, n_act))
            n_eval = _numba_langevin2d_step_kernel(
                x, y, crossed, y_cross, y_last_cross, n_crossings, outcome, steps,
                z[0], z[1],
                dt, sigma, delta,
                x_min, x_max, y_min, y_max,
                ax, ay, r_A2, bx_pt, by_pt, r_B2,
            )
            total_sde_steps += n_eval
            total_force_evals += n_eval

            done = outcome != 0
            if np.any(done):
                done_orig = orig_idx[done]
                outcome_all[done_orig] = outcome[done]
                crossed_all[done_orig] = crossed[done]
                y_cross_all[done_orig] = y_cross[done]
                y_last_cross_all[done_orig] = y_last_cross[done]
                n_crossings_all[done_orig] = n_crossings[done]
                steps_all[done_orig] = steps[done]

                keep = ~done
                x = x[keep]
                y = y[keep]
                crossed = crossed[keep]
                y_cross = y_cross[keep]
                y_last_cross = y_last_cross[keep]
                n_crossings = n_crossings[keep]
                outcome = outcome[keep]
                steps = steps[keep]
                orig_idx = orig_idx[keep]
            step += 1

        if x.size > 0:
            outcome_all[orig_idx] = 0
            crossed_all[orig_idx] = crossed
            y_cross_all[orig_idx] = y_cross
            y_last_cross_all[orig_idx] = y_last_cross
            n_crossings_all[orig_idx] = n_crossings
            steps_all[orig_idx] = steps

    return _summarize_model2_outcomes(
        backend="cpu_numba",
        dtype_str="float64",
        x0=x0,
        D=D,
        delta=delta,
        dt=dt,
        n_traj=n_traj,
        outcome_all=outcome_all,
        crossed_all=crossed_all,
        y_cross_all=y_cross_all,
        y_last_cross_all=y_last_cross_all,
        n_crossings_all=n_crossings_all,
        steps_all=steps_all,
        total_sde_steps=total_sde_steps,
        total_force_evals=total_force_evals,
    )


@torch.no_grad()
def simulate_model2_torch(
    x0: tuple[float, float],
    D: float,
    delta: float = 0.0,
    dt: float = 0.001,
    n_traj: int = 100_000,
    max_steps: int = 1_000_000,
    x_bounds: tuple[float, float] = (-1.8, 1.8),
    y_bounds: tuple[float, float] = (-2.0, 2.0),
    r_A: float = 0.2,
    r_B: float = 0.2,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float64,
    batch_size: int = 200_000,
    compact_every: int = 32,
    generator: torch.Generator | None = None,
    seed: int = 1001,
    seed_tier: str = "exploratory",
) -> Model2SimResult:
    """PyTorch (CPU or CUDA, float64 or float32) overdamped Langevin simulator for Model 2."""
    if D <= 0.0 or dt <= 0.0:
        raise ValueError("D and dt must be positive.")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for simulate_model2_torch, but CUDA is unavailable.")
    if generator is None:
        generator = make_torch_generator(seed, device=dev, tier=seed_tier)

    cp = find_critical_points(delta)
    ax, ay = cp.min_A.coords
    bx_pt, by_pt = cp.min_B.coords
    r_A2 = r_A * r_A
    r_B2 = r_B * r_B
    sigma = float(np.sqrt(2.0 * D * dt))
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    y_min, y_max = float(y_bounds[0]), float(y_bounds[1])

    outcome_all = np.zeros(n_traj, dtype=np.int8)
    crossed_all = np.zeros(n_traj, dtype=np.int8)
    y_cross_all = np.zeros(n_traj, dtype=np.float64)
    y_last_cross_all = np.zeros(n_traj, dtype=np.float64)
    n_crossings_all = np.zeros(n_traj, dtype=np.int32)
    steps_all = np.zeros(n_traj, dtype=np.int64)

    init_crossed = bool(float(x0[0]) >= 0.0)
    init_y_cross = float(x0[1]) if init_crossed else 0.0

    total_sde_steps = 0
    total_force_evals = 0

    for start in range(0, n_traj, batch_size):
        m = min(batch_size, n_traj - start)
        x = torch.full((m,), float(x0[0]), dtype=dtype, device=dev)
        y = torch.full((m,), float(x0[1]), dtype=dtype, device=dev)
        crossed = torch.full((m,), init_crossed, dtype=torch.bool, device=dev)
        y_cross = torch.full((m,), init_y_cross, dtype=dtype, device=dev)
        y_last_cross = torch.full((m,), init_y_cross, dtype=dtype, device=dev)
        n_crossings = torch.zeros((m,), dtype=torch.int32, device=dev)
        outcome = torch.zeros((m,), dtype=torch.int8, device=dev)
        steps = torch.zeros((m,), dtype=torch.int64, device=dev)
        orig_idx = torch.arange(start, start + m, dtype=torch.int64, device=dev)

        step = 0
        while step < max_steps:
            n_curr = x.shape[0]
            if n_curr == 0:
                break

            sub_steps = min(compact_every, max_steps - step)
            for _ in range(sub_steps):
                active = outcome == 0
                x2 = x * x
                y2 = y * y
                drift_x = -2.0 * x * (2.0 * x2 + y2 - 2.0)
                drift_y = -(y * (y2 + 2.0 * x2 - 1.0) + delta)
                total_force_evals += n_curr

                zx = torch.randn(n_curr, dtype=dtype, device=dev, generator=generator)
                zy = torch.randn(n_curr, dtype=dtype, device=dev, generator=generator)

                xn = torch.where(active, x + drift_x * dt + sigma * zx, x)
                yn = torch.where(active, y + drift_y * dt + sigma * zy, y)

                # Reflecting outer box Omega
                xn = torch.where(xn < x_min, 2.0 * x_min - xn, xn)
                xn = torch.where(xn > x_max, 2.0 * x_max - xn, xn)
                xn = torch.clamp(xn, x_min, x_max)

                yn = torch.where(yn < y_min, 2.0 * y_min - yn, yn)
                yn = torch.where(yn > y_max, 2.0 * y_max - yn, yn)
                yn = torch.clamp(yn, y_min, y_max)

                # First & last crossing Y_{tau_{x=0}}
                cross_up = active & (x < 0.0) & (xn >= 0.0)
                cross_down = active & (x >= 0.0) & (xn < 0.0)
                if torch.any(cross_up):
                    denom = torch.where(cross_up, xn - x, torch.ones_like(xn))
                    alpha = torch.where(denom > 0.0, -x / denom, torch.ones_like(xn))
                    y_interp = y + alpha * (yn - y)
                    first_now = cross_up & (~crossed)
                    y_cross = torch.where(first_now, y_interp, y_cross)
                    y_last_cross = torch.where(cross_up, y_interp, y_last_cross)
                    crossed = crossed | cross_up
                n_crossings = n_crossings + (cross_up | cross_down).to(torch.int32)

                x = xn
                y = yn
                steps = steps + active.to(torch.int64)

                # Stopping in A or B
                dA2 = (x - ax) ** 2 + (y - ay) ** 2
                dB2 = (x - bx_pt) ** 2 + (y - by_pt) ** 2
                hit_A_now = active & (dA2 <= r_A2)
                hit_B_now = active & (~hit_A_now) & (dB2 <= r_B2)
                outcome = torch.where(hit_A_now, torch.ones_like(outcome), outcome)
                outcome = torch.where(hit_B_now, torch.full_like(outcome, 2), outcome)

                step += 1

            # Compact completed trajectories every compact_every steps
            done = outcome != 0
            if torch.any(done):
                done_orig = orig_idx[done].cpu().numpy()
                outcome_all[done_orig] = outcome[done].cpu().numpy()
                crossed_all[done_orig] = crossed[done].cpu().numpy().astype(np.int8)
                y_cross_all[done_orig] = y_cross[done].cpu().numpy().astype(np.float64)
                y_last_cross_all[done_orig] = y_last_cross[done].cpu().numpy().astype(np.float64)
                n_crossings_all[done_orig] = n_crossings[done].cpu().numpy()
                steps_np = steps[done].cpu().numpy()
                steps_all[done_orig] = steps_np
                batch_steps = int(steps_np.sum())
                total_sde_steps += batch_steps

                keep = ~done
                x = x[keep]
                y = y[keep]
                crossed = crossed[keep]
                y_cross = y_cross[keep]
                y_last_cross = y_last_cross[keep]
                n_crossings = n_crossings[keep]
                outcome = outcome[keep]
                steps = steps[keep]
                orig_idx = orig_idx[keep]

        if x.shape[0] > 0:
            rem_orig = orig_idx.cpu().numpy()
            outcome_all[rem_orig] = outcome.cpu().numpy()
            crossed_all[rem_orig] = crossed.cpu().numpy().astype(np.int8)
            y_cross_all[rem_orig] = y_cross.cpu().numpy().astype(np.float64)
            y_last_cross_all[rem_orig] = y_last_cross.cpu().numpy().astype(np.float64)
            n_crossings_all[rem_orig] = n_crossings.cpu().numpy()
            steps_np = steps.cpu().numpy()
            steps_all[rem_orig] = steps_np
            rem_steps = int(steps_np.sum())
            total_sde_steps += rem_steps

    return _summarize_model2_outcomes(
        backend=f"torch_{dev.type}",
        dtype_str=str(dtype).replace("torch.", ""),
        x0=x0,
        D=D,
        delta=delta,
        dt=dt,
        n_traj=n_traj,
        outcome_all=outcome_all,
        crossed_all=crossed_all,
        y_cross_all=y_cross_all,
        y_last_cross_all=y_last_cross_all,
        n_crossings_all=n_crossings_all,
        steps_all=steps_all,
        total_sde_steps=total_sde_steps,
        total_force_evals=total_force_evals,
    )
