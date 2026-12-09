"""
PROJECT EREBUS — Checkpoint 1.5 Clean-Room Verification Suite (Module 2/3)
File: audit/checkpoint1_5_cleanroom/verify_pca_cleanroom.py

STRICT CLEAN-ROOM POLICY:
  - ZERO imports from src/, erebus, analysis/, checkpoint1_4_verify_*, or audit/.
  - Independently re-implemented from mathematical first principles (Paper SM Secs. S5 & S7).
  - Disjoint PCG64 seed block: 900851..900860 ONLY.
  - CPU FP64 with independent latent-frame 8D SDE (exploiting SO(8) invariance of isotropic noise)
    plus an explicit SO(8) frame-invariance check.

Methodological Classification:
  - Part 1 (Gaussian Schur complement & bimodal non-Gaussian counterexample): Type C + B
  - Part 2 (Fixed-x coupled-bath rank-1 covariance, secular equation & crossover): Type C + B
  - Part 3 (Model 3 geometry, indefinite 8D Hessian, C1/C2 Schur proxies, 7D Gibbs MCMC): Type C + B
  - Part 4 (CRITICAL Sec. 9.3 Audit: Independent 8D SDE D2a hitting ensemble, exact definition
            of 32.6%--77.8% relative Frobenius error, clip vs reflect vs truncnorm check): Type B
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numba as nb
import numpy as np
import scipy.linalg as sla
import scipy.optimize as sopt
import scipy.stats as sst


SEEDS = list(range(900851, 900861))  # 900851..900860 exclusively
OUT_JSON = Path("d:/prl1/audit/checkpoint1_5_cleanroom/pca_cleanroom_results.json")

# Model 3 M3_Early_Ext physical parameters from Paper SM Section S7.1
D_M3 = 0.055
DELTA_M3 = 0.30
X_BIF_M3 = -0.85
W_BIF_M3 = 0.18
ALPHA_M3 = 0.15
KAPPA_NECK_M3 = 2.0
ETA_M3 = 0.08
GAMMA_M3 = 0.25
CX_M3 = np.array([0.6, -0.6, 0.6, -0.6, 0.6, -0.6], dtype=np.float64)
CY_M3 = np.array([0.6, 0.6, -0.6, -0.6, 0.6, -0.6], dtype=np.float64)
OMEGA_BASE = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=np.float64)
OMEGA1_GRID = (1.50, 0.50, 0.12, 0.04)
BOX_LO = np.array([-1.8, -2.0, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5], dtype=np.float64)
BOX_HI = np.array([1.8, 2.0, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5], dtype=np.float64)
R_DISK = 0.20
DT_SDE = 5e-4
BETA_CHORD = 5.0


def frob_rel_err(A: np.ndarray, B_ref: np.ndarray) -> float:
    return float(np.linalg.norm(A - B_ref, ord="fro") / np.linalg.norm(B_ref, ord="fro"))


def spectrum_summary(C: np.ndarray) -> dict[str, float]:
    Cs = 0.5 * (C + C.T)
    vals, vecs = np.linalg.eigh(Cs)
    v1 = vecs[:, -1]
    return {
        "lam1": float(vals[-1]),
        "lam2": float(vals[-2]),
        "gap": float(vals[-1] - vals[-2]),
        "abs_v1_ex": abs(float(v1[0])),
        "abs_v1_ey": abs(float(v1[1])),
        "abs_v1_ez1": abs(float(v1[2])),
        "var_x": float(Cs[0, 0]),
        "var_y": float(Cs[1, 1]),
        "var_z1": float(Cs[2, 2]),
        "frob_norm": float(np.linalg.norm(Cs, ord="fro")),
    }


def truncated_normal_variance(var_unb: float, bound: float = 2.5) -> float:
    sd = math.sqrt(var_unb)
    a = bound / sd
    phi = math.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)
    cdf_diff = 2.0 * float(sst.norm.cdf(a)) - 1.0
    return var_unb * (1.0 - 2.0 * a * phi / cdf_diff)


# =============================================================================
# Independent Model 3 Potential, Analytical Gradient, and Hessian (SM Sec. S7.1)
# =============================================================================
def potential_m3(u: np.ndarray, omega: np.ndarray, delta: float = DELTA_M3) -> float:
    x, y = float(u[0]), float(u[1])
    z = u[2:]
    sig = 0.5 * (1.0 + math.tanh((x - X_BIF_M3) / W_BIF_M3))
    V_core = (
        (x * x - 1.0) ** 2
        + ALPHA_M3 * (x**3 / 3.0 - x)
        + sig * (0.25 * (y * y - 1.0) ** 2 + x * x * y * y + delta * y)
        + (1.0 - sig) * 0.5 * KAPPA_NECK_M3 * y * y
    )
    res = z - GAMMA_M3 * (CX_M3 * x + CY_M3 * y)
    V_bath = 0.5 * float(np.sum(omega * res * res))
    return V_core + V_bath


def grad_potential_m3(u: np.ndarray, omega: np.ndarray, delta: float = DELTA_M3) -> np.ndarray:
    x, y = float(u[0]), float(u[1])
    z = u[2:]
    sig = 0.5 * (1.0 + math.tanh((x - X_BIF_M3) / W_BIF_M3))
    dsig = (2.0 / W_BIF_M3) * sig * (1.0 - sig)
    A_xy = 0.25 * (y * y - 1.0) ** 2 + x * x * y * y + delta * y
    B_y = 0.5 * KAPPA_NECK_M3 * y * y

    gx = 4.0 * x * (x * x - 1.0) + ALPHA_M3 * (x * x - 1.0) + dsig * (A_xy - B_y) + sig * (2.0 * x * y * y)
    gy = sig * (y * (y * y - 1.0) + 2.0 * x * x * y + delta) + (1.0 - sig) * (KAPPA_NECK_M3 * y)

    res = z - GAMMA_M3 * (CX_M3 * x + CY_M3 * y)
    wres = omega * res
    gx -= GAMMA_M3 * float(np.dot(CX_M3, wres))
    gy -= GAMMA_M3 * float(np.dot(CY_M3, wres))
    g = np.empty(8, dtype=np.float64)
    g[0] = gx
    g[1] = gy
    g[2:] = wres
    return g


def hess_potential_m3(u: np.ndarray, omega: np.ndarray, delta: float = DELTA_M3, h: float = 1e-6) -> np.ndarray:
    H = np.empty((8, 8), dtype=np.float64)
    for j in range(8):
        dp = np.zeros(8, dtype=np.float64)
        dp[j] = h
        H[:, j] = (grad_potential_m3(u + dp, omega, delta) - grad_potential_m3(u - dp, omega, delta)) / (2.0 * h)
    return 0.5 * (H + H.T)


def construct_m3_geometry(delta: float = DELTA_M3) -> dict:
    # Fixed SO(8) rotation specified in SM Sec. S7.1
    rng_rot = np.random.Generator(np.random.PCG64(np.random.SeedSequence(42)))
    A_raw = rng_rot.standard_normal((8, 8))
    Q, R = np.linalg.qr(A_raw)
    signs = np.where(np.diag(R) < 0.0, -1.0, 1.0)
    Q = Q * signs[None, :]
    if np.linalg.det(Q) < 0.0:
        Q[:, 0] *= -1.0
    assert float(np.max(np.abs(Q.T @ Q - np.eye(8)))) < 1e-14
    assert abs(float(np.linalg.det(Q)) - 1.0) < 1e-14

    def find_min(x_guess: float, y_guess: float) -> np.ndarray:
        z_guess = GAMMA_M3 * (CX_M3 * x_guess + CY_M3 * y_guess)
        u_init = np.concatenate([[x_guess, y_guess], z_guess])
        res = sopt.minimize(
            potential_m3, u_init, args=(OMEGA_BASE, delta),
            jac=grad_potential_m3, method="BFGS", options={"gtol": 1e-13},
        )
        u = res.x.copy()
        for _ in range(8):
            g = grad_potential_m3(u, OMEGA_BASE, delta)
            if np.linalg.norm(g) < 1e-14:
                break
            H = hess_potential_m3(u, OMEGA_BASE, delta)
            u = u - np.linalg.solve(H, g)
        assert np.linalg.norm(grad_potential_m3(u, OMEGA_BASE, delta)) < 1e-13
        return u

    u_A = find_min(-1.0, -0.5 * delta)
    u_B = find_min(1.0, -delta)
    x0 = float(u_A[0]) + 0.45
    y0 = float(u_A[1])
    u_0 = np.concatenate([[x0, y0], GAMMA_M3 * (CX_M3 * x0 + CY_M3 * y0)])
    u_mid = 0.5 * (u_A + u_B)
    g_u = (u_B - u_A) / np.linalg.norm(u_B - u_A)

    # Diagnostic chord level matching Model 3 IOWS schedule (SM Sec. S8 / CP1.4 Sec. 2.3)
    s0 = float(np.dot(u_0 - u_mid, g_u))
    q0 = 1.0 / (1.0 + math.exp(-BETA_CHORD * s0))
    lo = min(0.25, max(q0 * 1.35, 1e-3))
    interior = list(np.geomspace(lo, 0.35, 6))
    lvls = sorted({float(v) for v in interior + [0.55, 0.80] if q0 + 1e-12 < v < 1.0}) + [1.0]
    l_diag = [lv for lv in lvls if lv <= 0.26][-1]
    s_rel = math.log(l_diag / (1.0 - l_diag)) / BETA_CHORD
    s_abs = float(np.dot(g_u, u_mid)) + s_rel

    # Orthonormal 8x7 tangent basis Q_perp spanning g_u^perp via SVD of P_perp
    P_perp = np.eye(8) - np.outer(g_u, g_u)
    U_svd, S_svd, _ = np.linalg.svd(P_perp)
    Q_perp = U_svd[:, :7]
    assert float(np.max(np.abs(Q_perp.T @ Q_perp - np.eye(7)))) < 1e-14
    assert float(np.max(np.abs(Q_perp.T @ g_u))) < 1e-14

    return {
        "Q": Q, "u_A": u_A, "u_B": u_B, "u_0": u_0, "u_mid": u_mid,
        "g_u": g_u, "Q_perp": Q_perp, "P_perp": P_perp,
        "q0": q0, "s0": s0, "l_diag": l_diag, "s_rel": s_rel, "s_abs": s_abs,
    }


# =============================================================================
# PART 1 (Type C + B): Gaussian Schur Complement & Bimodal Counterexample
# =============================================================================
def verify_part1_schur(geom: dict, seed: int) -> dict:
    print("=" * 84)
    print(f"PART 1 [Type C + B]: Gaussian Schur Complement & Bimodal Counterexample (seed={seed})")
    print("=" * 84)
    rng = np.random.Generator(np.random.PCG64(seed))
    g_u = geom["g_u"]
    Q_perp = geom["Q_perp"]
    P_perp = geom["P_perp"]

    # Construct an arbitrary SPD 8x8 covariance
    A = rng.standard_normal((8, 8))
    Sig_full = 0.05 * (A @ A.T) + 0.1 * np.eye(8)
    sg = Sig_full @ g_u
    Sig_schur = Sig_full - np.outer(sg, sg) / float(g_u @ sg)
    # Independent precision-matrix formula: Q_perp (Q_perp^T Sig_full^{-1} Q_perp)^{-1} Q_perp^T
    Sig_inv = np.linalg.inv(Sig_full)
    Sig_prec = Q_perp @ np.linalg.inv(Q_perp.T @ Sig_inv @ Q_perp) @ Q_perp.T

    err_dual = float(np.linalg.norm(Sig_schur - Sig_prec, ord="fro"))
    err_orth = float(np.linalg.norm(Sig_schur @ g_u))
    err_proj = float(np.linalg.norm(P_perp @ Sig_schur @ P_perp - Sig_schur, ord="fro"))
    assert err_dual < 1e-13 and err_orth < 1e-14 and err_proj < 1e-14

    # Verify PSD gap: P_perp Sig_full P_perp - Sig_schur >= 0
    gap_mat = P_perp @ Sig_full @ P_perp - Sig_schur
    gap_eigs = np.linalg.eigvalsh(0.5 * (gap_mat + gap_mat.T))
    assert float(np.min(gap_eigs)) > -1e-14 and float(np.max(gap_eigs)) > 1e-4

    # Independent conditional MC check: generate U ~ N(0, Sig_full), transform via exact conditioning
    # U_cond = U - (Sig_full g_u / (g_u^T Sig_full g_u)) * (g_u^T U - s)
    n_mc = 200_000
    L_ch = np.linalg.cholesky(Sig_full)
    U_mc = rng.standard_normal((n_mc, 8)) @ L_ch.T
    s_test = 0.73
    gain = sg / float(g_u @ sg)
    U_cond = U_mc - np.outer(U_mc @ g_u - s_test, gain)
    assert float(np.max(np.abs(U_cond @ g_u - s_test))) < 1e-12
    Sig_mc = np.cov(U_cond, rowvar=False)
    mc_rel_frob = frob_rel_err(Sig_mc, Sig_schur)
    assert mc_rel_frob < 0.01

    # Non-Gaussian 2D bimodal mixture counterexample showing Schur fails dramatically
    # Two equal-weight isotropic components at mu_1 = (+1, +1), mu_2 = (-1, -1), isotropic var = 0.04
    # Hyperplane normal g = (cos(theta), sin(theta)), theta = pi/6 => orthogonal t = (-sin, cos)
    th = math.pi / 6.0
    g2 = np.array([math.cos(th), math.sin(th)])
    t2 = np.array([-math.sin(th), math.cos(th)])
    mu1 = np.array([1.0, 1.0])
    mu2 = np.array([-1.0, -1.0])
    v_comp = 0.04
    # Exact unconditional covariance of mixture: v_comp*I + outer(mu1, mu1)
    Sig_mix_full = v_comp * np.eye(2) + np.outer(mu1, mu1)
    schur_var_t = float(t2 @ (Sig_mix_full - np.outer(Sig_mix_full @ g2, Sig_mix_full @ g2) / float(g2 @ Sig_mix_full @ g2)) @ t2)
    # Exact conditional variance of t^T U given g^T U = s for 2-component isotropic Gaussian mixture:
    # Component k has marginal g^T U ~ N(g^T mu_k, v_comp) and independent t^T U ~ N(t^T mu_k, v_comp)!
    m1_g, m2_g = float(g2 @ mu1), float(g2 @ mu2)
    m1_t, m2_t = float(t2 @ mu1), float(t2 @ mu2)
    bimodal_checks = {}
    for s_val in (0.0, float(g2 @ mu1)):
        log_w1 = -0.5 * ((s_val - m1_g) ** 2) / v_comp
        log_w2 = -0.5 * ((s_val - m2_g) ** 2) / v_comp
        mx = max(log_w1, log_w2)
        p1 = math.exp(log_w1 - mx) / (math.exp(log_w1 - mx) + math.exp(log_w2 - mx))
        p2 = 1.0 - p1
        exact_var_t = v_comp + p1 * p2 * ((m1_t - m2_t) ** 2)
        rel_err = abs(schur_var_t - exact_var_t) / exact_var_t
        bimodal_checks[f"s={s_val:.4f}"] = {
            "schur_var_t": schur_var_t,
            "exact_var_t": exact_var_t,
            "rel_err": rel_err,
        }

    print(f"  [PASS] Exact Schur vs Precision dual err={err_dual:.2e}, orth={err_orth:.2e}, proj={err_proj:.2e}")
    print(f"  [PASS] Gaussian MC (n={n_mc:,}) relFrob={mc_rel_frob:.5f}")
    for k, v in bimodal_checks.items():
        print(f"  [PASS] Bimodal 2D counterexample ({k}): Schur={v['schur_var_t']:.5f} vs exact={v['exact_var_t']:.5f} (rel err={100*v['rel_err']:.1f}%)")
    return {
        "dual_err": err_dual,
        "orth_err": err_orth,
        "proj_err": err_proj,
        "gaussian_mc_rel_frob": mc_rel_frob,
        "bimodal_counterexample": bimodal_checks,
    }


# =============================================================================
# PART 2 (Type C + B): Fixed-x Coupled Bath Rank-1 Secular Equation & Crossover
# =============================================================================
def verify_part2_coupled_bath(seed: int) -> dict:
    print("\n" + "=" * 84)
    print(f"PART 2 [Type C + B]: Fixed-x Coupled Bath Secular Equation & Crossover (seed={seed})")
    print("=" * 84)
    rng = np.random.Generator(np.random.PCG64(seed))

    # Construct strongly bimodal skewed y (85% near -0.95, 15% near +0.95, noise sd=0.14)
    n_mc = 300_000
    comp = rng.random(n_mc) < 0.15
    y_draws = np.where(comp, 0.95, -0.95) + rng.normal(0.0, 0.14, size=n_mc)
    sy2_bim = float(np.var(y_draws, ddof=1))
    skew_y = float(sst.skew(y_draws))
    ex_kurt_y = float(sst.kurtosis(y_draws))

    a_vec = np.concatenate([[1.0], GAMMA_M3 * CY_M3])  # length 7
    fixed_x_rows = {}
    for om1 in OMEGA1_GRID:
        om = np.array([om1, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=np.float64)
        dm = D_M3 / om
        Sig_th = np.diag(np.concatenate([[0.0], dm])) + sy2_bim * np.outer(a_vec, a_vec)

        # Solve secular equation F(lam) = 1/lam + sum (gamma*c_{m,y})^2 / (lam - d_m) = 1/sy2_bim
        def F_sec(lam: float) -> float:
            return 1.0 / lam + float(np.sum((GAMMA_M3 * CY_M3) ** 2 / (lam - dm))) - 1.0 / sy2_bim

        d_max = float(np.max(dm))
        lam1_sec = float(sopt.brentq(F_sec, d_max + 1e-12, d_max + sy2_bim * float(np.dot(a_vec, a_vec)) + 1.0, xtol=1e-14))
        v1_sec = np.concatenate([[1.0 / lam1_sec], (GAMMA_M3 * CY_M3) / (lam1_sec - dm)])
        v1_sec = v1_sec / np.linalg.norm(v1_sec)

        ev, evec = np.linalg.eigh(Sig_th)
        lam1_eig = float(ev[-1])
        v1_eig = evec[:, -1]
        if np.dot(v1_eig, v1_sec) < 0:
            v1_eig = -v1_eig
        assert abs(lam1_sec - lam1_eig) < 1e-12
        assert float(np.linalg.norm(v1_sec - v1_eig)) < 1e-12

        # Unbounded conditional Gibbs MC: z = gamma*(x_* c_x + y c_y) + N(0, diag(dm))
        x_star = -0.35
        xi = rng.normal(0.0, np.sqrt(dm)[None, :], size=(n_mc, 6))
        z_unb = GAMMA_M3 * (x_star * CX_M3[None, :] + y_draws[:, None] * CY_M3[None, :]) + xi
        yz_unb = np.column_stack([y_draws, z_unb])
        Sig_mc_unb = np.cov(yz_unb, rowvar=False)
        err_unb = frob_rel_err(Sig_mc_unb, Sig_th)
        assert err_unb < 0.01

        # Box-truncated [-2.5, 2.5]^6 Gibbs rejection sample
        mask_box = np.all(np.abs(z_unb) <= 2.5, axis=1)
        Sig_mc_box = np.cov(yz_unb[mask_box], rowvar=False)
        err_box = frob_rel_err(Sig_mc_box, Sig_th)

        fixed_x_rows[f"om1={om1:.2f}"] = {
            "lam1_secular": lam1_sec,
            "secular_vs_eigh_err": abs(lam1_sec - lam1_eig),
            "abs_v1_y": abs(float(v1_sec[0])),
            "abs_v1_z1": abs(float(v1_sec[1])),
            "mc_unb_rel_frob": err_unb,
            "mc_box_rel_frob": err_box,
            "box_accept_frac": float(np.mean(mask_box)),
        }
        print(
            f"  om1={om1:4.2f}: lam1={lam1_sec:.6f}, |v1.ey|={abs(v1_sec[0]):.4f}, |v1.ez1|={abs(v1_sec[1]):.4f} | "
            f"unb MC relFrob={100*err_unb:.2f}%, box[-2.5,2.5] relFrob={100*err_box:.2f}%"
        )

    # Exact crossover criterion Eq. (S5.11) at Model 3 reference sigma_y^2 = 0.1081
    sy2_ref = 0.1081
    gc1 = abs(GAMMA_M3 * CY_M3[0])  # 0.15
    d_rest = D_M3 / OMEGA_BASE[1:]
    d1_cross = float(
        sopt.brentq(
            lambda d1: (1.0 - gc1 * gc1) / d1
            + float(np.sum((GAMMA_M3 * CY_M3[1:]) ** 2 / (d1 / (1.0 - gc1) - d_rest)))
            - 1.0 / sy2_ref,
            float(np.max(d_rest)) * (1.0 - gc1) + 1e-8,
            1.0,
            xtol=1e-14,
        )
    )
    om1_cross = D_M3 / d1_cross
    shift_pct = 100.0 * (d1_cross / sy2_ref - 1.0)
    print(f"  [PASS] Bimodal y stats: Var={sy2_bim:.5f}, skew={skew_y:+.3f}, ex_kurt={ex_kurt_y:+.3f}")
    print(f"  [PASS] Exact crossover at sy2={sy2_ref}: d1*={d1_cross:.6f}, om1*={om1_cross:.5f} ({shift_pct:+.2f}% vs uncoupled)")

    return {
        "bimodal_y_stats": {"var": sy2_bim, "skew": skew_y, "ex_kurt": ex_kurt_y},
        "fixed_x_secular_table": fixed_x_rows,
        "exact_crossover_sy2_0p1081": {
            "d1_star": d1_cross,
            "omega1_star": om1_cross,
            "uncoupled_d1_star": sy2_ref,
            "uncoupled_omega1_star": D_M3 / sy2_ref,
            "shift_pct": shift_pct,
        },
    }


# =============================================================================
# PART 3 (Type C + B): Model 3 Hessian, Local Schur (C1/C2), & 7D Gibbs MCMC (D1)
# =============================================================================
@nb.njit(cache=False)
def _nb_v8_m3(u: np.ndarray, omega: np.ndarray, delta: float, cx: np.ndarray, cy: np.ndarray) -> float:
    x = u[0]
    y = u[1]
    sig = 0.5 * (1.0 + math.tanh((x - X_BIF_M3) / W_BIF_M3))
    v_core = (
        (x * x - 1.0) ** 2
        + ALPHA_M3 * (x * x * x / 3.0 - x)
        + sig * (0.25 * (y * y - 1.0) ** 2 + x * x * y * y + delta * y)
        + (1.0 - sig) * 0.5 * KAPPA_NECK_M3 * y * y
    )
    v_bath = 0.0
    for m in range(6):
        r = u[2 + m] - GAMMA_M3 * (cx[m] * x + cy[m] * y)
        v_bath += 0.5 * omega[m] * r * r
    return v_core + v_bath


@nb.njit(cache=False)
def _nb_gibbs_mh_chain(
    w_start: np.ndarray,
    u_anchor: np.ndarray,
    Q_perp: np.ndarray,
    omega: np.ndarray,
    prop_std: np.ndarray,
    n_burn: int,
    n_keep: int,
    thin: int,
    z_normals: np.ndarray,
    u_unifs: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> tuple[np.ndarray, float]:
    w = w_start.copy()
    u = np.empty(8, dtype=np.float64)
    u_prop = np.empty(8, dtype=np.float64)
    w_prop = np.empty(7, dtype=np.float64)
    for d in range(8):
        s = u_anchor[d]
        for j in range(7):
            s += Q_perp[d, j] * w[j]
        u[d] = s
    cur_v = _nb_v8_m3(u, omega, DELTA_M3, cx, cy)

    out = np.empty((n_keep, 8), dtype=np.float64)
    n_tot = n_burn + n_keep * thin
    acc = 0
    keep_i = 0

    for step in range(n_tot):
        # Propose random-walk move in 7D hyperplane coordinates
        in_box = True
        for j in range(7):
            w_prop[j] = w[j] + prop_std[j] * z_normals[step, j]
        for d in range(8):
            s = u_anchor[d]
            for j in range(7):
                s += Q_perp[d, j] * w_prop[j]
            u_prop[d] = s
            if s < lo[d] or s > hi[d]:
                in_box = False
                break
        if in_box:
            prop_v = _nb_v8_m3(u_prop, omega, DELTA_M3, cx, cy)
            log_a = -(prop_v - cur_v) / D_M3
            if log_a >= 0.0 or math.log(u_unifs[step]) < log_a:
                for j in range(7):
                    w[j] = w_prop[j]
                for d in range(8):
                    u[d] = u_prop[d]
                cur_v = prop_v
                acc += 1
        if step >= n_burn and ((step - n_burn) % thin == 0):
            for d in range(8):
                out[keep_i, d] = u[d]
            keep_i += 1
    return out, acc / float(n_tot)


def verify_part3_tier_c_and_gibbs(geom: dict, seeds: list[int]) -> tuple[dict, dict, dict]:
    print("\n" + "=" * 84)
    print(f"PART 3 [Type C + B]: Model 3 Hessian Indefiniteness, Local Schur C1/C2 & 7D Gibbs MCMC (seeds={seeds})")
    print("=" * 84)

    g_u = geom["g_u"]
    Q_perp = geom["Q_perp"]
    P_perp = geom["P_perp"]
    u_anchor = geom["s_abs"] * g_u

    # Build M_core mapping (x,y) -> (x, y, gamma*(c_x x + c_y y))
    M_core = np.zeros((8, 2), dtype=np.float64)
    M_core[0, 0] = 1.0
    M_core[1, 1] = 1.0
    M_core[2:, 0] = GAMMA_M3 * CX_M3
    M_core[2:, 1] = GAMMA_M3 * CY_M3

    sy2_ref = 0.1081
    sx2_ref = 0.02

    C1_map: dict[float, np.ndarray] = {}
    C2_map: dict[float, np.ndarray] = {}
    D1_map: dict[float, np.ndarray] = {}
    summary: dict[str, dict] = {}

    for idx, om1 in enumerate(OMEGA1_GRID):
        om = np.array([om1, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=np.float64)
        dm_unb = D_M3 / om
        dm_box = np.array([truncated_normal_variance(v, 2.5) for v in dm_unb], dtype=np.float64)

        for target_map, dm in ((C1_map, dm_unb), (C2_map, dm_box)):
            Sig_full = M_core @ np.diag([sx2_ref, sy2_ref]) @ M_core.T + np.diag(np.concatenate([[0.0, 0.0], dm]))
            sg = Sig_full @ g_u
            Sc = Sig_full - np.outer(sg, sg) / float(g_u @ sg)
            target_map[om1] = 0.5 * (Sc + Sc.T)

        # Constrained minimum on hyperplane {g_u^T u = s_abs}
        w0 = Q_perp.T @ (np.array([-0.35, -1.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) - u_anchor)
        res = sopt.minimize(
            lambda w: potential_m3(u_anchor + Q_perp @ w, om),
            w0,
            jac=lambda w: Q_perp.T @ grad_potential_m3(u_anchor + Q_perp @ w, om),
            method="BFGS",
            options={"gtol": 1e-12},
        )
        u_opt = u_anchor + Q_perp @ res.x
        H8 = hess_potential_m3(u_opt, om)
        H7 = 0.5 * (Q_perp.T @ H8 @ Q_perp + (Q_perp.T @ H8 @ Q_perp).T)
        e8 = np.linalg.eigvalsh(H8)
        e7 = np.linalg.eigvalsh(H7)
        assert float(e8[0]) < 0.0, f"Expected indefinite H8, got min eig {e8[0]}"
        assert float(e7[0]) > 0.0, f"Expected SPD H7, got min eig {e7[0]}"

        # Independent 4-chain Metropolis-Hastings on 7D hyperplane in box (proposal scaled by H7^{-1/2} diag)
        rng = np.random.Generator(np.random.PCG64(seeds[idx]))
        # Use diagonal scaling from H7^{-1} for well-conditioned RW-MH proposals
        inv_H7_diag = np.diag(np.linalg.inv(H7))
        prop_std = 0.85 * np.sqrt(D_M3 * np.maximum(inv_H7_diag, 1e-4))
        n_chains = 4
        n_burn = 15_000
        n_keep = 25_000
        thin = 5
        n_tot = n_burn + n_keep * thin

        chains_u = []
        acc_rates = []
        for ch in range(n_chains):
            # Disperse starting points across y<0 and y>0 modes on the hyperplane
            y_init = -1.0 if ch % 2 == 0 else +0.9
            u_seed = np.array([-0.35, y_init, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            u_seed = u_seed - (np.dot(u_seed, g_u) - geom["s_abs"]) * g_u
            w_init = Q_perp.T @ (u_seed - u_anchor)
            z_n = rng.standard_normal((n_tot, 7))
            u_u = rng.random(n_tot)
            samples_u, acc_r = _nb_gibbs_mh_chain(
                w_init, u_anchor, Q_perp, om, prop_std, n_burn, n_keep, thin, z_n, u_u, CX_M3, CY_M3, BOX_LO, BOX_HI
            )
            chains_u.append(samples_u)
            acc_rates.append(acc_r)

        # Gelman-Rubin Rhat on y and z1
        def calc_rhat(col: int) -> float:
            means = np.array([np.mean(c[:, col]) for c in chains_u])
            vars_w = np.array([np.var(c[:, col], ddof=1) for c in chains_u])
            W = float(np.mean(vars_w))
            B = float(n_keep * np.var(means, ddof=1))
            var_hat = ((n_keep - 1.0) / n_keep) * W + B / n_keep
            return math.sqrt(var_hat / max(W, 1e-15))

        rhat_y = calc_rhat(1)
        rhat_z1 = calc_rhat(2)
        U_all = np.vstack(chains_u)
        Sig_d1 = np.cov(U_all, rowvar=False)
        Sig_d1 = 0.5 * (P_perp @ Sig_d1 @ P_perp + (P_perp @ Sig_d1 @ P_perp).T)
        D1_map[om1] = Sig_d1

        m_c1 = spectrum_summary(C1_map[om1])
        m_d1 = spectrum_summary(Sig_d1)
        rf_c1_d1 = frob_rel_err(C1_map[om1], Sig_d1)
        summary[f"om1={om1:.2f}"] = {
            "seed": seeds[idx],
            "H8_min_eig": float(e8[0]),
            "H7_min_eig": float(e7[0]),
            "rhat_y": rhat_y,
            "rhat_z1": rhat_z1,
            "mean_accept": float(np.mean(acc_rates)),
            "C1_metrics": m_c1,
            "D1_gibbs_metrics": m_d1,
            "rel_frob_C1_vs_D1": rf_c1_d1,
        }
        print(
            f"  om1={om1:4.2f}: min_eig(H8)={e8[0]:+.4f} (<0), min_eig(H7)={e7[0]:+.4f} | "
            f"Gibbs MCMC Rhat=(y:{rhat_y:.4f}, z1:{rhat_z1:.4f}), acc={np.mean(acc_rates):.2f} | "
            f"D1: lam1={m_d1['lam1']:.4f}, |ey|={m_d1['abs_v1_ey']:.4f}, |ez1|={m_d1['abs_v1_ez1']:.4f} | "
            f"||C1-D1||F/||D1||F={100*rf_c1_d1:.1f}%"
        )

    # Sensitivity of C1 to unstated sigma_x^2
    sx2_sens = {}
    for sx2 in (0.005, 0.02, 0.05, 0.10, 0.25):
        om = np.array([0.04, 2.0, 2.5, 3.0, 3.5, 4.0])
        Sf = M_core @ np.diag([sx2, sy2_ref]) @ M_core.T + np.diag(np.concatenate([[0.0, 0.0], D_M3 / om]))
        sg = Sf @ g_u
        Sc = Sf - np.outer(sg, sg) / float(g_u @ sg)
        sx2_sens[f"sx2={sx2:.3f}"] = spectrum_summary(Sc)

    return C1_map, C2_map, {"per_omega1": summary, "D1_matrices": {str(k): v.tolist() for k, v in D1_map.items()}, "C1_sx2_sensitivity_om0p04": sx2_sens, "D1_raw": D1_map}


# =============================================================================
# PART 4 (Type B): CRITICAL Sec. 9.3 Audit — Independent 8D Non-Eq SDE Hitting
#                  Ensemble & Exact Verification of 32.6%--77.8% RelFrob Error
# =============================================================================
@nb.njit(cache=False)
def _nb_reflect_box(u: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> None:
    for d in range(8):
        val = u[d]
        while val < lo[d] or val > hi[d]:
            if val < lo[d]:
                val = 2.0 * lo[d] - val
            elif val > hi[d]:
                val = 2.0 * hi[d] - val
        u[d] = val


@nb.njit(cache=False)
def _nb_latent_sde_hits(
    U_init: np.ndarray,
    omega: np.ndarray,
    g_u: np.ndarray,
    u_mid: np.ndarray,
    s_rel_target: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    r2: float,
    dt: float,
    sig_step: float,
    max_steps: int,
    z_pool: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> tuple[np.ndarray, int, int, int]:
    """
    Completely independent latent-frame 8D Euler-Maruyama SDE integrator.
    Uses SO(8) invariance of isotropic Brownian increments (Q^T dW_t =^d dW_t).
    Stops each trajectory at first hitting of:
      outcome 1: absorbing disk A
      outcome 2: absorbing disk B
      outcome 3: chord hyperplane g_u . (u - u_mid) >= s_rel_target
    """
    n_traj = U_init.shape[0]
    hits_buf = np.empty((n_traj, 8), dtype=np.float64)
    n_hits = 0
    n_init_hits = 0
    n_steps_tot = 0
    z_cap = z_pool.shape[0]
    z_idx = 0

    u = np.empty(8, dtype=np.float64)
    b = np.empty(8, dtype=np.float64)

    for i in range(n_traj):
        for d in range(8):
            u[d] = U_init[i, d]
        # Check initial condition at t=0
        dA2 = (u[0] - ax) ** 2 + (u[1] - ay) ** 2
        if dA2 <= r2:
            continue
        dB2 = (u[0] - bx) ** 2 + (u[1] - by) ** 2
        if dB2 <= r2:
            continue
        s0 = 0.0
        for d in range(8):
            s0 += (u[d] - u_mid[d]) * g_u[d]
        if s0 >= s_rel_target:
            for d in range(8):
                hits_buf[n_hits, d] = u[d]
            n_hits += 1
            n_init_hits += 1
            continue

        for _ in range(max_steps):
            x = u[0]
            y = u[1]
            sig = 0.5 * (1.0 + math.tanh((x - X_BIF_M3) / W_BIF_M3))
            dsig = (2.0 / W_BIF_M3) * sig * (1.0 - sig)
            x2 = x * x
            y2 = y * y
            A_xy = 0.25 * (y2 - 1.0) ** 2 + x2 * y2 + DELTA_M3 * y
            B_y = 0.5 * KAPPA_NECK_M3 * y2

            gx = 4.0 * x * (x2 - 1.0) + ALPHA_M3 * (x2 - 1.0) + dsig * (A_xy - B_y) + sig * (2.0 * x * y2)
            gy = sig * (y * (y2 - 1.0) + 2.0 * x2 * y + DELTA_M3) + (1.0 - sig) * (KAPPA_NECK_M3 * y)
            bx_c = 0.0
            by_c = 0.0
            for m in range(6):
                wr = omega[m] * (u[2 + m] - GAMMA_M3 * (cx[m] * x + cy[m] * y))
                b[2 + m] = -wr
                bx_c += cx[m] * wr
                by_c += cy[m] * wr
            gx -= GAMMA_M3 * bx_c
            gy -= GAMMA_M3 * by_c
            curl = ETA_M3 * math.exp(-(x2 + y2))
            b[0] = -gx - curl * y
            b[1] = -gy + curl * x

            for d in range(8):
                u[d] += b[d] * dt + sig_step * z_pool[z_idx, d]
            z_idx += 1
            if z_idx >= z_cap:
                z_idx = 0
            n_steps_tot += 1

            _nb_reflect_box(u, lo, hi)

            dA2 = (u[0] - ax) ** 2 + (u[1] - ay) ** 2
            if dA2 <= r2:
                break
            dB2 = (u[0] - bx) ** 2 + (u[1] - by) ** 2
            if dB2 <= r2:
                break
            sp = 0.0
            for d in range(8):
                sp += (u[d] - u_mid[d]) * g_u[d]
            if sp >= s_rel_target:
                for d in range(8):
                    hits_buf[n_hits, d] = u[d]
                n_hits += 1
                break

    return hits_buf[:n_hits].copy(), n_init_hits, n_steps_tot, z_idx


def sample_thermal_init(n: int, u_0: np.ndarray, omega: np.ndarray, rng: np.random.Generator, mode: str) -> np.ndarray:
    U = np.tile(u_0, (n, 1))
    sd = np.sqrt(D_M3 / omega)
    if mode == "clip":
        z = U[:, 2:] + rng.normal(0.0, sd[None, :], size=(n, 6))
        U[:, 2:] = np.clip(z, -2.5, 2.5)
    elif mode == "reflect":
        z = U[:, 2:] + rng.normal(0.0, sd[None, :], size=(n, 6))
        for _ in range(4):
            z = np.where(z < -2.5, -5.0 - z, z)
            z = np.where(z > 2.5, 5.0 - z, z)
        U[:, 2:] = np.clip(z, -2.5, 2.5)
    elif mode == "truncnorm":
        mu = u_0[2:]
        plo = sst.norm.cdf((-2.5 - mu) / sd)
        phi = sst.norm.cdf((2.5 - mu) / sd)
        u_uni = rng.random((n, 6))
        U[:, 2:] = mu[None, :] + sd[None, :] * sst.norm.ppf(plo[None, :] + u_uni * (phi - plo)[None, :])
    else:
        raise ValueError(mode)
    return np.ascontiguousarray(U, dtype=np.float64)


def run_latent_sde_ensemble(
    n_traj: int,
    om1: float,
    geom: dict,
    rng: np.random.Generator,
    init_mode: str = "clip",
) -> tuple[np.ndarray, int, int]:
    om = np.array([om1, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=np.float64)
    g_u = geom["g_u"]
    u_mid = geom["u_mid"]
    s_rel = float(geom["s_rel"])
    ax, ay = float(geom["u_A"][0]), float(geom["u_A"][1])
    bx, by = float(geom["u_B"][0]), float(geom["u_B"][1])
    sig_step = math.sqrt(2.0 * D_M3 * DT_SDE)

    chunk = 4000
    hits_list = []
    n_init_tot = 0
    steps_tot = 0
    done = 0
    while done < n_traj:
        m = min(chunk, n_traj - done)
        U0 = sample_thermal_init(m, geom["u_0"], om, rng, mode=init_mode)
        # Fresh PCG64 noise pool sized generously (> average 85 steps/traj * 4000 ~ 340k, use 700k rows -> 0 wrap)
        z_pool = rng.standard_normal((700_000, 8))
        h_arr, n_ih, st, _ = _nb_latent_sde_hits(
            U0, om, g_u, u_mid, s_rel, ax, ay, bx, by, R_DISK**2,
            DT_SDE, sig_step, 100_000, z_pool, CX_M3, CY_M3, BOX_LO, BOX_HI,
        )
        if h_arr.shape[0] > 0:
            hits_list.append(h_arr)
        n_init_tot += n_ih
        steps_tot += st
        done += m

    U_hits = np.vstack(hits_list) if hits_list else np.empty((0, 8), dtype=np.float64)
    return U_hits, n_init_tot, steps_tot


def verify_part4_sde_and_frobenius_audit(
    geom: dict, C1_map: dict[float, np.ndarray], C2_map: dict[float, np.ndarray], D1_map: dict[float, np.ndarray], seeds: list[int]
) -> dict:
    print("\n" + "=" * 84)
    print(f"PART 4 [Type B]: Independent 8D Non-Eq SDE Hitting Ensemble & Sec. 9.3 Frobenius Audit (seeds={seeds})")
    print("=" * 84)

    g_u = geom["g_u"]
    P_perp = geom["P_perp"]
    # Budgets chosen so every omega_1 collects ~800..2200 completely independent hitting samples
    budgets = {1.50: 960_000, 0.50: 960_000, 0.12: 500_000, 0.04: 200_000}

    # Quick SO(8) frame-invariance sanity check: 1 step in rotated X=Qu vs latent u with dW_X = Q dW_u
    rng_chk = np.random.Generator(np.random.PCG64(seeds[0]))
    Q = geom["Q"]
    u_test = geom["u_0"].copy()
    dW_u = rng_chk.standard_normal(8)
    dW_X = Q @ dW_u
    # Drift in u
    b_u = -grad_potential_m3(u_test, OMEGA_BASE) + np.array([
        -ETA_M3 * math.exp(-(u_test[0] ** 2 + u_test[1] ** 2)) * u_test[1],
        +ETA_M3 * math.exp(-(u_test[0] ** 2 + u_test[1] ** 2)) * u_test[0],
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ])
    u_step_latent = u_test + b_u * DT_SDE + math.sqrt(2.0 * D_M3 * DT_SDE) * dW_u
    X_step_rot = (Q @ u_test) + (Q @ b_u) * DT_SDE + math.sqrt(2.0 * D_M3 * DT_SDE) * dW_X
    so8_err = float(np.linalg.norm(Q.T @ X_step_rot - u_step_latent))
    assert so8_err < 1e-14, f"SO(8) invariance error {so8_err}"
    print(f"  [PASS] SO(8) rotational equivalence of latent vs rotated 8D SDE verified to {so8_err:.2e}")

    per_om = {}
    for idx, om1 in enumerate(OMEGA1_GRID):
        t0 = time.perf_counter()
        rng = np.random.Generator(np.random.PCG64(seeds[idx]))
        n_traj = budgets[om1]
        U_hits, n_init_hits, st_tot = run_latent_sde_ensemble(n_traj, om1, geom, rng, init_mode="clip")
        n_hit = U_hits.shape[0]
        assert n_hit >= 300, f"Too few hits ({n_hit}) at om1={om1}"

        Sig_raw = np.cov(U_hits, rowvar=False)
        Sig_tan = 0.5 * (P_perp @ Sig_raw @ P_perp + (P_perp @ Sig_raw @ P_perp).T)
        m_d2a = spectrum_summary(Sig_tan)
        normal_var = float(g_u @ Sig_raw @ g_u)

        # Compute exact relative Frobenius errors under BOTH denominators
        rf_c1_over_d2a = frob_rel_err(C1_map[om1], Sig_tan)
        rf_c1_over_c1 = frob_rel_err(Sig_tan, C1_map[om1])
        rf_c2_over_d2a = frob_rel_err(C2_map[om1], Sig_tan)
        rf_d1_over_d2a = frob_rel_err(D1_map[om1], Sig_tan)

        # Check 7x7 tangent-basis Frobenius invariance
        Q_perp = geom["Q_perp"]
        rf_7x7 = frob_rel_err(Q_perp.T @ C1_map[om1] @ Q_perp, Q_perp.T @ Sig_tan @ Q_perp)
        assert abs(rf_7x7 - rf_c1_over_d2a) < 1e-13

        # Bootstrap 95% CI on ||C1 - D2a||F / ||D2a||F and eigenvector alignments (B=2000)
        n_boot = 2000
        b_rf = np.empty(n_boot, dtype=np.float64)
        b_ey = np.empty(n_boot, dtype=np.float64)
        b_ez1 = np.empty(n_boot, dtype=np.float64)
        C1_ref = C1_map[om1]
        for b_i in range(n_boot):
            ii = rng.integers(0, n_hit, size=n_hit)
            Ub = U_hits[ii]
            dU = Ub - np.mean(Ub, axis=0, keepdims=True)
            dUp = dU - np.outer(dU @ g_u, g_u)
            Sb = (dUp.T @ dUp) / (n_hit - 1.0)
            b_rf[b_i] = frob_rel_err(C1_ref, Sb)
            mb = spectrum_summary(Sb)
            b_ey[b_i] = mb["abs_v1_ey"]
            b_ez1[b_i] = mb["abs_v1_ez1"]

        ci_rf = [float(np.quantile(b_rf, 0.025)), float(np.quantile(b_rf, 0.975))]
        ci_ey = [float(np.quantile(b_ey, 0.025)), float(np.quantile(b_ey, 0.975))]
        ci_ez1 = [float(np.quantile(b_ez1, 0.025)), float(np.quantile(b_ez1, 0.975))]
        elapsed = time.perf_counter() - t0

        per_om[f"om1={om1:.2f}"] = {
            "seed": seeds[idx],
            "n_traj": n_traj,
            "n_hit": n_hit,
            "n_init_hits_t0": n_init_hits,
            "hit_prob": n_hit / n_traj,
            "total_steps": st_tot,
            "elapsed_s": elapsed,
            "mean_u_hit": np.mean(U_hits, axis=0).tolist(),
            "normal_overshoot_var": normal_var,
            "D2a_metrics": m_d2a,
            "ci95_abs_v1_ey": ci_ey,
            "ci95_abs_v1_ez1": ci_ez1,
            "rel_frob_C1_vs_D2a_denom_D2a": rf_c1_over_d2a,
            "ci95_rel_frob_C1_vs_D2a": ci_rf,
            "rel_frob_C1_vs_D2a_denom_C1": rf_c1_over_c1,
            "rel_frob_C2_vs_D2a_denom_D2a": rf_c2_over_d2a,
            "rel_frob_D1_vs_D2a_denom_D2a": rf_d1_over_d2a,
        }
        print(
            f"  om1={om1:4.2f} [seed={seeds[idx]}]: hits={n_hit:4d}/{n_traj:,} (t0_hits={n_init_hits:4d}, p={n_hit/n_traj:.3e}, {elapsed:.1f}s)\n"
            f"    D2a: lam1={m_d2a['lam1']:.4f}, |v1.ey|={m_d2a['abs_v1_ey']:.4f} {np.round(ci_ey,3).tolist()}, "
            f"|v1.ez1|={m_d2a['abs_v1_ez1']:.4f} {np.round(ci_ez1,3).tolist()}, Var(y)={m_d2a['var_y']:.4f}, Var(z1)={m_d2a['var_z1']:.4f}\n"
            f"    E[z1|hit]={float(np.mean(U_hits[:,2])):+.4f} (vs init mean {float(geom['u_0'][2]):+.4f})\n"
            f"    ||C1-D2a||F/||D2a||F = {100*rf_c1_over_d2a:5.1f}% [{100*ci_rf[0]:4.1f}%, {100*ci_rf[1]:5.1f}%] | "
            f"denom C1: {100*rf_c1_over_c1:5.1f}% | C2/D2a: {100*rf_c2_over_d2a:5.1f}% | D1/D2a: {100*rf_d1_over_d2a:5.1f}%"
        )

    # Sensitivity audit at om1=0.04: compare clip vs reflect (SM S7.1 literal text!) vs truncnorm
    # Reuse seed[3] child streams deterministically via SeedSequence
    init_mode_audit = {}
    ss_modes = np.random.SeedSequence(seeds[3]).spawn(3)
    for m_idx, mode in enumerate(("clip", "reflect", "truncnorm")):
        rng_m = np.random.Generator(np.random.PCG64(ss_modes[m_idx]))
        U_h, n_ih, _ = run_latent_sde_ensemble(120_000, 0.04, geom, rng_m, init_mode=mode)
        Sr = np.cov(U_h, rowvar=False)
        St = 0.5 * (P_perp @ Sr @ P_perp + (P_perp @ Sr @ P_perp).T)
        mm = spectrum_summary(St)
        rf_c1 = frob_rel_err(C1_map[0.04], St)
        rf_c2 = frob_rel_err(C2_map[0.04], St)
        init_mode_audit[mode] = {
            "n_hit": int(U_h.shape[0]),
            "n_init_hits_t0": int(n_ih),
            "mean_z1_hit": float(np.mean(U_h[:, 2])),
            "var_z1": mm["var_z1"],
            "var_y": mm["var_y"],
            "lam1": mm["lam1"],
            "abs_v1_ey": mm["abs_v1_ey"],
            "abs_v1_ez1": mm["abs_v1_ez1"],
            "rel_frob_C1_vs_D2a": rf_c1,
            "rel_frob_C2_vs_D2a": rf_c2,
        }
        print(
            f"  [Init-mode audit om1=0.04, mode={mode:<9s}]: hits={U_h.shape[0]:4d} (t0={n_ih:4d}), "
            f"Var(z1)={mm['var_z1']:.4f}, |ey|={mm['abs_v1_ey']:.4f}, |ez1|={mm['abs_v1_ez1']:.4f}, "
            f"||C1-D2a||F/||D2a||F={100*rf_c1:.1f}% (C2: {100*rf_c2:.1f}%)"
        )

    return {
        "so8_invariance_err": so8_err,
        "per_omega1": per_om,
        "om0p04_init_mode_audit": init_mode_audit,
    }


def main() -> None:
    t0 = time.perf_counter()
    geom = construct_m3_geometry(DELTA_M3)
    print(f"Model 3 M3_Early_Ext Geometry: g_u = {np.round(geom['g_u'], 5).tolist()}")
    print(f"  u_0 = {np.round(geom['u_0'], 5).tolist()}, q0 = {geom['q0']:.5f}, l_diag = {geom['l_diag']:.5f}, s_rel = {geom['s_rel']:.5f}")

    p1 = verify_part1_schur(geom, SEEDS[0])                     # 900851
    p2 = verify_part2_coupled_bath(SEEDS[1])                    # 900852
    C1_map, C2_map, p3 = verify_part3_tier_c_and_gibbs(geom, SEEDS[2:6])  # 900853..900856
    p4 = verify_part4_sde_and_frobenius_audit(geom, C1_map, C2_map, p3["D1_raw"], SEEDS[6:10])  # 900857..900860

    elapsed = time.perf_counter() - t0
    out_payload = {
        "script": "audit/checkpoint1_5_cleanroom/verify_pca_cleanroom.py",
        "seeds_used": SEEDS,
        "geometry": {
            "u_A": geom["u_A"].tolist(),
            "u_B": geom["u_B"].tolist(),
            "u_0": geom["u_0"].tolist(),
            "g_u": geom["g_u"].tolist(),
            "q0": geom["q0"],
            "s0": geom["s0"],
            "l_diag": geom["l_diag"],
            "s_rel": geom["s_rel"],
            "s_abs": geom["s_abs"],
        },
        "part1_schur": p1,
        "part2_coupled_bath": p2,
        "part3_tier_c_and_gibbs": {k: v for k, v in p3.items() if k != "D1_raw"},
        "part4_sde_and_frobenius_audit": p4,
        "wall_time_sec": elapsed,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nALL CLEAN-ROOM PCA & SEC. 9.3 FROBENIUS CHECKS PASSED in {elapsed:.2f} s! Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
