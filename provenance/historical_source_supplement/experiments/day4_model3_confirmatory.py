"""DAY 4 Task D01: d=8 Broken-Symmetry Non-Equilibrium Coupled Model 3 Confirmatory Experiments."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np

from erebus.algorithms import (
    Model3Adapter,
    SamplingResult,
    run_ams,
    run_css_oracle,
    run_direct_mc,
    run_fixed_level_splitting,
    run_iows,
    run_revo_we,
    run_weighted_ensemble,
)
from erebus.diagnostics.prd import clopper_pearson_ci, wilson_ci
from erebus.models.model3_highdim_noneq import (
    Model3Config,
    compute_model3_2d_commitment_profile,
    find_model3_minima,
    simulate_model3_dmc,
    solve_model3_2d_pde,
)
from erebus.utils.logging_manifest import ExperimentTracker

CONDITIONS: list[dict[str, Any]] = [
    {"cond_id": "M3_Early_Mod", "cond_idx": 0, "x_bif": -0.85, "D": 0.059, "delta": 0.20, "regime": "early_moderate"},
    {"cond_id": "M3_Early_Ext", "cond_idx": 1, "x_bif": -0.85, "D": 0.055, "delta": 0.30, "regime": "early_extreme"},
    {"cond_id": "M3_Late_Mod",  "cond_idx": 2, "x_bif": -0.12, "D": 0.069, "delta": 0.38, "regime": "late_moderate"},
    {"cond_id": "M3_Late_Ext",  "cond_idx": 3, "x_bif": -0.12, "D": 0.066, "delta": 0.76, "regime": "late_extreme"},
]

METHOD_ORDER = [
    "DMC",
    "FLS_surr",
    "CGS_surr",
    "AMS_surr",
    "WE1D_surr",
    "REVO_WE",
    "IOWS_surr",
    "CSS_Oracle",
]

WE_EDGES = np.array(
    [0.0, 0.01, 0.03, 0.05, 0.08, 0.13, 0.20, 0.30, 0.45, 0.65, 0.85, 1.0],
    dtype=np.float64,
)

N_AMS = 160
R_CONFIRMATORY = 80
DMC_GT_CHUNKS = 4
DMC_GT_PER_CHUNK = 1_000_000  # 4,000,000 total per condition
CSS_GT_REPS = 60
CSS_GT_M_INIT = 1024


def make_levels(q0: float) -> list[float]:
    lo = min(0.25, max(q0 * 1.35, 1e-3))
    interior = list(np.geomspace(lo, 0.35, 6))
    return sorted({float(v) for v in interior + [0.55, 0.80] if v > q0 + 1e-12 and v < 1.0}) + [1.0]


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(path)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def compute_2d_limit_profiles(raw_dir: Path) -> dict[str, Any]:
    ckpt = raw_dir / "2d_limit_pde.json"
    if ckpt.exists():
        print("[Stage 1] Loaded 2D-limit PDE checkpoint.", flush=True)
        return _load_json(ckpt)

    print("[Stage 1] Solving 2D-limit (gamma_bath=0, eta=0.08) 601x601 Central FD PDEs...", flush=True)
    out: dict[str, Any] = {}
    for cond in CONDITIONS:
        cid = cond["cond_id"]
        pde = solve_model3_2d_pde(
            D=cond["D"], delta=cond["delta"], x_bif=cond["x_bif"], eta=0.08, nx=601, ny=601
        )
        prof = compute_model3_2d_commitment_profile(pde, n_levels=24)
        out[cid] = {
            "D": cond["D"],
            "delta": cond["delta"],
            "x_bif": cond["x_bif"],
            "eta": 0.08,
            "grid": "601x601_central",
            "p_2d": float(prof.p),
            "w_plus_2d": float(prof.w_plus),
            "q_on_sigma_min": float(pde.q_on_sigma_min),
            "q_on_sigma_max": float(pde.q_on_sigma_max),
            "lambda_plus_eff": float(prof.lambda_plus_eff),
            "abs_ln_p": float(prof.abs_ln_p),
            "lambda_over_abs_ln_p": float(prof.lambda_plus_eff / prof.abs_ln_p),
            "levels": [float(v) for v in prof.levels],
            "phi_plus": [float(v) for v in prof.phi_plus],
            "mean_chi_plus": [float(v) for v in prof.mean_chi_plus],
            "conservation_err_linf": float(pde.conservation_err_linf),
            "peclet_max": float(pde.peclet_max),
        }
        print(
            f"  {cid:13s}: p_2d={prof.p:.4e}, w+_2d={prof.w_plus:.4f}, "
            f"q*(0,y) in [{pde.q_on_sigma_min:.4f}, {pde.q_on_sigma_max:.4f}], "
            f"Lambda+^eff={prof.lambda_plus_eff:.4f} (ratio={prof.lambda_plus_eff/prof.abs_ln_p:.4f})",
            flush=True,
        )
    _save_json(ckpt, out)
    return out


def compute_8d_ground_truth(cond: dict[str, Any], raw_dir: Path) -> dict[str, Any]:
    cid = cond["cond_id"]
    cidx = cond["cond_idx"]
    ckpt = raw_dir / f"ground_truth_{cid}.json"
    if ckpt.exists():
        gt = _load_json(ckpt)
        if gt.get("dmc_n_traj") == DMC_GT_CHUNKS * DMC_GT_PER_CHUNK and gt.get("css_reps") == CSS_GT_REPS:
            print(f"[Stage 2] Loaded 8D ground truth checkpoint for {cid}.", flush=True)
            return gt

    print(f"[Stage 2] Computing 8D PDE-free ground truth for {cid}...", flush=True)
    cfg = Model3Config(
        D=cond["D"], delta=cond["delta"], x_bif=cond["x_bif"],
        gamma_bath=0.25, eta=0.08, dt=5e-4, beta_surr=5.0,
    )
    mins = find_model3_minima(cfg)

    # Part A: Large-N Numba FP64 DMC (4,000,000 traj in 4 chunks, exploratory seeds 1820..1859)
    n_tot = 0
    n_hit_A = 0
    n_hit_B = 0
    n_hit_B_plus = 0
    n_hit_B_minus = 0
    n_hit_B_plus_last = 0
    n_hit_B_minus_last = 0
    n_flip = 0
    n_trunc = 0
    dmc_steps = 0
    dmc_fe = 0
    t0 = time.perf_counter()
    for chunk in range(DMC_GT_CHUNKS):
        seed_c = 1820 + 10 * cidx + chunk
        res_d = simulate_model3_dmc(
            cfg, n_traj=DMC_GT_PER_CHUNK, max_steps=1_000_000, batch_size=250_000,
            seed=seed_c, seed_tier="exploratory",
        )
        n_tot += res_d.n_traj
        n_hit_A += res_d.n_hit_A
        n_hit_B += res_d.n_hit_B
        n_hit_B_plus += res_d.n_hit_B_plus
        n_hit_B_minus += res_d.n_hit_B_minus
        n_hit_B_plus_last += res_d.n_hit_B_plus_last
        n_hit_B_minus_last += res_d.n_hit_B_minus_last
        n_flip += int(round(res_d.channel_flip_fraction * res_d.n_hit_B))
        n_trunc += res_d.n_truncated
        dmc_steps += res_d.total_sde_steps
        dmc_fe += res_d.total_force_evals
    dmc_wall = time.perf_counter() - t0

    p_dmc = n_hit_B / n_tot
    pp_dmc = n_hit_B_plus / n_tot
    pm_dmc = n_hit_B_minus / n_tot
    wp_dmc = n_hit_B_plus / n_hit_B if n_hit_B > 0 else float("nan")
    wp_last_dmc = n_hit_B_plus_last / n_hit_B if n_hit_B > 0 else float("nan")
    flip_frac_dmc = n_flip / n_hit_B if n_hit_B > 0 else 0.0

    p_dmc_ci = list(wilson_ci(n_hit_B, n_tot))
    wp_dmc_ci = list(wilson_ci(n_hit_B_plus, n_hit_B)) if n_hit_B > 0 else [0.0, 1.0]

    # Part B: High-budget pooled CSS_Oracle (R=60, m_init=1024, exploratory seeds 1900..1959)
    ad = Model3Adapter(cfg)
    q0 = ad.eval_score_scalar(ad.X_0)
    lvls = make_levels(q0)
    css_p, css_pp, css_pm, css_pp_last = [], [], [], []
    css_steps = 0
    css_fe = 0
    t1 = time.perf_counter()
    for r in range(CSS_GT_REPS):
        seed_r = 1900 + r
        rng_r = np.random.default_rng(np.random.SeedSequence([seed_r, 1800 + cidx]))
        res_c = run_css_oracle(
            ad, lvls, m_init=CSS_GT_M_INIT, rng=rng_r, seed=seed_r, seed_tier="exploratory"
        )
        css_p.append(res_c.p_hat)
        css_pp.append(float(res_c.p_channels_hat[1]))
        css_pm.append(float(res_c.p_channels_hat[0]))
        css_pp_last.append(float(res_c.p_channels_last_hat[1]))
        css_steps += res_c.total_steps
        css_fe += res_c.total_force_evals
    css_wall = time.perf_counter() - t1

    css_p_arr = np.asarray(css_p, dtype=np.float64)
    css_pp_arr = np.asarray(css_pp, dtype=np.float64)
    css_pm_arr = np.asarray(css_pm, dtype=np.float64)
    css_pp_last_arr = np.asarray(css_pp_last, dtype=np.float64)

    p_css = float(np.mean(css_p_arr))
    p_css_se = float(np.std(css_p_arr, ddof=1) / np.sqrt(CSS_GT_REPS))
    pp_css = float(np.mean(css_pp_arr))
    pp_css_se = float(np.std(css_pp_arr, ddof=1) / np.sqrt(CSS_GT_REPS))
    pm_css = float(np.mean(css_pm_arr))
    pm_css_se = float(np.std(css_pm_arr, ddof=1) / np.sqrt(CSS_GT_REPS))
    pp_last_css = float(np.mean(css_pp_last_arr))
    wp_css = pp_css / p_css
    wp_last_css = pp_last_css / p_css
    # Delta-method SE for ratio w_+ = E[p_+]/E[p]
    cov_mat = np.cov(css_pp_arr, css_p_arr, ddof=1) / CSS_GT_REPS
    wp_css_se = float(
        np.sqrt(
            max(
                0.0,
                cov_mat[0, 0] / (p_css**2)
                + (pp_css**2) * cov_mat[1, 1] / (p_css**4)
                - 2.0 * pp_css * cov_mat[0, 1] / (p_css**3),
            )
        )
    )

    # Inverse-variance pooled (DMC + CSS_Oracle) reference for p, p_+, p_-, w_+
    p_dmc_var = p_dmc * (1.0 - p_dmc) / n_tot
    p_css_var = p_css_se**2
    w1_p = 1.0 / max(p_dmc_var, 1e-30)
    w2_p = 1.0 / max(p_css_var, 1e-30)
    p_pool = (w1_p * p_dmc + w2_p * p_css) / (w1_p + w2_p)

    pp_dmc_var = pp_dmc * (1.0 - pp_dmc) / n_tot
    pp_css_var = pp_css_se**2
    w1_pp = 1.0 / max(pp_dmc_var, 1e-30)
    w2_pp = 1.0 / max(pp_css_var, 1e-30)
    pp_pool = (w1_pp * pp_dmc + w2_pp * pp_css) / (w1_pp + w2_pp)

    pm_dmc_var = pm_dmc * (1.0 - pm_dmc) / n_tot
    pm_css_var = pm_css_se**2
    w1_pm = 1.0 / max(pm_dmc_var, 1e-30)
    w2_pm = 1.0 / max(pm_css_var, 1e-30)
    pm_pool = (w1_pm * pm_dmc + w2_pm * pm_css) / (w1_pm + w2_pm)

    wp_dmc_var = wp_dmc * (1.0 - wp_dmc) / max(n_hit_B, 1)
    wp_css_var = wp_css_se**2
    w1_wp = 1.0 / max(wp_dmc_var, 1e-30)
    w2_wp = 1.0 / max(wp_css_var, 1e-30)
    wp_pool = (w1_wp * wp_dmc + w2_wp * wp_css) / (w1_wp + w2_wp)

    # Check z-score consistency between DMC and high-budget CSS_Oracle
    z_p = (p_dmc - p_css) / np.sqrt(p_dmc_var + p_css_var)
    z_wp = (wp_dmc - wp_css) / np.sqrt(wp_dmc_var + wp_css_var)

    gt = {
        "cond_id": cid,
        "minima": {
            "u_A": [float(v) for v in mins.u_A],
            "u_B": [float(v) for v in mins.u_B],
            "u_0": [float(v) for v in mins.u_0],
            "grad_norm_A": float(mins.grad_norm_A),
            "grad_norm_B": float(mins.grad_norm_B),
            "min_hess_eig_A": float(mins.min_hess_eig_A),
            "min_hess_eig_B": float(mins.min_hess_eig_B),
        },
        "dmc_n_traj": n_tot,
        "dmc_n_hit_B": n_hit_B,
        "dmc_n_hit_B_plus": n_hit_B_plus,
        "dmc_n_hit_B_minus": n_hit_B_minus,
        "dmc_n_hit_B_plus_last": n_hit_B_plus_last,
        "dmc_n_truncated": n_trunc,
        "dmc_p": p_dmc,
        "dmc_p_se": float(np.sqrt(p_dmc_var)),
        "dmc_p_ci95_wilson": p_dmc_ci,
        "dmc_w_plus": wp_dmc,
        "dmc_w_plus_se": float(np.sqrt(wp_dmc_var)),
        "dmc_w_plus_ci95_wilson": wp_dmc_ci,
        "dmc_w_plus_last": wp_last_dmc,
        "dmc_channel_flip_fraction": flip_frac_dmc,
        "dmc_steps": dmc_steps,
        "dmc_force_evals": dmc_fe,
        "dmc_wall_s": dmc_wall,
        "css_reps": CSS_GT_REPS,
        "css_m_init": CSS_GT_M_INIT,
        "css_p": p_css,
        "css_p_se": p_css_se,
        "css_p_ci95": [p_css - 1.96 * p_css_se, p_css + 1.96 * p_css_se],
        "css_w_plus": wp_css,
        "css_w_plus_se": wp_css_se,
        "css_w_plus_ci95": [wp_css - 1.96 * wp_css_se, wp_css + 1.96 * wp_css_se],
        "css_w_plus_last": wp_last_css,
        "css_steps": css_steps,
        "css_force_evals": css_fe,
        "css_wall_s": css_wall,
        "z_diff_dmc_vs_css_p": float(z_p),
        "z_diff_dmc_vs_css_w_plus": float(z_wp),
        "p_true": float(p_pool),
        "p_plus_true": float(pp_pool),
        "p_minus_true": float(pm_pool),
        "w_plus_true": float(wp_pool),
        "w_plus_last_true": float(wp_last_css),
    }
    _save_json(ckpt, gt)
    print(
        f"  {cid}: DMC p={p_dmc:.4e}+/-{np.sqrt(p_dmc_var):.1e}, w+={wp_dmc:.4f} (flip={flip_frac_dmc:.3f}) | "
        f"CSS p={p_css:.4e}+/-{p_css_se:.1e}, w+={wp_css:.4f} | z_p={z_p:+.2f}, z_w={z_wp:+.2f}",
        flush=True,
    )
    return gt


def _calibrate_iters(fn_eval, c_target: float, init_iters: int = 400) -> int:
    c1 = fn_eval(init_iters)
    it2 = max(init_iters + 50, int(round(init_iters * min(4.0, max(1.5, c_target / max(c1, 1.0))))))
    c2 = fn_eval(it2)
    slope = max((c2 - c1) / max(it2 - init_iters, 1), 1.0)
    it_est = max(50, int(round(init_iters + (c_target - c1) / slope)))
    c3 = fn_eval(it_est)
    if abs(c3 - c_target) / c_target > 0.05 and abs(it_est - init_iters) > 10:
        slope2 = max((c3 - c1) / (it_est - init_iters), 1.0)
        it_est = max(50, int(round(it_est + (c_target - c3) / slope2)))
    return it_est


def calibrate_condition(cond: dict[str, Any], raw_dir: Path) -> dict[str, Any]:
    cid = cond["cond_id"]
    ckpt = raw_dir / f"calibration_{cid}.json"
    if ckpt.exists():
        print(f"[Stage 3] Loaded calibration checkpoint for {cid}.", flush=True)
        return _load_json(ckpt)

    print(f"[Stage 3] Calibrating 8 methods for {cid} on exploratory pilot seeds 1960..1979...", flush=True)
    cfg = Model3Config(
        D=cond["D"], delta=cond["delta"], x_bif=cond["x_bif"],
        gamma_bath=0.25, eta=0.08, dt=5e-4, beta_surr=5.0,
    )
    ad = Model3Adapter(cfg)
    q0 = ad.eval_score_scalar(ad.X_0)
    lvls = make_levels(q0)
    pilot_seeds = list(range(1960, 1980))

    c_target = float(
        np.mean([run_ams(ad, m_init=N_AMS, k_kill=1, seed=s, seed_tier="exploratory").total_force_evals for s in pilot_seeds])
    )

    def _fit_linear_m(run_fn, guess_m: int, min_m: int = 16) -> int:
        c_g = float(np.mean([run_fn(guess_m, s).total_force_evals for s in pilot_seeds]))
        m1 = max(min_m, int(round(guess_m * c_target / max(c_g, 1.0))))
        c_1 = float(np.mean([run_fn(m1, s).total_force_evals for s in pilot_seeds]))
        if abs(c_1 - c_target) / c_target > 0.08:
            m1 = max(min_m, int(round(m1 * c_target / max(c_1, 1.0))))
        return m1

    dmc_per_w = float(
        np.mean([run_direct_mc(ad, m_init=200, seed=s, seed_tier="exploratory").total_force_evals / 200.0 for s in pilot_seeds])
    )
    m_dmc = max(100, int(round(c_target / dmc_per_w)))
    m_fls = _fit_linear_m(lambda m, s: run_fixed_level_splitting(ad, lvls, m_init=m, mode="fixed_n", seed=s, seed_tier="exploratory"), 240, min_m=32)
    m_cgs = _fit_linear_m(lambda m, s: run_fixed_level_splitting(ad, lvls, m_init=m, mode="galton_watson", k_split=2, seed=s, seed_tier="exploratory"), 2500, min_m=64)
    m_iows = _fit_linear_m(lambda m, s: run_iows(ad, lvls, m_init=m, seed=s, seed_tier="exploratory"), 240, min_m=32)
    m_css = _fit_linear_m(lambda m, s: run_css_oracle(ad, lvls, m_init=m, seed=s, seed_tier="exploratory"), 250, min_m=32)

    it_we = _calibrate_iters(
        lambda it: float(np.mean([
            run_weighted_ensemble(ad, m_init=24, bin_edges=WE_EDGES, n_per_bin=12, tau_steps=25, max_iters=it, w_min=1e-15, seed=s, seed_tier="exploratory").total_force_evals
            for s in pilot_seeds[:8]
        ])),
        c_target,
        init_iters=400,
    )
    it_revo = _calibrate_iters(
        lambda it: float(np.mean([
            run_revo_we(ad, m_init=96, target_n=128, tau_steps=25, max_iters=it, w_min=1e-15, w_max=0.06, max_swaps=2, seed=s, seed_tier="exploratory").total_force_evals
            for s in pilot_seeds[:8]
        ])),
        c_target,
        init_iters=400,
    )

    calib = {
        "cond_id": cid,
        "q0_surr": float(q0),
        "levels": lvls,
        "we_edges": WE_EDGES.tolist(),
        "pilot_seeds": pilot_seeds,
        "C_budget_pilot": c_target,
        "params": {
            "DMC": {"m_init": m_dmc},
            "FLS_surr": {"m_init": m_fls},
            "CGS_surr": {"m_init": m_cgs, "k_split": 2},
            "AMS_surr": {"m_init": N_AMS, "k_kill": 1},
            "WE1D_surr": {"m_init": 24, "n_per_bin": 12, "tau_steps": 25, "max_iters": it_we, "w_min": 1e-15},
            "REVO_WE": {"m_init": 96, "target_n": 128, "tau_steps": 25, "max_iters": it_revo, "w_min": 1e-15, "w_max": 0.06, "max_swaps": 2},
            "IOWS_surr": {"m_init": m_iows},
            "CSS_Oracle": {"m_init": m_css},
        },
    }
    _save_json(ckpt, calib)
    print(f"  {cid}: target={c_target:,.0f}, params={calib['params']}", flush=True)
    return calib


def _record_from_result(seed: int, res: SamplingResult) -> dict[str, Any]:
    p_hat = float(res.p_hat)
    pp = float(res.p_channels_hat[1])
    pp_last = float(res.p_channels_last_hat[1])
    return {
        "seed": int(seed),
        "algorithm": res.algorithm,
        "is_oracle": bool(res.is_oracle),
        "p_hat": p_hat,
        "p_minus_hat": float(res.p_channels_hat[0]),
        "p_plus_hat": pp,
        "w_plus_hat": float(res.w_channels_hat[1]),
        "p_minus_last_hat": float(res.p_channels_last_hat[0]),
        "p_plus_last_hat": pp_last,
        "w_plus_last_hat": float(res.w_channels_last_hat[1]),
        "m_init": int(res.m_init),
        "m_surv": int(res.m_surv),
        "m_eff": float(res.m_eff),
        "w_blind_95": float(res.w_blind_95),
        "n_reactive_paths": int(res.n_reactive_paths),
        "total_steps": int(res.total_steps),
        "total_force_evals": int(res.total_force_evals),
        "wall_time_s": float(res.wall_time_s),
    }


def _summarize_method(
    reps: list[dict[str, Any]],
    gt: dict[str, Any],
    c_budget: float,
) -> dict[str, Any]:
    n = len(reps)
    p_true = float(gt["p_true"])
    pp_true = float(gt["p_plus_true"])
    pm_true = float(gt["p_minus_true"])
    wp_true = float(gt["w_plus_true"])

    p_arr = np.array([r["p_hat"] for r in reps], dtype=np.float64)
    pp_arr = np.array([r["p_plus_hat"] for r in reps], dtype=np.float64)
    pm_arr = np.array([r["p_minus_hat"] for r in reps], dtype=np.float64)
    wp_arr = np.array([r["w_plus_hat"] for r in reps], dtype=np.float64)
    wp_last_arr = np.array([r["w_plus_last_hat"] for r in reps], dtype=np.float64)
    fe_arr = np.array([r["total_force_evals"] for r in reps], dtype=np.float64)
    ms_arr = np.array([r["m_surv"] for r in reps], dtype=np.float64)
    me_arr = np.array([r["m_eff"] for r in reps], dtype=np.float64)
    wb_arr = np.array([r["w_blind_95"] for r in reps], dtype=np.float64)
    wt_arr = np.array([r["wall_time_s"] for r in reps], dtype=np.float64)

    miss_p_mask = pp_arr == 0.0
    miss_m_mask = pm_arr == 0.0
    miss_p_cnt = int(np.sum(miss_p_mask))
    miss_m_cnt = int(np.sum(miss_m_mask))

    valid_w = p_arr > 0.0
    tv_cond = float(np.mean(np.abs(wp_arr[valid_w] - wp_true))) if np.any(valid_w) else float("nan")
    wp_cond = float(np.mean(wp_arr[valid_w])) if np.any(valid_w) else float("nan")
    wp_last_cond = float(np.mean(wp_last_arr[valid_w])) if np.any(valid_w) else float("nan")

    # Unconditional w_+ RMSE on all runs where p>0 (plus pooled ratio estimator sum(p_+)/sum(p))
    p_mean = float(np.mean(p_arr))
    pp_mean = float(np.mean(pp_arr))
    wp_ratio_pooled = pp_mean / p_mean if p_mean > 0.0 else float("nan")

    prd_viol_cnt = int(np.sum((wp_true >= wb_arr) & miss_p_mask))
    mean_fe = float(np.mean(fe_arr))
    p_se = float(np.std(p_arr, ddof=1) / np.sqrt(n)) if n > 1 else 0.0

    return {
        "n_reps": n,
        "is_oracle": bool(reps[0]["is_oracle"]),
        "m_init": int(reps[0]["m_init"]),
        "mean_force_evals": mean_fe,
        "rel_budget_diff": (mean_fe - c_budget) / c_budget if c_budget > 0 else 0.0,
        "mean_wall_time_s": float(np.mean(wt_arr)),
        "p_mean": p_mean,
        "p_se": p_se,
        "rel_bias_p": (p_mean - p_true) / p_true,
        "rel_rmse_p": float(np.sqrt(np.mean((p_arr - p_true) ** 2)) / p_true),
        "p_plus_mean": pp_mean,
        "p_plus_rel_rmse": float(np.sqrt(np.mean((pp_arr - pp_true) ** 2)) / pp_true),
        "p_minus_mean": float(np.mean(pm_arr)),
        "p_minus_rel_rmse": float(np.sqrt(np.mean((pm_arr - pm_true) ** 2)) / pm_true),
        "w_plus_cond_mean": wp_cond,
        "w_plus_last_cond_mean": wp_last_cond,
        "w_plus_ratio_pooled": wp_ratio_pooled,
        "tv_cond_mean": tv_cond,
        "n_positive_p": int(np.sum(valid_w)),
        "miss_plus_count": miss_p_cnt,
        "miss_plus_freq": miss_p_cnt / n,
        "miss_plus_ci95_cp": list(clopper_pearson_ci(miss_p_cnt, n, alpha=0.05)),
        "miss_minus_count": miss_m_cnt,
        "miss_minus_freq": miss_m_cnt / n,
        "miss_minus_ci95_cp": list(clopper_pearson_ci(miss_m_cnt, n, alpha=0.05)),
        "m_surv_mean": float(np.mean(ms_arr)),
        "m_eff_mean": float(np.mean(me_arr)),
        "w_blind_95_mean": float(np.mean(wb_arr)),
        "prd_violation_count": prd_viol_cnt,
        "prd_violation_rate": prd_viol_cnt / n,
    }


def main() -> None:
    raw_dir = REPO_ROOT / "data" / "raw" / "day4_model3"
    out_summary = REPO_ROOT / "data" / "processed" / "day4_model3_results.json"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_summary.parent.mkdir(parents=True, exist_ok=True)

    # Disjoint frozen confirmatory_model3 seeds in 30000..30999 (stride 100)
    cond_seeds = {
        c["cond_id"]: [30000 + 100 * c["cond_idx"] + r for r in range(R_CONFIRMATORY)]
        for c in CONDITIONS
    }
    all_conf_seeds = [s for cid in cond_seeds for s in cond_seeds[cid]]

    # Stage 1 & Stage 2 & Stage 3 (exploratory seeds 1820..1979)
    pde_2d_profiles = compute_2d_limit_profiles(raw_dir)
    ground_truths: dict[str, Any] = {}
    calibrations: dict[str, Any] = {}
    for cond in CONDITIONS:
        cid = cond["cond_id"]
        ground_truths[cid] = compute_8d_ground_truth(cond, raw_dir)
        calibrations[cid] = calibrate_condition(cond, raw_dir)

    # Stage 4: Confirmatory benchmark under ExperimentTracker
    tracker_cfg = {
        "dimension": 8,
        "gamma_bath": 0.25,
        "eta": 0.08,
        "dt": 5e-4,
        "alpha_asym": 0.15,
        "kappa_neck": 2.0,
        "beta_surr": 5.0,
        "N_ams": N_AMS,
        "R_confirmatory": R_CONFIRMATORY,
        "conditions": [
            c | {"seed_start": cond_seeds[c["cond_id"]][0], "seed_end": cond_seeds[c["cond_id"]][-1]}
            for c in CONDITIONS
        ],
        "methods": METHOD_ORDER,
    }

    all_condition_summaries: dict[str, Any] = {}
    with ExperimentTracker(
        experiment_name="day4_d01_model3_8d_confirmatory",
        config=tracker_cfg,
        seed=all_conf_seeds,
        seed_tier="confirmatory",
        raw_data_paths=[raw_dir],
        processed_data_paths=[out_summary],
        notes="Model 3 d=8 rotated broken-symmetry non-equilibrium Langevin confirmatory benchmark (R=80, 4 conditions).",
    ) as tracker:
        for cond in CONDITIONS:
            cid = cond["cond_id"]
            seeds = cond_seeds[cid]
            gt = ground_truths[cid]
            calib = calibrations[cid]
            lvls = calib["levels"]
            pr = calib["params"]

            cfg = Model3Config(
                D=cond["D"], delta=cond["delta"], x_bif=cond["x_bif"],
                gamma_bath=0.25, eta=0.08, dt=5e-4, beta_surr=5.0,
            )
            ad = Model3Adapter(cfg)

            # Account exploratory Stage 2 GT compute in manifest notes/extra, confirmatory steps in tracker
            method_runners = {
                "DMC": lambda s: run_direct_mc(ad, m_init=pr["DMC"]["m_init"], seed=s, seed_tier="confirmatory"),
                "FLS_surr": lambda s: run_fixed_level_splitting(ad, lvls, m_init=pr["FLS_surr"]["m_init"], mode="fixed_n", seed=s, seed_tier="confirmatory"),
                "CGS_surr": lambda s: run_fixed_level_splitting(ad, lvls, m_init=pr["CGS_surr"]["m_init"], mode="galton_watson", k_split=2, seed=s, seed_tier="confirmatory"),
                "AMS_surr": lambda s: run_ams(ad, m_init=pr["AMS_surr"]["m_init"], k_kill=1, seed=s, seed_tier="confirmatory"),
                "WE1D_surr": lambda s: run_weighted_ensemble(
                    ad, m_init=pr["WE1D_surr"]["m_init"], bin_edges=WE_EDGES,
                    n_per_bin=pr["WE1D_surr"]["n_per_bin"], tau_steps=pr["WE1D_surr"]["tau_steps"],
                    max_iters=pr["WE1D_surr"]["max_iters"], w_min=1e-15, seed=s, seed_tier="confirmatory",
                ),
                "REVO_WE": lambda s: run_revo_we(
                    ad, m_init=pr["REVO_WE"]["m_init"], target_n=pr["REVO_WE"]["target_n"],
                    tau_steps=pr["REVO_WE"]["tau_steps"], max_iters=pr["REVO_WE"]["max_iters"],
                    w_min=1e-15, w_max=pr["REVO_WE"]["w_max"], max_swaps=2, seed=s, seed_tier="confirmatory",
                ),
                "IOWS_surr": lambda s: run_iows(ad, lvls, m_init=pr["IOWS_surr"]["m_init"], seed=s, seed_tier="confirmatory"),
                "CSS_Oracle": lambda s: run_css_oracle(ad, lvls, m_init=pr["CSS_Oracle"]["m_init"], seed=s, seed_tier="confirmatory"),
            }

            print(f"\n[Stage 4] Running confirmatory R={R_CONFIRMATORY} for {cid} (seeds {seeds[0]}..{seeds[-1]})...", flush=True)
            cond_reps: dict[str, list[dict[str, Any]]] = {}
            for mname in METHOD_ORDER:
                m_ckpt = raw_dir / f"{cid}_{mname}.json"
                if m_ckpt.exists():
                    loaded = _load_json(m_ckpt)
                    if len(loaded) == R_CONFIRMATORY:
                        cond_reps[mname] = loaded
                        for rec in loaded:
                            tracker.add_compute(rec["total_steps"], rec["total_force_evals"])
                        print(f"  {mname:11s}: loaded {R_CONFIRMATORY} checkpointed reps.", flush=True)
                        continue
                reps: list[dict[str, Any]] = []
                t_m0 = time.perf_counter()
                for s in seeds:
                    res = method_runners[mname](s)
                    rec = _record_from_result(s, res)
                    reps.append(rec)
                    tracker.add_compute(rec["total_steps"], rec["total_force_evals"])
                _save_json(m_ckpt, reps)
                cond_reps[mname] = reps
                t_m1 = time.perf_counter()
                print(f"  {mname:11s}: done {R_CONFIRMATORY} reps in {t_m1 - t_m0:.1f}s.", flush=True)

            c_budget_actual = float(np.mean([r["total_force_evals"] for r in cond_reps["AMS_surr"]]))
            methods_summary = {
                mname: _summarize_method(cond_reps[mname], gt, c_budget_actual)
                for mname in METHOD_ORDER
            }
            all_condition_summaries[cid] = {
                "condition": cond | {"seed_start": seeds[0], "seed_end": seeds[-1]},
                "ground_truth_8d": gt,
                "pde_2d_limit": pde_2d_profiles[cid],
                "calibration": calib,
                "C_budget_actual_AMS": c_budget_actual,
                "methods": methods_summary,
            }

            # Print summary table for this condition
            print(f"--- Summary {cid} (p_true={gt['p_true']:.4e}, w+_true={gt['w_plus_true']:.4f}, C_AMS={c_budget_actual:,.0f}) ---", flush=True)
            for mname in METHOD_ORDER:
                ms = methods_summary[mname]
                print(
                    f"  {mname:11s} | bud={ms['rel_budget_diff']*100:+5.1f}% | "
                    f"relRMSE_p={ms['rel_rmse_p']:.3f} | w+={ms['w_plus_cond_mean']:.4f} | "
                    f"TV={ms['tv_cond_mean']:.4f} | miss+={ms['miss_plus_freq']*100:5.1f}% | "
                    f"m_eff={ms['m_eff_mean']:5.1f} | prd_viol={ms['prd_violation_rate']*100:5.1f}%"
                )

        summary_doc = {
            "experiment": "day4_d01_model3_8d_confirmatory",
            "R_confirmatory": R_CONFIRMATORY,
            "N_ams": N_AMS,
            "conditions_order": [c["cond_id"] for c in CONDITIONS],
            "methods_order": METHOD_ORDER,
            "results": all_condition_summaries,
        }
        _save_json(out_summary, summary_doc)
        tracker.extra_metrics = {
            "n_conditions": len(CONDITIONS),
            "n_methods": len(METHOD_ORDER),
            "total_confirmatory_runs": len(CONDITIONS) * len(METHOD_ORDER) * R_CONFIRMATORY,
        }
    print(f"\nSaved full Model 3 results to {out_summary}", flush=True)


if __name__ == "__main__":
    main()
