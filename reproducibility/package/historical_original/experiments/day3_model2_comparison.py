"""DAY 3 Task C02: Model 2 multi-algorithm confirmatory comparison across Sweeps 1-3."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from erebus.algorithms import (
    Model2Adapter,
    SamplingResult,
    run_ams,
    run_css_oracle,
    run_direct_mc,
    run_fixed_level_splitting,
    run_iows,
    run_revo_we,
    run_weighted_ensemble,
)
from erebus.diagnostics.prd import clopper_pearson_ci
from erebus.models.model2_langevin2d import Model2PDEResult, find_critical_points
from erebus.utils.logging_manifest import ExperimentTracker


def _pair_key(D: float, delta: float) -> str:
    return f"D{D:.3f}_d{delta:.3f}".replace(".", "p")


def _load_pde_proxy(npz: Any, D: float, delta: float) -> Model2PDEResult:
    pkey = _pair_key(D, delta)
    x = npz["x_801"]
    y = npz["y_801"]
    q_star = npz[f"{pkey}_801_q_star"]
    p_plus = npz[f"{pkey}_801_p_plus"]
    p_minus = npz[f"{pkey}_801_p_minus"]
    ix0 = int(np.argmin(np.abs(x)))
    iy0 = int(np.argmin(np.abs(y)))
    cp = find_critical_points(delta)
    return Model2PDEResult(
        x=x,
        y=y,
        D=D,
        delta=delta,
        r_A=0.2,
        r_B=0.2,
        min_A=cp.min_A.coords,
        min_B=cp.min_B.coords,
        q_star=q_star,
        p_plus=p_plus,
        p_minus=p_minus,
        mask_A=np.zeros((1, 1), dtype=bool),
        mask_B=np.zeros((1, 1), dtype=bool),
        ix_zero=ix0,
        iy_zero=iy0,
        peclet_hx=0.0,
        peclet_hy=0.0,
        peclet_max=0.0,
        scheme="central",
        residual_q_linf=0.0,
        residual_p_plus_linf=0.0,
        residual_p_minus_linf=0.0,
        conservation_err_linf=0.0,
        _q_interp=RegularGridInterpolator(
            (x, y), q_star, method="linear", bounds_error=False, fill_value=None
        ),
        _p_plus_interp=RegularGridInterpolator(
            (x[: ix0 + 1], y), p_plus, method="linear", bounds_error=False, fill_value=None
        ),
        _p_minus_interp=RegularGridInterpolator(
            (x[: ix0 + 1], y), p_minus, method="linear", bounds_error=False, fill_value=None
        ),
    )


def _make_q_levels(p_start: float) -> list[float]:
    lvls: list[float] = []
    cur = max(p_start, 1e-7) * 2.0
    while cur < 0.85:
        lvls.append(float(cur))
        cur *= 2.0
    lvls.append(1.0)
    return lvls


def _calibrate_methods_exploratory(
    D: float,
    delta: float,
    N_ams: int,
    pde: Model2PDEResult,
    pilot_seeds: list[int],
) -> dict[str, Any]:
    """Calibrate per-method walker counts using exploratory seeds ONLY (1700..1704)."""
    x0 = (-0.55, -float(delta))
    p0 = float(pde.eval_point(*x0)["p"])
    ad_q = Model2Adapter(x0=x0, D=D, delta=delta, dt=5e-4, score_type="exact_committor", pde_sol=pde)
    ad_x = Model2Adapter(x0=x0, D=D, delta=delta, dt=5e-4, score_type="geometric")
    ad_qt = Model2Adapter(
        x0=x0, D=D, delta=delta, dt=5e-4,
        score_type="perturbed_committor", pde_sol=pde, eps_bias=0.35, eps_quad=0.25,
    )

    lvls_q = _make_q_levels(p0)
    p0_qt = float(ad_qt.eval_score_scalar(*x0))
    lvls_qt = _make_q_levels(max(p0_qt, 1e-6))
    lvls_x = [0.28, 0.35, 0.42, 0.50, 0.58, 0.68, 0.80, 1.0]
    we_edges = np.concatenate([[0.0], np.geomspace(max(p0 * 0.5, 1e-7), 0.8, 11), [1.0]])

    # Anchor budget from AMS_q(m_init = N_ams)
    c_budget = float(
        np.mean([run_ams(ad_q, m_init=N_ams, k_kill=1, seed=s, seed_tier="exploratory").total_force_evals for s in pilot_seeds])
    )

    def _fit_linear_n(runner_fn: Any, n_init_guess: int, min_n: int = 8) -> int:
        fe0 = float(np.mean([runner_fn(n_init_guess, s).total_force_evals for s in pilot_seeds]))
        n1 = max(min_n, int(round(n_init_guess * c_budget / max(fe0, 1.0))))
        fe1 = float(np.mean([runner_fn(n1, s).total_force_evals for s in pilot_seeds]))
        if abs(fe1 - c_budget) / c_budget > 0.10:
            n1 = max(min_n, int(round(n1 * c_budget / max(fe1, 1.0))))
        return n1

    n_dmc = _fit_linear_n(
        lambda n, s: run_direct_mc(ad_q, m_init=n, seed=s, seed_tier="exploratory"),
        max(500, int(round(c_budget / 600.0))),
        min_n=100,
    )
    n_fls_x = _fit_linear_n(
        lambda n, s: run_fixed_level_splitting(ad_x, lvls_x, m_init=n, mode="fixed_n", seed=s, seed_tier="exploratory"),
        int(round(N_ams * 1.8)),
        min_n=16,
    )
    n_cgs_q = _fit_linear_n(
        lambda n, s: run_fixed_level_splitting(ad_q, lvls_q, m_init=n, mode="galton_watson", k_split=2, seed=s, seed_tier="exploratory"),
        int(round(N_ams * 1.25)),
        min_n=16,
    )
    n_ams_x = _fit_linear_n(
        lambda n, s: run_ams(ad_x, m_init=n, k_kill=1, seed=s, seed_tier="exploratory"),
        N_ams,
        min_n=16,
    )
    n_ams_qt = _fit_linear_n(
        lambda n, s: run_ams(ad_qt, m_init=n, k_kill=1, seed=s, seed_tier="exploratory"),
        N_ams,
        min_n=16,
    )
    n_css = _fit_linear_n(
        lambda n, s: run_css_oracle(ad_q, lvls_q, m_init=n, seed=s, seed_tier="exploratory"),
        int(round(N_ams * 1.35)),
        min_n=16,
    )
    n_iows_q = _fit_linear_n(
        lambda n, s: run_iows(ad_q, lvls_q, m_init=n, seed=s, seed_tier="exploratory"),
        int(round(N_ams * 1.25)),
        min_n=16,
    )
    n_iows_qt = _fit_linear_n(
        lambda n, s: run_iows(ad_qt, lvls_qt, m_init=n, seed=s, seed_tier="exploratory"),
        int(round(N_ams * 1.25)),
        min_n=16,
    )

    tau_we = 60
    npb_guess = max(4, int(round(9 * N_ams / 160.0)))
    npb_we = _fit_linear_n(
        lambda npb, s: run_weighted_ensemble(
            ad_q, m_init=2 * npb, bin_edges=we_edges, n_per_bin=npb,
            tau_steps=tau_we, max_iters=500, w_min=1e-15, seed=s, seed_tier="exploratory",
        ),
        npb_guess,
        min_n=3,
    )

    tau_revo = 160 if N_ams >= 256 else 80
    n_revo_guess = max(24, int(round(100 * N_ams / 160.0)))
    n_revo = _fit_linear_n(
        lambda n, s: run_revo_we(
            ad_q, m_init=n, target_n=n, tau_steps=tau_revo, max_iters=400,
            w_min=1e-15, w_max=min(0.10, max(0.015, 4.0 / n)), max_swaps=2,
            seed=s, seed_tier="exploratory",
        ),
        n_revo_guess,
        min_n=16,
    )

    return {
        "C_budget_pilot": c_budget,
        "lvls_q": lvls_q,
        "lvls_qt": lvls_qt,
        "lvls_x": lvls_x,
        "we_edges": we_edges.tolist(),
        "params": {
            "DMC": {"m_init": n_dmc},
            "FLS_x": {"m_init": n_fls_x},
            "CGS_q": {"m_init": n_cgs_q},
            "AMS_x": {"m_init": n_ams_x},
            "AMS_q": {"m_init": N_ams},
            "WE1D_q": {"m_init": 2 * npb_we, "n_per_bin": npb_we, "tau_steps": tau_we},
            "REVO_WE": {"m_init": n_revo, "tau_steps": tau_revo, "w_max": min(0.10, max(0.015, 4.0 / n_revo))},
            "CSS_Oracle": {"m_init": n_css},
            "IOWS_q": {"m_init": n_iows_q},
            "AMS_qtilde": {"m_init": n_ams_qt},
            "IOWS_qtilde": {"m_init": n_iows_qt},
        },
    }


def _record_from_result(seed: int, res: SamplingResult) -> dict[str, Any]:
    return {
        "seed": int(seed),
        "algorithm": res.algorithm,
        "is_oracle": bool(res.is_oracle),
        "p_hat": float(res.p_hat),
        "p_minus_hat": float(res.p_channels_hat[0]),
        "p_plus_hat": float(res.p_channels_hat[1]),
        "w_plus_hat": float(res.w_channels_hat[1]),
        "p_minus_last_hat": float(res.p_channels_last_hat[0]),
        "p_plus_last_hat": float(res.p_channels_last_hat[1]),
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
    ref_pts: dict[str, float],
    c_budget: float,
) -> dict[str, Any]:
    n = len(reps)
    p_true = float(ref_pts["p"])
    pp_true = float(ref_pts["p_plus"])
    pm_true = float(ref_pts["p_minus"])
    wp_true = float(ref_pts["w_plus"])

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

    prd_viol_cnt = int(np.sum((wp_true >= wb_arr) & miss_p_mask))

    mean_fe = float(np.mean(fe_arr))
    p_mean = float(np.mean(p_arr))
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
        "rel_var_p": float(np.var(p_arr, ddof=1) / (p_true**2)) if n > 1 else 0.0,
        "p_plus_mean": float(np.mean(pp_arr)),
        "p_plus_rel_rmse": float(np.sqrt(np.mean((pp_arr - pp_true) ** 2)) / pp_true),
        "p_minus_mean": float(np.mean(pm_arr)),
        "p_minus_rel_rmse": float(np.sqrt(np.mean((pm_arr - pm_true) ** 2)) / pm_true),
        "w_plus_cond_mean": wp_cond,
        "w_plus_last_cond_mean": wp_last_cond,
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
    npz_path = REPO_ROOT / "data" / "processed" / "model2_reference_pde.npz"
    conv_path = REPO_ROOT / "data" / "processed" / "model2_convergence.json"
    raw_dir = REPO_ROOT / "data" / "raw" / "day3_model2"
    out_summary = REPO_ROOT / "data" / "processed" / "day3_model2_comparison.json"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_summary.parent.mkdir(parents=True, exist_ok=True)

    npz = np.load(npz_path)
    with conv_path.open("r", encoding="utf-8") as f:
        conv_data = json.load(f)

    # Disjoint frozen confirmatory_model2 seed ranges (20000..21263)
    conditions: list[dict[str, Any]] = []
    # Sweep 1: Channel Asymmetry Scan at D=0.060, N_AMS=160, R=80
    for c_idx, delta in enumerate((0.0, 0.06, 0.12, 0.16, 0.20)):
        s0 = 20000 + 100 * c_idx
        conditions.append({
            "cond_id": f"S1_D0p060_d{delta:.3f}".replace(".", "p"),
            "sweep": "Sweep1_Asymmetry",
            "D": 0.060,
            "delta": delta,
            "N_ams": 160,
            "seeds": list(range(s0, s0 + 80)),
        })
    # Sweep 2: Rarity Scan at delta=0.12, N_AMS=160, R=80 (disjoint seeds)
    for c_idx, D in enumerate((0.100, 0.075, 0.060, 0.052)):
        s0 = 20500 + 100 * c_idx
        conditions.append({
            "cond_id": f"S2_D{D:.3f}_d0p120".replace(".", "p"),
            "sweep": "Sweep2_Rarity",
            "D": D,
            "delta": 0.12,
            "N_ams": 160,
            "seeds": list(range(s0, s0 + 80)),
        })
    # Sweep 3: Budget Scaling Scan at D=0.060, delta=0.14, N_AMS in {64, 128, 256, 512}, R=64
    for c_idx, n_ams in enumerate((64, 128, 256, 512)):
        s0 = 20900 + 100 * c_idx
        conditions.append({
            "cond_id": f"S3_D0p060_d0p140_N{n_ams}",
            "sweep": "Sweep3_Budget",
            "D": 0.060,
            "delta": 0.14,
            "N_ams": n_ams,
            "seeds": list(range(s0, s0 + 64)),
        })

    all_conf_seeds = [s for cond in conditions for s in cond["seeds"]]
    pilot_seeds = [1700, 1701, 1702, 1703, 1704]

    config = {
        "n_conditions": len(conditions),
        "conditions": [{k: v for k, v in c.items() if k != "seeds"} | {"seed_start": c["seeds"][0], "seed_end": c["seeds"][-1], "R": len(c["seeds"])} for c in conditions],
        "pilot_calibration_seeds": pilot_seeds,
        "dt": 5e-4,
        "pde_grid": "801x801_central",
        "perturbed_committor": {"eps_bias": 0.35, "eps_quad": 0.25},
    }

    method_order = [
        "DMC", "FLS_x", "CGS_q", "AMS_x", "AMS_q",
        "WE1D_q", "REVO_WE", "CSS_Oracle", "IOWS_q",
        "AMS_qtilde", "IOWS_qtilde",
    ]

    with ExperimentTracker(
        experiment_name="day3_c02_model2_comparison",
        config=config,
        seed=all_conf_seeds,
        seed_tier="confirmatory",
        raw_data_paths=[raw_dir],
        processed_data_paths=[out_summary],
        notes="DAY 3 Task C02: Confirmatory Sweeps 1-3 on Model 2 across 11 configurations with matched C_force",
    ) as tracker:
        summary_conditions: dict[str, Any] = {}
        pde_cache: dict[tuple[float, float], Model2PDEResult] = {}
        cal_cache: dict[tuple[float, float, int], dict[str, Any]] = {}

        for cond in conditions:
            cid = cond["cond_id"]
            D = float(cond["D"])
            delta = float(cond["delta"])
            n_ams = int(cond["N_ams"])
            seeds = cond["seeds"]
            x0 = (-0.55, -delta)

            if (D, delta) not in pde_cache:
                pde_cache[(D, delta)] = _load_pde_proxy(npz, D, delta)
            pde = pde_cache[(D, delta)]
            ref_pts = pde.eval_point(*x0)

            pkey = _pair_key(D, delta)
            cp_info = conv_data["param_grid_records"][pkey].get("commitment_profile_601", {})
            abs_ln_p = float(-np.log(ref_pts["p"]))
            lam_eff = float(cp_info.get("lambda_plus_eff", float("nan")))

            cal_ckpt = raw_dir / f"{cid}_calibration.json"
            if cal_ckpt.exists():
                with cal_ckpt.open("r", encoding="utf-8") as f:
                    cal = json.load(f)
            elif (D, delta, n_ams) in cal_cache:
                cal = cal_cache[(D, delta, n_ams)]
            else:
                cal = _calibrate_methods_exploratory(D, delta, n_ams, pde, pilot_seeds)
                cal_cache[(D, delta, n_ams)] = cal
                with cal_ckpt.open("w", encoding="utf-8") as f:
                    json.dump(cal, f, indent=2)

            ad_q = Model2Adapter(x0=x0, D=D, delta=delta, dt=5e-4, score_type="exact_committor", pde_sol=pde)
            ad_x = Model2Adapter(x0=x0, D=D, delta=delta, dt=5e-4, score_type="geometric")
            ad_qt = Model2Adapter(
                x0=x0, D=D, delta=delta, dt=5e-4,
                score_type="perturbed_committor", pde_sol=pde, eps_bias=0.35, eps_quad=0.25,
            )

            lvls_q = cal["lvls_q"]
            lvls_qt = cal["lvls_qt"]
            lvls_x = cal["lvls_x"]
            we_edges = np.array(cal["we_edges"], dtype=np.float64)
            prm = cal["params"]

            runners = {
                "DMC": lambda s: run_direct_mc(ad_q, m_init=prm["DMC"]["m_init"], seed=s, seed_tier="confirmatory"),
                "FLS_x": lambda s: run_fixed_level_splitting(ad_x, lvls_x, m_init=prm["FLS_x"]["m_init"], mode="fixed_n", seed=s, seed_tier="confirmatory"),
                "CGS_q": lambda s: run_fixed_level_splitting(ad_q, lvls_q, m_init=prm["CGS_q"]["m_init"], mode="galton_watson", k_split=2, seed=s, seed_tier="confirmatory"),
                "AMS_x": lambda s: run_ams(ad_x, m_init=prm["AMS_x"]["m_init"], k_kill=1, seed=s, seed_tier="confirmatory"),
                "AMS_q": lambda s: run_ams(ad_q, m_init=prm["AMS_q"]["m_init"], k_kill=1, seed=s, seed_tier="confirmatory"),
                "WE1D_q": lambda s: run_weighted_ensemble(
                    ad_q, m_init=prm["WE1D_q"]["m_init"], bin_edges=we_edges,
                    n_per_bin=prm["WE1D_q"]["n_per_bin"], tau_steps=prm["WE1D_q"]["tau_steps"],
                    max_iters=500, w_min=1e-15, seed=s, seed_tier="confirmatory",
                ),
                "REVO_WE": lambda s: run_revo_we(
                    ad_q, m_init=prm["REVO_WE"]["m_init"], target_n=prm["REVO_WE"]["m_init"],
                    tau_steps=prm["REVO_WE"]["tau_steps"], max_iters=400, w_min=1e-15,
                    w_max=prm["REVO_WE"]["w_max"], max_swaps=2, seed=s, seed_tier="confirmatory",
                ),
                "CSS_Oracle": lambda s: run_css_oracle(ad_q, lvls_q, m_init=prm["CSS_Oracle"]["m_init"], seed=s, seed_tier="confirmatory"),
                "IOWS_q": lambda s: run_iows(ad_q, lvls_q, m_init=prm["IOWS_q"]["m_init"], seed=s, seed_tier="confirmatory"),
                "AMS_qtilde": lambda s: run_ams(ad_qt, m_init=prm["AMS_qtilde"]["m_init"], k_kill=1, seed=s, seed_tier="confirmatory"),
                "IOWS_qtilde": lambda s: run_iows(ad_qt, lvls_qt, m_init=prm["IOWS_qtilde"]["m_init"], seed=s, seed_tier="confirmatory"),
            }

            method_reps: dict[str, list[dict[str, Any]]] = {}
            t_cond0 = time.perf_counter()
            for m_name in method_order:
                ckpt_file = raw_dir / f"{cid}_{m_name}.json"
                if ckpt_file.exists():
                    with ckpt_file.open("r", encoding="utf-8") as f:
                        reps = json.load(f)
                else:
                    reps = []
                    for s in seeds:
                        res = runners[m_name](s)
                        tracker.add_compute(sde_steps=res.total_steps, force_evals=res.total_force_evals)
                        reps.append(_record_from_result(s, res))
                    tracker.update_peak_memory()
                    tmp_file = raw_dir / f".{cid}_{m_name}.tmp.json"
                    with tmp_file.open("w", encoding="utf-8") as f:
                        json.dump(reps, f)
                    tmp_file.replace(ckpt_file)
                method_reps[m_name] = reps

            c_budget_actual = float(np.mean([r["total_force_evals"] for r in method_reps["AMS_q"]]))
            methods_summary = {
                m_name: _summarize_method(method_reps[m_name], ref_pts=ref_pts, c_budget=c_budget_actual)
                for m_name in method_order
            }
            dt_cond = time.perf_counter() - t_cond0
            print(
                f"[{cid}] ({dt_cond:.1f}s) p_ref={ref_pts['p']:.4e}, w+_ref={ref_pts['w_plus']:.4f}, C_budget={c_budget_actual:.0f} | "
                f"miss+: AMS_q={methods_summary['AMS_q']['miss_plus_freq']:.3f}, CGS_q={methods_summary['CGS_q']['miss_plus_freq']:.3f}, "
                f"IOWS_q={methods_summary['IOWS_q']['miss_plus_freq']:.3f}, CSS={methods_summary['CSS_Oracle']['miss_plus_freq']:.3f}",
                flush=True,
            )

            summary_conditions[cid] = {
                "sweep": cond["sweep"],
                "D": D,
                "delta": delta,
                "x0": list(x0),
                "N_ams": n_ams,
                "R": len(seeds),
                "seed_range": [seeds[0], seeds[-1]],
                "reference_801": ref_pts,
                "abs_ln_p": abs_ln_p,
                "lambda_plus_eff": lam_eff,
                "C_budget_actual": c_budget_actual,
                "calibrated_params": prm,
                "methods": methods_summary,
            }

        out_payload = {
            "schema_version": "1.0.0",
            "method_order": method_order,
            "conditions": summary_conditions,
        }
        with out_summary.open("w", encoding="utf-8") as f:
            json.dump(out_payload, f, indent=2)

        tracker.extra_metrics = {
            "n_conditions": len(conditions),
            "total_replicates": len(all_conf_seeds),
            "summary_path": str(out_summary),
        }

    print(f"Saved confirmatory comparison summary: {out_summary}")


if __name__ == "__main__":
    main()
