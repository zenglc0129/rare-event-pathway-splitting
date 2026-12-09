"""DAY 4 Task D03: Model 3 Statistical Robustness, Ablations & Floppy-Bath Failure Modes.

Strictly isolated frozen ablation_and_prd seeds in 40000..49999 (exploratory calibration 1980..1995).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
ANALYSIS_DIR = REPO_ROOT / "analysis"
for p in (str(SRC_DIR), str(ANALYSIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

from erebus.algorithms import (  # noqa: E402
    Model3Adapter,
    SamplingResult,
    run_ams,
    run_css_oracle,
    run_fixed_level_splitting,
    run_iows,
)
from erebus.algorithms.channel_stratified_oracle import systematic_stratified_counts  # noqa: E402
from erebus.algorithms.fixed_level_splitting import _clone_walkers  # noqa: E402
from erebus.algorithms.proposed_iows import _transverse_coordinate  # noqa: E402
from erebus.models.model3_highdim_noneq import (  # noqa: E402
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
)
from erebus.utils.logging_manifest import ExperimentTracker, make_rng  # noqa: E402
from stat_metrics import clopper_pearson_ci  # noqa: E402

D01_PATH = REPO_ROOT / "data" / "processed" / "day4_model3_results.json"
OUT_JSON = ANALYSIS_DIR / "day4_ablation_results.json"
CKPT_DIR = REPO_ROOT / "data" / "raw" / "day4_ablations"


def make_levels(q0: float) -> list[float]:
    lo = min(0.25, max(q0 * 1.35, 1e-3))
    interior = list(np.geomspace(lo, 0.35, 6))
    return sorted({float(v) for v in interior + [0.55, 0.80] if v > q0 + 1e-12 and v < 1.0}) + [1.0]


class AblationModel3Adapter(Model3Adapter):
    """Model3Adapter supporting tilted surrogate direction eps_mis and custom omega_1 bath stiffness."""

    def __init__(
        self,
        cfg: Model3Config,
        eps_mis: float = 0.0,
        omega_1: float = 1.50,
        thermalized: bool = False,
        init_seed: int = 1000,
        max_steps: int = 1_000_000,
    ) -> None:
        super().__init__(cfg=cfg, max_steps=max_steps)
        self.eps_mis = float(eps_mis)
        self.omega_1 = float(omega_1)
        self.thermalized = bool(thermalized)
        self.init_seed = int(init_seed)
        self.omega_bath = np.array([self.omega_1, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=np.float64)

        if abs(self.eps_mis) > 0.0:
            # Fixed transverse direction mixing latent -y (major channel bias) and z_1 bath mode
            v_lat = np.array([0.0, -1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            e_perp = Q_SO8 @ v_lat
            e_perp = e_perp - float(e_perp @ self.d_hat) * self.d_hat
            e_perp = e_perp / float(np.linalg.norm(e_perp))
            d_tilt = math.cos(self.eps_mis) * self.d_hat + math.sin(self.eps_mis) * e_perp
            self.d_hat = np.ascontiguousarray(d_tilt / float(np.linalg.norm(d_tilt)), dtype=np.float64)

    def init_walkers(self, m_init: int) -> dict[str, np.ndarray]:
        if not self.thermalized:
            return super().init_walkers(m_init)
        init_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.init_seed, 777])))
        u_mat = np.tile(self.mins.u_0, (m_init, 1))
        std_z = np.sqrt(self.cfg.D / self.omega_bath)
        z_draws = u_mat[:, 2:] + init_rng.normal(0.0, std_z[None, :], size=(m_init, 6))
        u_mat[:, 2:] = np.clip(z_draws, LATENT_BOUNDS_LO[2:][None, :], LATENT_BOUNDS_HI[2:][None, :])
        X_mat = np.ascontiguousarray(u_mat @ Q_SO8_T, dtype=np.float64)
        init_c = (1 if self.mins.u_0[1] > 0.0 else -1) if self.mins.u_0[0] >= 0.0 else 0
        scores = self.eval_score(X_mat)
        return {
            "coords": X_mat,
            "fc": np.full(m_init, init_c, dtype=np.int8),
            "lc": np.full(m_init, init_c, dtype=np.int8),
            "scores": scores,
            "weights": np.full(m_init, 1.0 / m_init, dtype=np.float64),
            "root_ids": np.arange(m_init, dtype=np.int64),
        }

    def eval_score_scalar(self, X: np.ndarray) -> float:
        s = float((np.asarray(X, dtype=np.float64) - self.X_mid) @ self.d_hat)
        arg = float(np.clip(self.cfg.beta_surr * s, -35.0, 35.0))
        if arg >= 35.0:
            return 1.0
        if arg <= -35.0:
            return 0.0
        return float(1.0 / (1.0 + math.exp(-arg)))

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
                    dest.append({
                        "coords": X_mat[mc],
                        "fc": fc[mc],
                        "lc": lc[mc],
                        "scores": scores[mc],
                        "weights": weights[mc],
                        "root_ids": root_ids[mc],
                    })

        done0 = outcome != 0
        if np.any(done0):
            _flush(done0, outcome)

        buf_rows = 32768
        if self._z_buf is None:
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
                cfg.gamma_bath, cfg.eta, self.omega_bath, C_BATH_X, C_BATH_Y,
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
            targ_chunks.append({
                "coords": X_mat[still_active],
                "fc": fc[still_active],
                "lc": lc[still_active],
                "scores": scores[still_active],
                "weights": weights[still_active],
                "root_ids": root_ids[still_active],
            })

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
        buf_rows = 32768
        if self._z_buf is None:
            self._z_buf = rng.standard_normal((buf_rows, 8))
            self._z_pos = 0

        if self.thermalized and prefix_env is None and X_start is not None:
            u_init = self.mins.u_0.copy()
            std_z = np.sqrt(self.cfg.D / self.omega_bath)
            u_init[2:] = np.clip(u_init[2:] + rng.normal(0.0, std_z), LATENT_BOUNDS_LO[2:], LATENT_BOUNDS_HI[2:])
            X_init = np.ascontiguousarray(Q_SO8 @ u_init, dtype=np.float64)
        else:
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
            return {"outcome": 1, "max_score": float(env_sc[env_len - 1]), "fc": fc_start, "lc": lc_start,
                    "env": (env_X[:env_len].copy(), env_sc[:env_len].copy(), env_fc[:env_len].copy(), env_lc[:env_len].copy()), "steps": 0}
        if dB0 <= self.r_B2:
            return {"outcome": 2, "max_score": 1.0, "fc": fc_start, "lc": lc_start,
                    "env": (env_X[:env_len].copy(), env_sc[:env_len].copy(), env_fc[:env_len].copy(), env_lc[:env_len].copy()), "steps": 0}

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
                cfg.gamma_bath, cfg.eta, self.omega_bath, C_BATH_X, C_BATH_Y,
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
        return {"outcome": outcome, "max_score": max_score, "fc": cfc, "lc": clc,
                "env": (env_X[:env_len].copy(), env_sc[:env_len].copy(), env_fc[:env_len].copy(), env_lc[:env_len].copy()), "steps": total_steps}


def _record_from_res(seed: int, res: SamplingResult) -> dict[str, Any]:
    return {
        "seed": int(seed),
        "p_hat": float(res.p_hat),
        "p_plus_hat": float(res.p_channels_hat[1]),
        "p_minus_hat": float(res.p_channels_hat[0]),
        "w_plus_hat": float(res.w_channels_hat[1]),
        "w_plus_last_hat": float(res.w_channels_last_hat[1]),
        "m_init": int(res.m_init),
        "m_surv": int(res.m_surv),
        "m_eff": float(res.m_eff),
        "w_blind_95": float(res.w_blind_95),
        "total_steps": int(res.total_steps),
        "total_force_evals": int(res.total_force_evals),
    }


def _worker_run(task: tuple[dict[str, Any], str, dict[str, Any], int, str]) -> dict[str, Any]:
    ad_kw, method, params, seed, tier = task
    cfg = Model3Config(D=0.055, delta=0.30, x_bif=-0.85, gamma_bath=0.25, eta=0.08, dt=5e-4, beta_surr=5.0)
    ad = AblationModel3Adapter(
        cfg,
        eps_mis=ad_kw["eps_mis"],
        omega_1=ad_kw["omega_1"],
        thermalized=ad_kw.get("thermalized", False),
        init_seed=seed,
    )
    lvls = params["levels"]
    if method == "AMS_surr":
        res = run_ams(ad, m_init=params["m_init"], k_kill=1, seed=seed, seed_tier=tier)
    elif method == "IOWS_surr":
        res = run_iows(
            ad, lvls, m_init=params["m_init"],
            n_strata=params.get("n_strata", 6),
            alpha_uniform=params.get("alpha_uniform", 0.35),
            seed=seed, seed_tier=tier,
        )
    elif method == "CGS_surr":
        res = run_fixed_level_splitting(ad, lvls, m_init=params["m_init"], mode="galton_watson", k_split=2, seed=seed, seed_tier=tier)
    elif method == "CSS_Oracle":
        res = run_css_oracle(ad, lvls, m_init=params["m_init"], seed=seed, seed_tier=tier)
    else:
        raise ValueError(method)
    return _record_from_res(seed, res)


def _summarize(reps: list[dict[str, Any]], p_true: float, w_true: float, c_budget: float, boot_seed: int = 1999) -> dict[str, Any]:
    R = len(reps)
    p = np.array([r["p_hat"] for r in reps], dtype=np.float64)
    pp = np.array([r["p_plus_hat"] for r in reps], dtype=np.float64)
    wp = np.array([r["w_plus_hat"] for r in reps], dtype=np.float64)
    fe = np.array([r["total_force_evals"] for r in reps], dtype=np.float64)
    me = np.array([r["m_eff"] for r in reps], dtype=np.float64)
    wb = np.array([r["w_blind_95"] for r in reps], dtype=np.float64)
    pos = p > 0.0
    R_pos = int(np.sum(pos))

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(boot_seed)))
    idx = rng.integers(0, R, size=(2000, R))

    rel_rmse_p = float(np.sqrt(np.mean((p - p_true) ** 2)) / p_true)
    rel_rmse_p_ci = [
        float(np.quantile([math.sqrt(float(np.mean((p[idx[b]] - p_true) ** 2))) / p_true for b in range(2000)], 0.025)),
        float(np.quantile([math.sqrt(float(np.mean((p[idx[b]] - p_true) ** 2))) / p_true for b in range(2000)], 0.975)),
    ]

    if R_pos >= 2:
        tv_pos = np.abs(wp[pos] - w_true)
        tv_mean = float(np.mean(tv_pos))
        idx_p = rng.integers(0, R_pos, size=(2000, R_pos))
        tv_boot = [float(np.mean(tv_pos[idx_p[b]])) for b in range(2000)]
        tv_ci = [float(np.quantile(tv_boot, 0.025)), float(np.quantile(tv_boot, 0.975))]
    else:
        tv_mean = float("nan")
        tv_ci = [float("nan"), float("nan")]

    tv_uncond = np.ones(R, dtype=np.float64)
    tv_uncond[pos] = np.abs(wp[pos] - w_true)
    mean_fe = float(np.mean(fe))
    mse_p = float(np.mean((p - p_true) ** 2))
    mse_tv = float(np.mean(tv_uncond**2))
    fom_p = (p_true**2) / (mse_p * mean_fe) if mse_p > 0 else float("inf")
    fom_w = 1.0 / (mse_tv * mean_fe) if mse_tv > 0 else float("inf")

    k_miss = int(np.sum(pp <= 0.0))
    miss_cp = list(clopper_pearson_ci(k_miss, R))
    app_mask = w_true >= wb
    n_app = int(np.sum(app_mask))
    k_viol = int(np.sum(app_mask & (pp <= 0.0)))
    viol_cp = list(clopper_pearson_ci(k_viol, R))

    me_boot = [float(np.mean(me[idx[b]])) for b in range(2000)]
    me_ci = [float(np.quantile(me_boot, 0.025)), float(np.quantile(me_boot, 0.975))]

    return {
        "n_reps": R,
        "n_non_extinct": R_pos,
        "m_init": int(reps[0]["m_init"]),
        "mean_force_evals": mean_fe,
        "rel_budget_diff": (mean_fe - c_budget) / c_budget if c_budget > 0 else 0.0,
        "p_mean": float(np.mean(p)),
        "rel_bias_p": (float(np.mean(p)) - p_true) / p_true,
        "rel_rmse_p": rel_rmse_p,
        "rel_rmse_p_boot_ci95": rel_rmse_p_ci,
        "w_plus_cond_mean": float(np.mean(wp[pos])) if R_pos > 0 else float("nan"),
        "tv_cond_mean": tv_mean,
        "tv_cond_boot_ci95": tv_ci,
        "miss_plus_count": k_miss,
        "miss_plus_freq": k_miss / R,
        "miss_plus_ci95_cp": miss_cp,
        "m_eff_mean": float(np.mean(me)),
        "m_eff_boot_ci95": me_ci,
        "w_blind_95_mean": float(np.mean(wb)),
        "prd_n_applicable": n_app,
        "prd_violation_count": k_viol,
        "prd_violation_rate": k_viol / R,
        "prd_violation_ci95_cp": viol_cp,
        "fom_p": fom_p,
        "fom_w": fom_w,
        "total_steps": int(sum(r["total_steps"] for r in reps)),
        "total_force_evals_sum": int(sum(r["total_force_evals"] for r in reps)),
    }


def _measure_pca_hijacking_mode(
    omega_1: float,
    thermalized: bool = False,
    n_walkers: int = 241,
    n_trials: int = 24,
    seed_base: int = 1900,
) -> dict[str, float]:
    """Measure unweighted 1D tangent-PCA alignment |<v_1, e_y>| and |<v_1, e_{z1}>| on Sigma_{l~0.25} with intermediate cloning."""
    cfg = Model3Config(D=0.055, delta=0.30, x_bif=-0.85, gamma_bath=0.25, eta=0.08, dt=5e-4, beta_surr=5.0)
    lvls = make_levels(AblationModel3Adapter(cfg, eps_mis=0.0, omega_1=omega_1).eval_score_scalar(
        AblationModel3Adapter(cfg, eps_mis=0.0, omega_1=omega_1).X_0
    ))
    target_lvls = [l for l in lvls if l <= 0.26]
    ey_obs = Q_SO8[:, 1]
    ez1_obs = Q_SO8[:, 2]

    ey_aligns, ez1_aligns = [], []
    lam_y_list, lam_z1_list = [], []
    for t in range(n_trials):
        sd = seed_base + t
        ad = AblationModel3Adapter(cfg, eps_mis=0.0, omega_1=omega_1, thermalized=thermalized, init_seed=sd)
        rng = make_rng(sd, tier="exploratory")
        walkers = ad.init_walkers(n_walkers)
        for lv in target_lvls:
            targ, _, _, _ = ad.advance_walkers(walkers, rng=rng, l_target=float(lv))
            n_s = targ["weights"].size
            if n_s == 0:
                walkers = targ
                break
            if lv != target_lvls[-1]:
                # Clone surviving walkers back to n_walkers preserving uniform survival diversity (like splitting)
                idx = rng.integers(0, n_s, size=n_walkers)
                walkers = {
                    k: (v[idx].copy() if k != "weights" else np.full(n_walkers, float(np.sum(targ["weights"])) / n_walkers))
                    for k, v in targ.items()
                }
            else:
                walkers = targ
        if walkers["weights"].size < 16:
            continue
        coords = walkers["coords"]
        grads = ad.eval_score_grads(coords)
        mean_grad = np.mean(grads, axis=0)
        g_hat = mean_grad / float(np.linalg.norm(mean_grad))
        centered = coords - np.mean(coords, axis=0, keepdims=True)
        proj = centered - np.outer(centered @ g_hat, g_hat)
        _, _, vt = np.linalg.svd(proj, full_matrices=False)
        v1 = vt[0]
        ey_aligns.append(abs(float(v1 @ ey_obs)))
        ez1_aligns.append(abs(float(v1 @ ez1_obs)))
        u_proj = coords @ Q_SO8
        lam_y_list.append(float(np.var(u_proj[:, 1], ddof=1)))
        lam_z1_list.append(float(np.var(u_proj[:, 2], ddof=1)))

    return {
        "n_valid_trials": len(ey_aligns),
        "mean_abs_dot_ey": float(np.mean(ey_aligns)),
        "se_abs_dot_ey": float(np.std(ey_aligns, ddof=1) / math.sqrt(len(ey_aligns))),
        "mean_abs_dot_ez1": float(np.mean(ez1_aligns)),
        "se_abs_dot_ez1": float(np.std(ez1_aligns, ddof=1) / math.sqrt(len(ez1_aligns))),
        "emp_var_y": float(np.mean(lam_y_list)),
        "emp_var_z1": float(np.mean(lam_z1_list)),
        "theory_bath_var_D_over_omega1": cfg.D / omega_1,
    }


def _measure_pca_hijacking(omega_1: float, n_walkers: int = 241, n_trials: int = 24, seed_base: int = 1900) -> dict[str, Any]:
    cold = _measure_pca_hijacking_mode(omega_1, thermalized=False, n_walkers=n_walkers, n_trials=n_trials, seed_base=seed_base)
    therm = _measure_pca_hijacking_mode(omega_1, thermalized=True, n_walkers=n_walkers, n_trials=n_trials, seed_base=seed_base + 30)
    return {
        **cold,
        "thermalized": therm,
    }


def _run_cached_batch(
    pool: ProcessPoolExecutor,
    ckpt_file: Path,
    ad_kw: dict[str, Any],
    method: str,
    params: dict[str, Any],
    seeds: list[int],
    tier: str = "confirmatory",
) -> list[dict[str, Any]]:
    if ckpt_file.exists():
        with ckpt_file.open("r", encoding="utf-8") as f:
            reps = json.load(f)
        if len(reps) == len(seeds):
            return reps
    tasks = [(ad_kw, method, params, s, tier) for s in seeds]
    reps = list(pool.map(_worker_run, tasks))
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_file.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(reps, f)
    tmp.replace(ckpt_file)
    return reps


def _calibrate_budget(pool: ProcessPoolExecutor, ad_kw: dict[str, Any], method: str, guess_m: int, c_target: float, levels: list[float], pilot_seeds: list[int]) -> int:
    reps0 = list(pool.map(_worker_run, [(ad_kw, method, {"m_init": guess_m, "levels": levels}, s, "exploratory") for s in pilot_seeds]))
    c0 = float(np.mean([r["total_force_evals"] for r in reps0]))
    m1 = max(24, int(round(guess_m * c_target / max(c0, 1.0))))
    reps1 = list(pool.map(_worker_run, [(ad_kw, method, {"m_init": m1, "levels": levels}, s, "exploratory") for s in pilot_seeds]))
    c1 = float(np.mean([r["total_force_evals"] for r in reps1]))
    if abs(c1 - c_target) / c_target > 0.08:
        m1 = max(24, int(round(m1 * c_target / max(c1, 1.0))))
    return m1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    with D01_PATH.open("r", encoding="utf-8") as f:
        d01 = json.load(f)

    gt_early_ext = d01["results"]["M3_Early_Ext"]["ground_truth_8d"]
    p_ref_ext = float(gt_early_ext["p_true"])
    w_ref_ext = float(gt_early_ext["w_plus_true"])

    cfg_base = Model3Config(D=0.055, delta=0.30, x_bif=-0.85, gamma_bath=0.25, eta=0.08, dt=5e-4, beta_surr=5.0)
    R = 64
    pilot_seeds = list(range(1980, 1990))

    with ExperimentTracker(
        experiment_name="day4_d03_model3_ablations",
        config={"R": R, "base_condition": "M3_Early_Ext", "seed_block": "ablation_and_prd (40000..49999)"},
        seed=list(range(40000, 46400)),
        seed_tier="confirmatory",
        raw_data_paths=[CKPT_DIR],
        processed_data_paths=[OUT_JSON],
        notes="Task D03: Ablation 1 (eps_mis), Ablation 2 (n_strata, alpha_uniform), Ablation 3 (omega_1 floppy bath failure)",
    ) as tracker, ProcessPoolExecutor(max_workers=args.workers) as pool:

        # ------------------------------------------------------------------
        # Ablation 1: Reaction-coordinate misspecification eps_mis on M3_Early_Ext
        # Seed blocks: 40000..40799
        # ------------------------------------------------------------------
        print("[D03] Running Ablation 1: Surrogate Misspecification Sweep...", flush=True)
        ab1_rows = []
        for idx_e, eps_mis in enumerate((0.0, 0.25, 0.50, 0.85)):
            ad_kw = {"eps_mis": eps_mis, "omega_1": 1.50}
            ad = AblationModel3Adapter(cfg_base, eps_mis=eps_mis, omega_1=1.50)
            q0 = ad.eval_score_scalar(ad.X_0)
            lvls = make_levels(q0)

            s_ams = [40000 + 200 * idx_e + r for r in range(R)]
            s_iows = [40000 + 200 * idx_e + 100 + r for r in range(R)]

            reps_ams = _run_cached_batch(
                pool, CKPT_DIR / f"ab1_eps{eps_mis:.2f}_AMS.json",
                ad_kw, "AMS_surr", {"m_init": 160, "levels": lvls}, s_ams,
            )
            c_ams = float(np.mean([r["total_force_evals"] for r in reps_ams]))
            m_iows = 241 if eps_mis == 0.0 else _calibrate_budget(pool, ad_kw, "IOWS_surr", 240, c_ams, lvls, pilot_seeds)
            reps_iows = _run_cached_batch(
                pool, CKPT_DIR / f"ab1_eps{eps_mis:.2f}_IOWS.json",
                ad_kw, "IOWS_surr", {"m_init": m_iows, "levels": lvls}, s_iows,
            )
            s_ams_m = _summarize(reps_ams, p_ref_ext, w_ref_ext, c_ams, boot_seed=1999 + idx_e)
            s_iows_m = _summarize(reps_iows, p_ref_ext, w_ref_ext, c_ams, boot_seed=2100 + idx_e)
            tracker.add_compute(sde_steps=s_ams_m["total_steps"] + s_iows_m["total_steps"],
                                force_evals=s_ams_m["total_force_evals_sum"] + s_iows_m["total_force_evals_sum"])
            ab1_rows.append({
                "eps_mis": eps_mis, "q0": q0, "n_levels": len(lvls), "C_ams": c_ams,
                "AMS_surr": s_ams_m, "IOWS_surr": s_iows_m,
            })
            print(f"  [Ab1 eps={eps_mis:.2f}] q0={q0:.3f} C={c_ams:,.0f} | AMS miss+={s_ams_m['miss_plus_freq']:.3f} TV={s_ams_m['tv_cond_mean']:.4f} PRD_v={s_ams_m['prd_violation_count']} | IOWS miss+={s_iows_m['miss_plus_freq']:.3f} TV={s_iows_m['tv_cond_mean']:.4f} PRD_v={s_iows_m['prd_violation_count']}", flush=True)

        # ------------------------------------------------------------------
        # Ablation 2: IOWS hyperparameter robustness (n_strata, alpha_uniform) on M3_Early_Ext
        # Seed blocks: 42000..43999
        # ------------------------------------------------------------------
        print("[D03] Running Ablation 2: IOWS Hyperparameter Robustness...", flush=True)
        ad_kw0 = {"eps_mis": 0.0, "omega_1": 1.50}
        ad0 = AblationModel3Adapter(cfg_base, eps_mis=0.0, omega_1=1.50)
        lvls0 = make_levels(ad0.eval_score_scalar(ad0.X_0))
        c_ref0 = float(d01["results"]["M3_Early_Ext"]["methods"]["AMS_surr"]["mean_force_evals"])

        ab2_strata = []
        for idx_s, ns in enumerate((2, 4, 6, 10)):
            seeds_s = [42000 + 100 * idx_s + r for r in range(R)]
            reps = _run_cached_batch(
                pool, CKPT_DIR / f"ab2_strata_{ns}.json",
                ad_kw0, "IOWS_surr", {"m_init": 241, "levels": lvls0, "n_strata": ns, "alpha_uniform": 0.35}, seeds_s,
            )
            sm = _summarize(reps, p_ref_ext, w_ref_ext, c_ref0, boot_seed=2200 + idx_s)
            tracker.add_compute(sde_steps=sm["total_steps"], force_evals=sm["total_force_evals_sum"])
            ab2_strata.append({"n_strata": ns, "alpha_uniform": 0.35, **sm})
            print(f"  [Ab2 n_strata={ns:2d}] miss+={sm['miss_plus_freq']:.3f} TV={sm['tv_cond_mean']:.4f} RelRMSE_p={sm['rel_rmse_p']:.3f} Meff={sm['m_eff_mean']:.1f}", flush=True)

        ab2_alpha = []
        for idx_a, au in enumerate((0.0, 0.20, 0.35, 0.60)):
            seeds_a = [43000 + 100 * idx_a + r for r in range(R)]
            reps = _run_cached_batch(
                pool, CKPT_DIR / f"ab2_alpha_{au:.2f}.json",
                ad_kw0, "IOWS_surr", {"m_init": 241, "levels": lvls0, "n_strata": 6, "alpha_uniform": au}, seeds_a,
            )
            sm = _summarize(reps, p_ref_ext, w_ref_ext, c_ref0, boot_seed=2300 + idx_a)
            tracker.add_compute(sde_steps=sm["total_steps"], force_evals=sm["total_force_evals_sum"])
            ab2_alpha.append({"n_strata": 6, "alpha_uniform": au, **sm})
            print(f"  [Ab2 alpha={au:.2f}] miss+={sm['miss_plus_freq']:.3f} TV={sm['tv_cond_mean']:.4f} RelRMSE_p={sm['rel_rmse_p']:.3f} Meff={sm['m_eff_mean']:.1f}", flush=True)

        # ------------------------------------------------------------------
        # Ablation 3: High-Dimensional Floppy-Bath Failure Case in R^8 (omega_1 sweep)
        # Seed blocks: 44000..45999 (exploratory high-budget CSS GT on 1860..1907)
        # ------------------------------------------------------------------
        print("[D03] Running Ablation 3: Floppy-Bath Hijacking Sweep (omega_1)...", flush=True)
        ab3_rows = []
        for idx_w, om1 in enumerate((1.50, 0.50, 0.12, 0.04)):
            ad_kw = {"eps_mis": 0.0, "omega_1": om1}
            ad = AblationModel3Adapter(cfg_base, eps_mis=0.0, omega_1=om1)
            q0 = ad.eval_score_scalar(ad.X_0)
            lvls = make_levels(q0)

            # High-budget CSS_Oracle GT for each omega_1 (except omega_1=1.50 which matches D01 M3_Early_Ext)
            if abs(om1 - 1.50) < 1e-9:
                p_gt_w = p_ref_ext
                w_gt_w = w_ref_ext
                gt_src = "D01_M3_Early_Ext_4M_DMC_plus_60x1024_CSS"
            else:
                gt_ckpt = CKPT_DIR / f"ab3_gt_omega_{om1:.2f}.json"
                gt_seeds = [1860 + r for r in range(48)]
                reps_gt = _run_cached_batch(
                    pool, gt_ckpt, ad_kw, "CSS_Oracle", {"m_init": 768, "levels": lvls}, gt_seeds, tier="exploratory",
                )
                p_gt_w = float(np.mean([r["p_hat"] for r in reps_gt]))
                pp_gt_w = float(np.mean([r["p_plus_hat"] for r in reps_gt]))
                w_gt_w = pp_gt_w / p_gt_w
                gt_src = f"CSS_Oracle_48x768_exploratory_p={p_gt_w:.4e}_w+={w_gt_w:.4f}"

            pca_diag = _measure_pca_hijacking(omega_1=om1, n_walkers=241, n_trials=24, seed_base=1900)

            base_s = 44000 + 500 * idx_w
            reps_ams = _run_cached_batch(
                pool, CKPT_DIR / f"ab3_om{om1:.2f}_AMS.json",
                ad_kw, "AMS_surr", {"m_init": 160, "levels": lvls}, [base_s + r for r in range(R)],
            )
            c_ams = float(np.mean([r["total_force_evals"] for r in reps_ams]))
            m_cgs = _calibrate_budget(pool, ad_kw, "CGS_surr", 4100, c_ams, lvls, pilot_seeds)
            m_iows = _calibrate_budget(pool, ad_kw, "IOWS_surr", 240, c_ams, lvls, pilot_seeds)
            m_css = _calibrate_budget(pool, ad_kw, "CSS_Oracle", 310, c_ams, lvls, pilot_seeds)

            reps_cgs = _run_cached_batch(
                pool, CKPT_DIR / f"ab3_om{om1:.2f}_CGS.json",
                ad_kw, "CGS_surr", {"m_init": m_cgs, "levels": lvls}, [base_s + 100 + r for r in range(R)],
            )
            reps_iows = _run_cached_batch(
                pool, CKPT_DIR / f"ab3_om{om1:.2f}_IOWS.json",
                ad_kw, "IOWS_surr", {"m_init": m_iows, "levels": lvls}, [base_s + 200 + r for r in range(R)],
            )
            reps_css = _run_cached_batch(
                pool, CKPT_DIR / f"ab3_om{om1:.2f}_CSS.json",
                ad_kw, "CSS_Oracle", {"m_init": m_css, "levels": lvls}, [base_s + 300 + r for r in range(R)],
            )

            s_ams_w = _summarize(reps_ams, p_gt_w, w_gt_w, c_ams, boot_seed=2400 + 10 * idx_w)
            s_cgs_w = _summarize(reps_cgs, p_gt_w, w_gt_w, c_ams, boot_seed=2401 + 10 * idx_w)
            s_iows_w = _summarize(reps_iows, p_gt_w, w_gt_w, c_ams, boot_seed=2402 + 10 * idx_w)
            s_css_w = _summarize(reps_css, p_gt_w, w_gt_w, c_ams, boot_seed=2403 + 10 * idx_w)
            for sm in (s_ams_w, s_cgs_w, s_iows_w, s_css_w):
                tracker.add_compute(sde_steps=sm["total_steps"], force_evals=sm["total_force_evals_sum"])

            ab3_rows.append({
                "omega_1": om1,
                "p_gt": p_gt_w,
                "w_plus_gt": w_gt_w,
                "gt_source": gt_src,
                "C_ams": c_ams,
                "pca_hijacking_diag": pca_diag,
                "AMS_surr": s_ams_w,
                "CGS_surr": s_cgs_w,
                "IOWS_surr": s_iows_w,
                "CSS_Oracle": s_css_w,
            })
            print(
                f"  [Ab3 omega_1={om1:.2f}] p={p_gt_w:.3e} w+={w_gt_w:.4f} | "
                f"|<v1,ey>|={pca_diag['mean_abs_dot_ey']:.3f} |<v1,ez1>|={pca_diag['mean_abs_dot_ez1']:.3f} | "
                f"miss+: CGS={s_cgs_w['miss_plus_freq']:.3f}, AMS={s_ams_w['miss_plus_freq']:.3f}, "
                f"IOWS={s_iows_w['miss_plus_freq']:.3f}, CSS={s_css_w['miss_plus_freq']:.3f}",
                flush=True,
            )

        # Fast R=64 thermalized-bath launch at omega_1=0.04 (seeds 46000..46399)
        print("[D03] Running Thermalized-Bath omega_1=0.04 Check (Theorem S5.2 Gibbs assumption)...", flush=True)
        ad_kw_th = {"eps_mis": 0.0, "omega_1": 0.04, "thermalized": True}
        ad_th = AblationModel3Adapter(cfg_base, eps_mis=0.0, omega_1=0.04, thermalized=True)
        lvls_th = make_levels(ad_th.eval_score_scalar(ad_th.X_0))
        reps_gt_th = _run_cached_batch(
            pool, CKPT_DIR / "ab3_therm_gt_om0.04.json",
            ad_kw_th, "CSS_Oracle", {"m_init": 768, "levels": lvls_th}, [1860 + r for r in range(48)], tier="exploratory",
        )
        p_gt_th = float(np.mean([r["p_hat"] for r in reps_gt_th]))
        w_gt_th = float(np.mean([r["p_plus_hat"] for r in reps_gt_th])) / p_gt_th

        reps_ams_th = _run_cached_batch(
            pool, CKPT_DIR / "ab3_therm_om0.04_AMS.json",
            ad_kw_th, "AMS_surr", {"m_init": 160, "levels": lvls_th}, [46000 + r for r in range(R)],
        )
        c_ams_th = float(np.mean([r["total_force_evals"] for r in reps_ams_th]))
        m_cgs_th = _calibrate_budget(pool, ad_kw_th, "CGS_surr", 4100, c_ams_th, lvls_th, pilot_seeds)
        m_iows_th = _calibrate_budget(pool, ad_kw_th, "IOWS_surr", 240, c_ams_th, lvls_th, pilot_seeds)
        m_css_th = _calibrate_budget(pool, ad_kw_th, "CSS_Oracle", 310, c_ams_th, lvls_th, pilot_seeds)

        reps_cgs_th = _run_cached_batch(
            pool, CKPT_DIR / "ab3_therm_om0.04_CGS.json",
            ad_kw_th, "CGS_surr", {"m_init": m_cgs_th, "levels": lvls_th}, [46100 + r for r in range(R)],
        )
        reps_iows_th = _run_cached_batch(
            pool, CKPT_DIR / "ab3_therm_om0.04_IOWS.json",
            ad_kw_th, "IOWS_surr", {"m_init": m_iows_th, "levels": lvls_th}, [46200 + r for r in range(R)],
        )
        reps_css_th = _run_cached_batch(
            pool, CKPT_DIR / "ab3_therm_om0.04_CSS.json",
            ad_kw_th, "CSS_Oracle", {"m_init": m_css_th, "levels": lvls_th}, [46300 + r for r in range(R)],
        )
        s_ams_th = _summarize(reps_ams_th, p_gt_th, w_gt_th, c_ams_th, boot_seed=2500)
        s_cgs_th = _summarize(reps_cgs_th, p_gt_th, w_gt_th, c_ams_th, boot_seed=2501)
        s_iows_th = _summarize(reps_iows_th, p_gt_th, w_gt_th, c_ams_th, boot_seed=2502)
        s_css_th = _summarize(reps_css_th, p_gt_th, w_gt_th, c_ams_th, boot_seed=2503)
        for sm in (s_ams_th, s_cgs_th, s_iows_th, s_css_th):
            tracker.add_compute(sde_steps=sm["total_steps"], force_evals=sm["total_force_evals_sum"])
        ab3_therm = {
            "omega_1": 0.04,
            "thermalized": True,
            "p_gt": p_gt_th,
            "w_plus_gt": w_gt_th,
            "C_ams": c_ams_th,
            "pca_hijacking_diag": ab3_rows[-1]["pca_hijacking_diag"]["thermalized"],
            "AMS_surr": s_ams_th,
            "CGS_surr": s_cgs_th,
            "IOWS_surr": s_iows_th,
            "CSS_Oracle": s_css_th,
        }
        print(
            f"  [Ab3 Thermalized omega_1=0.04] p={p_gt_th:.3e} w+={w_gt_th:.4f} | "
            f"|<v1,ey>|={ab3_therm['pca_hijacking_diag']['mean_abs_dot_ey']:.3f} |<v1,ez1>|={ab3_therm['pca_hijacking_diag']['mean_abs_dot_ez1']:.3f} | "
            f"miss+: CGS={s_cgs_th['miss_plus_freq']:.3f}, AMS={s_ams_th['miss_plus_freq']:.3f}, "
            f"IOWS={s_iows_th['miss_plus_freq']:.3f}, CSS={s_css_th['miss_plus_freq']:.3f}",
            flush=True,
        )

        out = {
            "schema_version": "1.0.0",
            "R": R,
            "base_condition": "M3_Early_Ext",
            "ablation1_misspecification": ab1_rows,
            "ablation2_hyperparameters": {"n_strata_sweep": ab2_strata, "alpha_uniform_sweep": ab2_alpha},
            "ablation3_floppy_bath_failure": ab3_rows,
            "ablation3_thermalized_om004": ab3_therm,
        }
        with OUT_JSON.open("w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        tracker.extra_metrics = {"ab1_eps085_iows_miss": ab1_rows[-1]["IOWS_surr"]["miss_plus_freq"], "ab3_om004_iows_miss": ab3_rows[-1]["IOWS_surr"]["miss_plus_freq"]}
        print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
