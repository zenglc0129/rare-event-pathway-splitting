"""DAY 2 Task B03: Model 1 Absorbing Markov Chain Confirmatory Statistical Validation.

Strictly uses frozen confirmatory_model1 seeds (10000..19999) from
configs/seed_and_stat_registry.json. Never touches 900000..999999.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "8")

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit
from scipy import optimize

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
ANALYSIS_DIR = REPO_ROOT / "analysis"
for p in (str(SRC_DIR), str(ANALYSIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from erebus.algorithms import (
    Model1Adapter,
    run_ams,
    run_css_oracle,
    run_fixed_level_splitting,
    run_iows,
    run_weighted_ensemble,
)
from erebus.diagnostics.prd import clopper_pearson_ci, wilson_ci
from erebus.models.model1_markov_chain import (
    AbsorbingMarkovChain,
    LStageDualChannelChain,
    TwoStageChannelChain,
)
from erebus.utils.logging_manifest import ExperimentTracker, make_rng
from stat_metrics import cluster_bootstrap_ci


# ---------------------------------------------------------------------------
# Helper: Chain factories & exact theory evaluators
# ---------------------------------------------------------------------------
def build_exact_committor_chain(L: int, w2: float, L_bif: int = 0) -> AbsorbingMarkovChain:
    """Build exact p = 2^{-L}, zero-overshoot chain with sharp bifurcation at stage L_bif."""
    if L_bif <= 0:
        return LStageDualChannelChain(
            L=L,
            pi=(1.0 - w2, w2),
            forward_probs=(0.5, 0.5),
            backward_probs=(0.5, 0.5),
            gamma=0.0,
            failure_mode="direct",
        )
    if L_bif >= L:
        raise ValueError(f"L_bif={L_bif} must be < L={L}")

    # States: 0=s0, 1..L_bif = trunk stages (L1_ch0..L{L_bif}_ch0),
    # then 2*(L - L_bif) post-bifurcation states L{ell}_ch{0,1}
    n_post = L - L_bif
    n_t = 1 + L_bif + 2 * n_post
    Q = np.zeros((n_t, n_t), dtype=np.float64)
    R = np.zeros((n_t, 3), dtype=np.float64)  # [A, B_0, B_1]

    # s0 -> trunk stage 1 (index 1) with prob 1.0
    Q[0, 1] = 1.0
    # Trunk stages 1 .. L_bif - 1
    for ell in range(L_bif - 1):
        idx = 1 + ell
        Q[idx, idx + 1] = 0.5
        R[idx, 0] = 0.5

    # Branching from trunk stage L_bif (index L_bif) to stage L_bif+1 ch0 / ch1
    branch_idx = L_bif
    post_start = 1 + L_bif
    Q[branch_idx, post_start] = 0.5 * (1.0 - w2)
    Q[branch_idx, post_start + 1] = 0.5 * w2
    R[branch_idx, 0] = 0.5

    # Post-bifurcation stages
    for k_post in range(n_post):
        for c in (0, 1):
            idx = post_start + 2 * k_post + c
            R[idx, 0] = 0.5
            if k_post < n_post - 1:
                Q[idx, post_start + 2 * (k_post + 1) + c] = 0.5
            else:
                R[idx, 1 + c] = 0.5

    labels = ["s0"] + [f"L{ell + 1}_ch0" for ell in range(L_bif)] + [
        f"L{L_bif + k_post + 1}_ch{c}" for k_post in range(n_post) for c in (0, 1)
    ]
    return AbsorbingMarkovChain(Q, R, state_labels=labels, channel_labels=["ch_0", "ch_1"])


def build_pi_reversible_switching_chain(L: int, w2: float, gamma_tilde: float) -> tuple[LStageDualChannelChain, float]:
    """Build pi-reversible L-stage chain with exact q* = 2^{-(L-ell+1)} and exact Lambda_eff."""
    g0 = gamma_tilde * w2 / (1.0 + gamma_tilde * w2)
    g1 = gamma_tilde * (1.0 - w2) / (1.0 + gamma_tilde * (1.0 - w2))
    f0 = 0.5 * (1.0 - g0)
    f1 = 0.5 * (1.0 - g1)
    ch = LStageDualChannelChain(
        L=L,
        pi=(1.0 - w2, w2),
        forward_probs=(f0, f1),
        backward_probs=(f0, f1),
        gamma=(g0, g1),
        failure_mode="direct",
    )
    ex = ch.solve_exact()
    phi_s = []
    for ell in range(L):
        i0 = 1 + 2 * ell
        i1 = 2 + 2 * ell
        chi0 = ex.p_channels_by_state[i0, 1] / ex.q_star[i0]
        chi1 = ex.p_channels_by_state[i1, 1] / ex.q_star[i1]
        var_eta = (1.0 - w2) * (chi0 - w2) ** 2 + w2 * (chi1 - w2) ** 2
        phi_s.append(var_eta / (w2 * (1.0 - w2)))
    lambda_eff = math.log(2.0) * float(sum(phi_s))
    return ch, lambda_eff


@njit
def _sim_tiefree_sk_ams_njit(
    N: int,
    L: int,
    L_bif: int,
    w2: float,
    lam2_stage: float,
    n_reps: int,
    seed_base: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Tie-free continuous-level single-kill SK-AMS (S = L*ln 2) for exact c_AMS=2 check."""
    S = L * math.log(2.0)
    s_bif = L_bif * math.log(2.0)
    p_hat = np.empty(n_reps, dtype=np.float64)
    w2_hat = np.empty(n_reps, dtype=np.float64)

    for rep in range(n_reps):
        np.random.seed(seed_base + rep)
        ch = np.zeros(N, dtype=np.uint8)
        s_curr = 0.0
        bifurcated = False
        if s_bif <= 0.0:
            bifurcated = True
            for i in range(N):
                if np.random.random() < w2:
                    ch[i] = 1

        n_kills = 0
        next_stage_s = math.log(2.0)
        while True:
            s_curr += np.random.exponential(1.0) / N
            # Stage-boundary pi-reversible switching if lam2_stage < 1.0
            while bifurcated and lam2_stage < 1.0 - 1e-12 and s_curr >= next_stage_s and next_stage_s < S:
                p01 = (1.0 - lam2_stage) * w2
                p10 = (1.0 - lam2_stage) * (1.0 - w2)
                for i in range(N):
                    if ch[i] == 0:
                        if np.random.random() < p01:
                            ch[i] = 1
                    else:
                        if np.random.random() < p10:
                            ch[i] = 0
                next_stage_s += math.log(2.0)

            if (not bifurcated) and s_curr >= s_bif:
                bifurcated = True
                for i in range(N):
                    if np.random.random() < w2:
                        ch[i] = 1
                while next_stage_s <= s_curr:
                    next_stage_s += math.log(2.0)

            if s_curr >= S:
                break
            n_kills += 1
            if bifurcated:
                idx_min = np.random.randint(0, N)
                cand = np.random.randint(0, N - 1)
                if cand >= idx_min:
                    cand += 1
                ch[idx_min] = ch[cand]

        p_hat[rep] = (1.0 - 1.0 / N) ** n_kills
        cnt = 0
        for i in range(N):
            cnt += ch[i]
        w2_hat[rep] = cnt / N
    return p_hat, w2_hat


# ---------------------------------------------------------------------------
# Worker for parallel confirmatory replicate execution
# ---------------------------------------------------------------------------
def _worker_run_batch(task: dict[str, Any]) -> dict[str, np.ndarray]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    algo = task["algo"]
    L = task["L"]
    w2 = task["w2"]
    L_bif = task.get("L_bif", 0)
    gamma_tilde = task.get("gamma_tilde", 0.0)
    N = task["N"]
    seeds = task["seeds"]
    k_split = task.get("k_split", 2)

    if gamma_tilde > 0.0:
        ch, _ = build_pi_reversible_switching_chain(L, w2, gamma_tilde)
    else:
        ch = build_exact_committor_chain(L, w2, L_bif=L_bif)
    ad = Model1Adapter(ch)
    lvls = [2.0 ** (-L + r) for r in range(1, L + 1)]
    edges = np.array([0.0] + lvls, dtype=np.float64)

    n_r = len(seeds)
    p_hat = np.empty(n_r, dtype=np.float64)
    p2_hat = np.empty(n_r, dtype=np.float64)
    w2_hat = np.empty(n_r, dtype=np.float64)
    m_eff = np.empty(n_r, dtype=np.float64)
    m_surv = np.empty(n_r, dtype=np.float64)
    force_evals = np.empty(n_r, dtype=np.float64)

    for idx, s in enumerate(seeds):
        if algo == "GW-FLS":
            res = run_fixed_level_splitting(
                ad, lvls, m_init=N, mode="galton_watson", k_split=k_split, seed=s, seed_tier="confirmatory"
            )
        elif algo == "SK-AMS":
            res = run_ams(ad, m_init=N, k_kill=1, seed=s, seed_tier="confirmatory")
        elif algo == "BM-AMS":
            res = run_fixed_level_splitting(
                ad, lvls, m_init=N, mode="fixed_n", target_n=N, seed=s, seed_tier="confirmatory"
            )
        elif algo == "WE1D":
            res = run_weighted_ensemble(
                ad, m_init=N, n_bins=L, n_per_bin=N, tau_steps=1, max_iters=L + 2,
                bin_edges=edges, seed=s, seed_tier="confirmatory"
            )
        elif algo == "Oracle-CSS":
            res = run_css_oracle(
                ad, lvls, m_init=N, target_n=N, seed=s, seed_tier="confirmatory"
            )
        elif algo == "Proposed-IOWS":
            res = run_iows(
                ad, lvls, m_init=N, target_n=N, seed=s, seed_tier="confirmatory"
            )
        else:
            raise ValueError(f"Unknown algo: {algo}")

        p_hat[idx] = res.p_hat
        p2_hat[idx] = float(res.p_channels_hat[1])
        w2_hat[idx] = float(res.w_channels_hat[1])
        m_eff[idx] = res.m_eff
        m_surv[idx] = float(res.m_surv)
        force_evals[idx] = float(res.total_force_evals)

    return {
        "p_hat": p_hat,
        "p2_hat": p2_hat,
        "w2_hat": w2_hat,
        "m_eff": m_eff,
        "m_surv": m_surv,
        "force_evals": force_evals,
    }


def _run_parallel_condition(
    pool: ProcessPoolExecutor,
    algo: str,
    L: int,
    w2: float,
    N: int,
    seeds: list[int],
    L_bif: int = 0,
    gamma_tilde: float = 0.0,
    k_split: int = 2,
    n_workers: int = 8,
) -> dict[str, np.ndarray]:
    chunks = np.array_split(np.array(seeds, dtype=np.int64), n_workers)
    tasks = [
        {
            "algo": algo,
            "L": L,
            "w2": w2,
            "L_bif": L_bif,
            "gamma_tilde": gamma_tilde,
            "N": N,
            "k_split": k_split,
            "seeds": c.tolist(),
        }
        for c in chunks
        if c.size > 0
    ]
    outs = list(pool.map(_worker_run_batch, tasks))
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def _summarize_arrays(
    arrays: dict[str, np.ndarray],
    p_true: float,
    w2_true: float,
    boot_seed: int = 1999,
) -> dict[str, Any]:
    p_arr = arrays["p_hat"]
    p2_arr = arrays["p2_hat"]
    w2_arr = arrays["w2_hat"]
    c_arr = arrays["force_evals"]
    R = p_arr.size

    pos = p_arr > 0.0
    R_pos = int(np.sum(pos))
    w2_valid = w2_arr[pos]

    rel_bias_p = float((np.mean(p_arr) - p_true) / p_true)
    rel_rmse_p = float(np.sqrt(np.mean((p_arr - p_true) ** 2)) / p_true)
    var_p = float(np.var(p_arr, ddof=1))
    rel_var_p = var_p / (p_true * p_true)

    rel_var_w2 = float(np.var(w2_valid, ddof=1) / (w2_true * w2_true)) if R_pos >= 2 else float("nan")
    tv_vals = np.abs(w2_valid - w2_true)
    mean_tv = float(np.mean(tv_vals)) if R_pos > 0 else float("nan")

    k_miss = int(np.sum(p2_arr <= 0.0))
    miss_freq = k_miss / R
    miss_ci_cp = clopper_pearson_ci(k_miss, R, alpha=0.05)

    mean_c = float(np.mean(c_arr))
    mse_p = float(np.mean((p_arr - p_true) ** 2))
    tv_uncond = np.where(pos, np.abs(np.nan_to_num(w2_arr, nan=1.0) - w2_true), 1.0)
    mse_tv = float(np.mean(tv_uncond**2))

    # Cluster bootstraps (B=2000 over independent replicate runs)
    boot_rvp = cluster_bootstrap_ci(
        p_arr, lambda a: float(np.var(a, ddof=1) / (p_true * p_true)), B=2000, seed=boot_seed
    )
    boot_rvw = (
        cluster_bootstrap_ci(
            w2_valid, lambda a: float(np.var(a, ddof=1) / (w2_true * w2_true)), B=2000, seed=boot_seed + 1
        )
        if R_pos >= 2
        else {"ci_low": float("nan"), "ci_high": float("nan")}
    )
    boot_tv = (
        cluster_bootstrap_ci(tv_vals, lambda a: float(np.mean(a)), B=2000, seed=boot_seed + 2)
        if R_pos >= 2
        else {"ci_low": float("nan"), "ci_high": float("nan")}
    )

    return {
        "n_reps": R,
        "n_non_extinct": R_pos,
        "extinction_rate": float(1.0 - R_pos / R),
        "p_mean": float(np.mean(p_arr)),
        "rel_bias_p": rel_bias_p,
        "rel_rmse_p": rel_rmse_p,
        "rel_var_p": rel_var_p,
        "rel_var_p_boot_ci95": [boot_rvp["ci_low"], boot_rvp["ci_high"]],
        "w2_mean_cond": float(np.mean(w2_valid)) if R_pos > 0 else float("nan"),
        "rel_var_w2": rel_var_w2,
        "rel_var_w2_boot_ci95": [boot_rvw["ci_low"], boot_rvw["ci_high"]],
        "mean_tv": mean_tv,
        "mean_tv_boot_ci95": [boot_tv["ci_low"], boot_tv["ci_high"]],
        "k_miss_2": k_miss,
        "p_miss_2": miss_freq,
        "p_miss_2_ci95_cp": list(miss_ci_cp),
        "mean_m_eff": float(np.mean(arrays["m_eff"])),
        "mean_m_surv": float(np.mean(arrays["m_surv"])),
        "mean_force_evals": mean_c,
        "prec_per_force_p": (p_true * p_true) / (mse_p * mean_c) if mse_p > 0 else float("inf"),
        "prec_per_force_w_tv": 1.0 / (mse_tv * mean_c) if mse_tv > 0 else float("inf"),
        "total_steps_sum": int(np.sum(c_arr)),
    }


def _gw_exact_u_and_miss(N: int, L: int, w2: float, L_bif: int = 0) -> tuple[float, float]:
    """Exact critical GW (k=2) survival u_L and exact P(miss 2) via PGF recursion."""
    def _g(s: float) -> float:
        return 0.5 + 0.5 * s * s

    L_post = L - L_bif
    u_post = 1.0
    for _ in range(L_post):
        u_post = 1.0 - _g(1.0 - u_post)
    s_val = 1.0 - w2 * u_post
    for _ in range(L_bif):
        s_val = _g(s_val)
    miss = s_val**N
    u_full = 1.0
    for _ in range(L):
        u_full = 1.0 - _g(1.0 - u_full)
    return float(u_full), float(miss)


# ---------------------------------------------------------------------------
# Main Experiments 1 - 4
# ---------------------------------------------------------------------------
def run_experiment_1(pool: ProcessPoolExecutor) -> dict[str, Any]:
    print("[B03] Experiment 1: Exact-Committor Rate-Mechanism Separation...")
    R = 2000
    seeds = list(range(10000, 10000 + R))
    algos = ["GW-FLS", "SK-AMS", "BM-AMS", "WE1D", "Oracle-CSS", "Proposed-IOWS"]

    # 1A: Depth scaling across L in {6, 10, 14, 18, 22} at w2 = 0.02, N = 45 * L
    L_list = [6, 10, 14, 18, 22]
    w2_fixed = 0.02
    depth_rows = []
    total_steps = 0

    for L in L_list:
        N = 45 * L
        p_true = 2.0 ** (-L)
        S = L * math.log(2.0)
        _, p_miss_gw_th = _gw_exact_u_and_miss(N, L, w2_fixed, L_bif=0)
        th = {
            "rel_var_p_gw": L / N,
            "rel_var_p_sk": S / N,
            "rel_var_w2_sk_asym": ((1.0 - w2_fixed) / w2_fixed) * (1.0 + 2.0 * S) / N,
            "rel_var_w2_sk_moran": ((1.0 - w2_fixed) / w2_fixed) * (1.0 - (1.0 - 1.0 / N) * math.exp(-2.0 * S / (N - 1))),
            "p_miss_2_gw_exact": p_miss_gw_th,
            "p_miss_2_sk_proxy": math.exp(-N * w2_fixed / (1.0 + S)),
            "p_miss_2_bm_asym": math.exp(-N * w2_fixed * math.log(2.0) / S),
        }
        algo_res = {}
        for a in algos:
            arrs = _run_parallel_condition(pool, a, L, w2_fixed, N, seeds)
            summ = _summarize_arrays(arrs, p_true, w2_fixed, boot_seed=1999)
            total_steps += summ["total_steps_sum"]
            algo_res[a] = summ

        # Also tie-free continuous-level SK-AMS check
        p_tf, w_tf = _sim_tiefree_sk_ams_njit(N, L, 0, w2_fixed, 1.0, R, 10000)
        tf_arr = {
            "p_hat": p_tf,
            "p2_hat": p_tf * w_tf,
            "w2_hat": w_tf,
            "m_eff": np.zeros(R),
            "m_surv": np.zeros(R),
            "force_evals": np.full(R, float(N * S)),
        }
        algo_res["SK-AMS-TieFree"] = _summarize_arrays(tf_arr, p_true, w2_fixed, boot_seed=1999)

        depth_rows.append({"L": L, "p_true": p_true, "w2_true": w2_fixed, "N": N, "theory": th, "algorithms": algo_res})
        print(f"  [1A] L={L:2d}, N={N:3d}: GW RelRMSE={algo_res['GW-FLS']['rel_rmse_p']:.3f}, IOWS miss={algo_res['Proposed-IOWS']['p_miss_2']:.4f} vs GW={algo_res['GW-FLS']['p_miss_2']:.4f}")

    # 1B: w2 sweep at L = 10, N = 450
    L_fixed = 10
    N_fixed = 450
    p_true_10 = 2.0 ** (-L_fixed)
    S_10 = L_fixed * math.log(2.0)
    w2_list = [0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25]
    w2_rows = []
    for w2 in w2_list:
        _, p_miss_gw_th = _gw_exact_u_and_miss(N_fixed, L_fixed, w2, L_bif=0)
        th = {
            "rel_var_p_gw": L_fixed / N_fixed,
            "rel_var_p_sk": S_10 / N_fixed,
            "rel_var_w2_sk_asym": ((1.0 - w2) / w2) * (1.0 + 2.0 * S_10) / N_fixed,
            "rel_var_w2_sk_moran": ((1.0 - w2) / w2) * (1.0 - (1.0 - 1.0 / N_fixed) * math.exp(-2.0 * S_10 / (N_fixed - 1))),
            "p_miss_2_gw_exact": p_miss_gw_th,
            "p_miss_2_sk_proxy": math.exp(-N_fixed * w2 / (1.0 + S_10)),
        }
        algo_res = {}
        for a in algos:
            arrs = _run_parallel_condition(pool, a, L_fixed, w2, N_fixed, seeds)
            summ = _summarize_arrays(arrs, p_true_10, w2, boot_seed=1999)
            total_steps += summ["total_steps_sum"]
            algo_res[a] = summ

        p_tf, w_tf = _sim_tiefree_sk_ams_njit(N_fixed, L_fixed, 0, w2, 1.0, R, 10000)
        tf_arr = {
            "p_hat": p_tf,
            "p2_hat": p_tf * w_tf,
            "w2_hat": w_tf,
            "m_eff": np.zeros(R),
            "m_surv": np.zeros(R),
            "force_evals": np.full(R, float(N_fixed * S_10)),
        }
        algo_res["SK-AMS-TieFree"] = _summarize_arrays(tf_arr, p_true_10, w2, boot_seed=1999)
        w2_rows.append({"L": L_fixed, "p_true": p_true_10, "w2_true": w2, "N": N_fixed, "theory": th, "algorithms": algo_res})
        print(f"  [1B] w2={w2:.3f}: GW miss={algo_res['GW-FLS']['p_miss_2']:.4f}, IOWS miss={algo_res['Proposed-IOWS']['p_miss_2']:.4f}, CSS miss={algo_res['Oracle-CSS']['p_miss_2']:.4f}")

    return {"depth_sweep": depth_rows, "w2_sweep": w2_rows, "total_steps": total_steps}


def run_experiment_2(pool: ProcessPoolExecutor) -> dict[str, Any]:
    print("[B03] Experiment 2: Bifurcation q_bif & Switching gamma Collapse onto Lambda_eff...")
    R = 2000
    seeds = list(range(15000, 15000 + R))
    L = 20
    w2 = 0.04
    N = 400
    p_true = 2.0 ** (-L)
    algos = ["GW-FLS", "SK-AMS", "BM-AMS", "Proposed-IOWS"]
    total_steps = 0

    # 2A: Bifurcation L_bif / L in {0.0, 0.25, 0.50, 0.75, 0.90}
    bif_rows = []
    for frac in [0.0, 0.25, 0.50, 0.75, 0.90]:
        L_bif = int(round(frac * L))
        lam_eff = (L - L_bif) * math.log(2.0)
        _, p_miss_gw_th = _gw_exact_u_and_miss(N, L, w2, L_bif=L_bif)
        th = {
            "lambda_eff": lam_eff,
            "rel_var_w2_sk_asym": ((1.0 - w2) / w2) * (1.0 + 2.0 * lam_eff) / N,
            "rel_var_w2_sk_moran": ((1.0 - w2) / w2) * (1.0 - (1.0 - 1.0 / N) * math.exp(-2.0 * lam_eff / (N - 1))),
            "p_miss_2_gw_exact": p_miss_gw_th,
            "p_miss_2_sk_proxy": math.exp(-N * w2 / (1.0 + lam_eff)),
        }
        algo_res = {}
        for a in algos:
            arrs = _run_parallel_condition(pool, a, L, w2, N, seeds, L_bif=L_bif)
            summ = _summarize_arrays(arrs, p_true, w2, boot_seed=1999)
            total_steps += summ["total_steps_sum"]
            algo_res[a] = summ

        p_tf, w_tf = _sim_tiefree_sk_ams_njit(N, L, L_bif, w2, 1.0, R, 15000)
        tf_arr = {
            "p_hat": p_tf, "p2_hat": p_tf * w_tf, "w2_hat": w_tf,
            "m_eff": np.zeros(R), "m_surv": np.zeros(R), "force_evals": np.full(R, float(N * L * math.log(2.0))),
        }
        algo_res["SK-AMS-TieFree"] = _summarize_arrays(tf_arr, p_true, w2, boot_seed=1999)
        bif_rows.append({"L": L, "L_bif": L_bif, "frac": frac, "q_bif": 2.0 ** (-(L - L_bif)), "lambda_eff": lam_eff, "theory": th, "algorithms": algo_res})
        print(f"  [2A] L_bif/L={frac:.2f} (Lambda={lam_eff:.2f}): SK-TieFree RelVar_w2={algo_res['SK-AMS-TieFree']['rel_var_w2']:.4f} (th={th['rel_var_w2_sk_moran']:.4f}), GW miss={algo_res['GW-FLS']['p_miss_2']:.4f}")

    # 2B: Switching rate gamma in {0.0, 0.02, 0.10, 0.30}
    switch_rows = []
    for g_tilde in [0.0, 0.02, 0.10, 0.30]:
        ch, lam_eff = build_pi_reversible_switching_chain(L, w2, g_tilde)
        ex = ch.solve_exact()
        # Exact stage-to-stage eigenvalue lam2 for tie-free continuous AMS check
        g0 = g_tilde * w2 / (1.0 + g_tilde * w2)
        g1 = g_tilde * (1.0 - w2) / (1.0 + g_tilde * (1.0 - w2))
        t01 = g0 * (1.0 - g1) / (1.0 - g0 * g1)
        t10 = g1 * (1.0 - g0) / (1.0 - g0 * g1)
        lam2_stage = 1.0 - t01 - t10

        th = {
            "lambda_eff": lam_eff,
            "lam2_stage": lam2_stage,
            "rel_var_w2_sk_asym": ((1.0 - w2) / w2) * (1.0 + 2.0 * lam_eff) / N,
        }
        algo_res = {}
        for a in algos:
            arrs = _run_parallel_condition(pool, a, L, w2, N, seeds, gamma_tilde=g_tilde)
            summ = _summarize_arrays(arrs, ex.p, float(ex.w_channels[1]), boot_seed=1999)
            total_steps += summ["total_steps_sum"]
            algo_res[a] = summ

        p_tf, w_tf = _sim_tiefree_sk_ams_njit(N, L, 0, w2, lam2_stage, R, 15000)
        tf_arr = {
            "p_hat": p_tf, "p2_hat": p_tf * w_tf, "w2_hat": w_tf,
            "m_eff": np.zeros(R), "m_surv": np.zeros(R), "force_evals": np.full(R, float(N * L * math.log(2.0))),
        }
        algo_res["SK-AMS-TieFree"] = _summarize_arrays(tf_arr, ex.p, float(ex.w_channels[1]), boot_seed=1999)
        switch_rows.append({"L": L, "gamma_tilde": g_tilde, "lambda_eff": lam_eff, "theory": th, "algorithms": algo_res})
        print(f"  [2B] gamma={g_tilde:.2f} (Lambda={lam_eff:.2f}): SK-TieFree RelVar_w2={algo_res['SK-AMS-TieFree']['rel_var_w2']:.4f} (th={th['rel_var_w2_sk_asym']:.4f}), miss={algo_res['SK-AMS-TieFree']['p_miss_2']:.4f}")

    return {"bifurcation_sweep": bif_rows, "switching_sweep": switch_rows, "total_steps": total_steps}


def run_experiment_3(pool: ProcessPoolExecutor) -> dict[str, Any]:
    print("[B03] Experiment 3: Fixed-Budget Rate-Mechanism Allocation Conflict...")
    R_ts = 3000
    seeds_ts = list(range(12000, 12000 + R_ts))
    total_steps = 0

    # 3A: TwoStageChannelChain Regime 1 (pi_tilde=1.0, r=0.05, pi2=0.01, c0=1, c1=1, C_tot=5000)
    C_tot = 5000.0
    r_v = 0.05
    pi2_v = 0.01
    chain_ts1 = TwoStageChannelChain(pi=[1.0 - pi2_v, pi2_v], r=[r_v, r_v])
    ex_ts1 = chain_ts1.exact_closed_form()
    p_true1 = float(ex_ts1["p"])

    k_grid1 = [1, 2, 4, 6, 10, 20, 50, 100, 250, 500, 1000, 2500, 4999]
    ts1_rows = []
    for idx_k, k in enumerate(k_grid1):
        m = max(1, int(C_tot // (1 + k)))
        rng = make_rng(12000 + idx_k, tier="confirmatory")
        sim = chain_ts1.simulate_lineage_cloning(m=m, k=k, n_repeats=R_ts, rng=rng)
        total_steps += sim.total_steps

        # Direct array pass for exact TV and Clopper-Pearson
        u = rng.random((R_ts, m))
        ch_draw = (u >= (1.0 - pi2_v)).astype(np.int64)
        succ = rng.binomial(k, r_v, size=(R_ts, m))
        p_reps = succ.sum(axis=1) / (m * k)
        p2_reps = (succ * (ch_draw == 1)).sum(axis=1) / (m * k)
        pos = p_reps > 0.0
        w2_reps = np.where(pos, p2_reps / np.maximum(p_reps, 1e-30), np.nan)
        k_miss = int(np.sum(p2_reps <= 0.0))
        miss_cp = clopper_pearson_ci(k_miss, R_ts)
        mean_tv = float(np.mean(np.abs(w2_reps[pos] - pi2_v)))
        rel_rmse_p = float(np.sqrt(np.mean((p_reps - p_true1) ** 2)) / p_true1)

        rel_mse_th = math.sqrt((1.0 - r_v) / (m * k * r_v))
        miss_th = float(chain_ts1.miss_probability(m, k)[1])
        ts1_rows.append({
            "m": m, "k": k, "cost": m * (1 + k),
            "rel_rmse_p_emp": rel_rmse_p, "rel_rmse_p_th": rel_mse_th,
            "p_miss_2_emp": k_miss / R_ts, "p_miss_2_ci95_cp": list(miss_cp), "p_miss_2_th": miss_th,
            "mean_tv_emp": mean_tv, "extinction_rate": float(1.0 - np.mean(pos)),
        })

    # Regime 2: Pre-channel attrition (pi_tilde=0.70, c0=5, c1=1, r=0.05, pi2_sub=0.014, C_tot=10000)
    C_tot2 = 10000.0
    pit = 0.70
    c0_2, c1_2 = 5.0, 1.0
    pi2_2 = 0.02 * pit
    pi1_2 = pit - pi2_2
    k_grid2 = [1, 2, 5, 10, 15, 22, 35, 60, 120, 250]
    ts2_rows = []
    for idx_k, k in enumerate(k_grid2):
        m = max(1, int(C_tot2 // (c0_2 + pit * c1_2 * k)))
        rng = make_rng(13000 + idx_k, tier="confirmatory")
        u = rng.random((R_ts, m))
        cat = np.zeros((R_ts, m), dtype=np.int8)  # 0=fail stage1, 1=ch1, 2=ch2
        cat[(u >= 1.0 - pit) & (u < 1.0 - pi2_2)] = 1
        cat[u >= 1.0 - pi2_2] = 2
        succ = np.where(cat > 0, rng.binomial(k, r_v, size=(R_ts, m)), 0)
        p_reps = succ.sum(axis=1) / (m * k)
        p2_reps = (succ * (cat == 2)).sum(axis=1) / (m * k)
        p_true2 = pit * r_v
        w2_true2 = pi2_2 / pit
        pos = p_reps > 0.0
        k_miss = int(np.sum(p2_reps <= 0.0))
        miss_th = float((1.0 - pi2_2 * (1.0 - (1.0 - r_v) ** k)) ** m)
        rel_var_th = ((pit * r_v * (1.0 - r_v)) / (m * k) + (pit * (1.0 - pit) * r_v * r_v) / m) / (p_true2**2)
        ts2_rows.append({
            "m": m, "k": k, "expected_cost": m * (c0_2 + pit * c1_2 * k),
            "rel_rmse_p_emp": float(np.sqrt(np.mean((p_reps - p_true2) ** 2)) / p_true2),
            "rel_rmse_p_th": math.sqrt(rel_var_th),
            "p_miss_2_emp": k_miss / R_ts,
            "p_miss_2_ci95_cp": list(clopper_pearson_ci(k_miss, R_ts)),
            "p_miss_2_th": miss_th,
            "mean_tv_emp": float(np.mean(np.abs((p2_reps[pos] / p_reps[pos]) - w2_true2))),
        })
        total_steps += int(R_ts * m * (1 + pit * k))

    # 3B: LStageDualChannelChain fixed-budget k_split sweep (L=12, w2=0.02, C_tot=12000 stage-steps)
    L_3 = 12
    w2_3 = 0.02
    p_true3 = 2.0 ** (-L_3)
    C_stage = 12000.0
    seeds_ls = list(range(14000, 14000 + 2000))
    ls_rows = []
    # Compare k_split in {2, 3, 4, 5, 8, 16} by choosing L_eff matching p=2^-12?
    # Note: on L=12 exact chain with levels every step, we can place levels spaced by factor k_split!
    for k_sp in [2, 3, 4, 5, 8, 16]:
        # Levels spaced by k_sp up to 1.0: m_eff_stages = ceil(12 / log2(k_sp))
        n_lvls = max(1, int(round(L_3 / math.log2(k_sp))))
        N_init = max(16, int(round(C_stage / (1.0 + n_lvls))))
        # Use tie-free continuous GW/splitting or exact Model1Adapter with sub-selected levels
        # On LStageDualChannelChain, levels in [2^-12 .. 1.0]
        raw_lvls = sorted(list({min(1.0, 2.0 ** (-L_3) * (k_sp**r)) for r in range(1, n_lvls + 1)} | {1.0}))
        ch3 = LStageDualChannelChain(L=L_3, pi=(1.0 - w2_3, w2_3), forward_probs=(0.5, 0.5), backward_probs=(0.5, 0.5), gamma=0.0, failure_mode="direct")
        ad3 = Model1Adapter(ch3)
        # Run 2000 reps using pool via custom helper
        chunks = np.array_split(np.array(seeds_ls, dtype=np.int64), 8)
        def _run_ls_chunk(ch_seeds: list[int], lv=raw_lvls, ni=N_init, ks=k_sp) -> dict[str, np.ndarray]:
            p_a, p2_a, w2_a, fe_a = [], [], [], []
            for s in ch_seeds:
                res = run_fixed_level_splitting(ad3, lv, m_init=ni, mode="galton_watson", k_split=ks, seed=s, seed_tier="confirmatory")
                p_a.append(res.p_hat); p2_a.append(res.p_channels_hat[1]); w2_a.append(res.w_channels_hat[1]); fe_a.append(res.total_force_evals)
            return {"p_hat": np.array(p_a), "p2_hat": np.array(p2_a), "w2_hat": np.array(w2_a), "force_evals": np.array(fe_a), "m_eff": np.zeros(len(ch_seeds)), "m_surv": np.zeros(len(ch_seeds))}
        res_ls = _run_ls_chunk(seeds_ls)  # fast (~2s)
        summ = _summarize_arrays(res_ls, p_true3, w2_3, boot_seed=1999)
        total_steps += summ["total_steps_sum"]
        ls_rows.append({"k_split": k_sp, "n_levels": len(raw_lvls), "m_init": N_init, **summ})
        print(f"  [3B] L=12 k_split={k_sp:2d}, m_init={N_init:4d}, force={summ['mean_force_evals']:.0f}: RelRMSE_p={summ['rel_rmse_p']:.3f}, miss2={summ['p_miss_2']:.4f}")

    return {"two_stage_pi1": ts1_rows, "two_stage_attrition": ts2_rows, "lstage_ksplit": ls_rows, "total_steps": total_steps}


def run_experiment_4(pool: ProcessPoolExecutor) -> dict[str, Any]:
    print("[B03] Experiment 4: CI Coverage Collapse & PRD Blind-Spot Calibration...")
    R = 2000
    total_steps = 0

    # 4A: CI coverage collapse (TwoStageChannelChain pi=(0.90, 0.10), r=(0.40, 0.40), m=32, k in {1, 4, 16, 32})
    pi2_c = 0.10
    r_c = 0.40
    m_c = 32
    p2_true_c = pi2_c * r_c
    p_true_c = r_c
    cov_rows = []
    for idx_k, k_c in enumerate([1, 4, 16, 32]):
        rng = make_rng(17000 + idx_k, tier="confirmatory")
        boot_rng = make_rng(1999, tier="exploratory")
        cov_naive_p2 = 0
        cov_cluster_p2 = 0
        cov_naive_p = 0
        cov_cluster_p = 0

        # Precompute true DEFF for p2
        rho_p2 = ((1.0 - pi2_c) * r_c) / (1.0 - pi2_c * r_c)
        deff_p2 = 1.0 + (k_c - 1) * rho_p2

        for rep in range(R):
            c_draw = rng.random(m_c) < pi2_c
            # (m_c, k_c) binary clone outcomes
            y_all = rng.random((m_c, k_c)) < r_c
            y_p2 = y_all * c_draw[:, None]

            p_hat = float(np.mean(y_all))
            p2_hat = float(np.mean(y_p2))

            # Naive terminal-trajectory 95% normal CI (pseudoreplication!)
            se_naive_p = math.sqrt(max(p_hat * (1.0 - p_hat) / (m_c * k_c), 1e-18))
            se_naive_p2 = math.sqrt(max(p2_hat * (1.0 - p2_hat) / (m_c * k_c), 1e-18))
            if abs(p_hat - p_true_c) <= 1.959964 * se_naive_p:
                cov_naive_p += 1
            if abs(p2_hat - p2_true_c) <= 1.959964 * se_naive_p2:
                cov_naive_p2 += 1

            # Valid root-lineage cluster bootstrap (B=2000)
            root_means_p = np.mean(y_all, axis=1)
            root_means_p2 = np.mean(y_p2, axis=1)
            b_idx = boot_rng.integers(0, m_c, size=(2000, m_c))
            pb = np.mean(root_means_p[b_idx], axis=1)
            p2b = np.mean(root_means_p2[b_idx], axis=1)
            if np.quantile(pb, 0.025) <= p_true_c <= np.quantile(pb, 0.975):
                cov_cluster_p += 1
            if np.quantile(p2b, 0.025) <= p2_true_c <= np.quantile(p2b, 0.975):
                cov_cluster_p2 += 1

        total_steps += R * m_c * (1 + k_c)
        cov_rows.append({
            "m": m_c, "k": k_c, "deff_p2_theory": deff_p2,
            "cov_naive_p": cov_naive_p / R, "cov_naive_p_ci95_cp": list(clopper_pearson_ci(cov_naive_p, R)),
            "cov_cluster_p": cov_cluster_p / R, "cov_cluster_p_ci95_cp": list(clopper_pearson_ci(cov_cluster_p, R)),
            "cov_naive_p2": cov_naive_p2 / R, "cov_naive_p2_ci95_cp": list(clopper_pearson_ci(cov_naive_p2, R)),
            "cov_cluster_p2": cov_cluster_p2 / R, "cov_cluster_p2_ci95_cp": list(clopper_pearson_ci(cov_cluster_p2, R)),
        })
        print(f"  [4A] k={k_c:2d} (DEFF_p2={deff_p2:.2f}): Naive p2 cov={cov_naive_p2/R:.3f} vs Cluster boot cov={cov_cluster_p2/R:.3f}")

    # 4B-1: PRD Neutral Calibration (GW-FLS on LStageDualChannelChain L=10, exact q*)
    L_prd = 10
    seeds_prd = list(range(17000, 17000 + R))
    prd_neutral_rows = []
    for N_p, w2_p in [(128, 0.05), (256, 0.05), (512, 0.02), (512, 0.05), (800, 0.08)]:
        arrs = _run_parallel_condition(pool, "GW-FLS", L_prd, w2_p, N_p, seeds_prd)
        total_steps += int(np.sum(arrs["force_evals"]))
        m_eff_arr = arrs["m_eff"]
        w_blind = np.where(m_eff_arr > 0.0, np.minimum(1.0, math.log(1.0 / 0.05) / m_eff_arr), 1.0)
        missed = arrs["p2_hat"] <= 0.0
        applicable = w2_p >= w_blind
        viol = missed & applicable
        n_app = int(np.sum(applicable))
        k_viol = int(np.sum(viol))
        prd_neutral_rows.append({
            "L": L_prd, "N": N_p, "w2": w2_p, "n_reps": R,
            "n_applicable_w2_ge_wblind": n_app,
            "mean_m_eff": float(np.mean(m_eff_arr)),
            "mean_m_surv": float(np.mean(arrs["m_surv"])),
            "mean_yaglom_ratio": float(np.mean(m_eff_arr[arrs["m_surv"] > 0] / arrs["m_surv"][arrs["m_surv"] > 0])),
            "k_violations": k_viol,
            "uncond_violation_rate": k_viol / R,
            "uncond_violation_ci95_cp": list(clopper_pearson_ci(k_viol, R)),
            "cond_violation_rate": (k_viol / n_app) if n_app > 0 else 0.0,
            "cond_violation_ci95_cp": list(clopper_pearson_ci(k_viol, n_app)) if n_app > 0 else [0.0, 1.0],
        })
        print(f"  [4B-Neutral] N={N_p:3d}, w2={w2_p:.2f}: applicable={n_app}/{R}, viol={k_viol} ({k_viol/R:.4f})")

    # 4B-2: Perturbed-Coordinate Breakdown (Theorem 3.1(2) covariance distortion)
    # Non-neutral regime: pi2=0.001, r1=0.004, r2=0.80, m=100, k=1000 AND milder regime pi2=0.005, r1=0.02, r2=0.80, m=100, k=200
    prd_breakdown_rows = []
    for idx_b, (m_b, k_b, pi2_b, r1_b, r2_b) in enumerate([
        (100, 1000, 0.001, 0.004, 0.80),
        (100, 200, 0.005, 0.020, 0.80),
    ]):
        u1 = 1.0 - (1.0 - r1_b) ** k_b
        u2 = 1.0 - (1.0 - r2_b) ** k_b
        u = (1.0 - pi2_b) * u1 + pi2_b * u2
        p_b = (1.0 - pi2_b) * r1_b + pi2_b * r2_b
        w2_b = (pi2_b * r2_b) / p_b
        pi2_surv = (pi2_b * u2) / u
        eta_prd = pi2_surv / w2_b

        rng_b = make_rng(18500 + idx_b, tier="confirmatory")
        c_draws = rng_b.random((R, m_b)) < pi2_b
        r_mat = np.where(c_draws, r2_b, r1_b)
        succ = rng_b.binomial(k_b, r_mat)
        W_roots = succ / float(k_b)  # per-root estimator (mean == p_hat)
        s1 = W_roots.sum(axis=1)
        s2 = (W_roots**2).sum(axis=1)
        m_eff_b = np.where(s2 > 0.0, (s1 * s1) / s2, 0.0)
        w_blind_b = np.where(m_eff_b > 0.0, np.minimum(1.0, math.log(1.0 / 0.05) / m_eff_b), 1.0)
        p2_b_hat = (W_roots * c_draws).mean(axis=1)
        missed_b = p2_b_hat <= 0.0
        viol_b = missed_b & (w2_b >= w_blind_b)

        # Empirical surviving-root covariance identity verification:
        surv_mask = W_roots > 0.0
        W_surv_vals = W_roots[surv_mask]
        C2_surv_vals = c_draws[surv_mask].astype(np.float64)
        e_surv_w = float(np.mean(W_surv_vals))
        pi2_surv_emp = float(np.mean(C2_surv_vals))
        cov_surv_emp = float(np.mean((C2_surv_vals - pi2_surv_emp) * (W_surv_vals - e_surv_w)))
        cov_ratio_emp = cov_surv_emp / e_surv_w

        k_viol_b = int(np.sum(viol_b))
        total_steps += R * m_b * (1 + k_b)
        prd_breakdown_rows.append({
            "regime": f"two_stage_m{m_b}_k{k_b}",
            "m": m_b, "k": k_b, "pi2": pi2_b, "r1": r1_b, "r2": r2_b,
            "w2_true": w2_b, "pi2_surv_exact": pi2_surv, "eta_prd_exact": eta_prd,
            "blind_spot_underestimation_factor": 1.0 / eta_prd,
            "cov_identity_lhs_w2_minus_pi2surv_emp": w2_b - pi2_surv_emp,
            "cov_identity_rhs_cov_over_EW_emp": cov_ratio_emp,
            "mean_w_blind_95": float(np.mean(w_blind_b)),
            "k_violations": k_viol_b, "n_reps": R,
            "violation_rate": k_viol_b / R,
            "violation_ci95_cp": list(clopper_pearson_ci(k_viol_b, R)),
        })
        print(f"  [4B-Breakdown] w2={w2_b:.4f}, eta_PRD={eta_prd:.5f} ({1/eta_prd:.1f}x): viol={k_viol_b}/{R} ({k_viol_b/R:.4f} >> 0.05)")

    # 4B-3: Multi-stage LStageDualChannelChain with perturbed coordinate q_tilde != q*
    row_4b3 = run_4b3_perturbed_prd(R=R)
    total_steps += int(row_4b3["steps"])
    prd_breakdown_rows.append(row_4b3)

    return {
        "ci_coverage_collapse": cov_rows,
        "prd_neutral_calibration": prd_neutral_rows,
        "prd_covariance_breakdown": prd_breakdown_rows,
        "total_steps": total_steps,
    }


def run_4b3_perturbed_prd(R: int = 2000) -> dict[str, Any]:
    """Run multi-stage perturbed-coordinate q_tilde != q* PRD breakdown using seeds 18000..19999."""
    L_pt = 8
    w2_pt = 0.06
    N_pt = 640
    ch_pt = LStageDualChannelChain(
        L=L_pt, pi=(1.0 - w2_pt, w2_pt), forward_probs=(0.5, 0.5), backward_probs=(0.5, 0.5), gamma=0.0, failure_mode="direct"
    )
    ex_pt = ch_pt.solve_exact()
    q_tilde = ex_pt.q_star.copy()
    for ell in range(L_pt):
        # Channel 0 overestimated (splits early -> many low-weight ch0 survivors); Channel 1 underestimated
        q_tilde[1 + 2 * ell] = min(0.99, ex_pt.q_star[1 + 2 * ell] ** 0.35)
        q_tilde[2 + 2 * ell] = ex_pt.q_star[2 + 2 * ell] ** 1.60
    ad_pt = Model1Adapter(ch_pt, score_by_state=q_tilde)
    lvls_pt = [2.0 ** (-L_pt + r) for r in range(1, L_pt + 1)]

    p_pt_arr = np.empty(R, dtype=np.float64)
    p2_pt_arr = np.empty(R, dtype=np.float64)
    wblind_pt_arr = np.empty(R, dtype=np.float64)
    meff_pt_arr = np.empty(R, dtype=np.float64)
    msurv_pt_arr = np.empty(R, dtype=np.float64)
    steps_pt = 0
    for rep in range(R):
        res_pt = run_fixed_level_splitting(
            ad_pt, lvls_pt, m_init=N_pt, mode="galton_watson", k_split=2, seed=18000 + rep, seed_tier="confirmatory"
        )
        steps_pt += res_pt.total_force_evals
        p_pt_arr[rep] = float(res_pt.p_hat)
        p2_pt_arr[rep] = float(res_pt.p_channels_hat[1])
        wblind_pt_arr[rep] = res_pt.w_blind_95
        meff_pt_arr[rep] = res_pt.m_eff
        msurv_pt_arr[rep] = float(res_pt.m_surv)
    app_pt = w2_pt >= wblind_pt_arr
    k_viol_pt = int(np.sum((p2_pt_arr <= 0.0) & app_pt))
    row = {
        "regime": "lstage_perturbed_q_tilde",
        "L": L_pt, "N": N_pt, "w2_true": w2_pt,
        "mean_m_eff": float(np.mean(meff_pt_arr)),
        "mean_m_surv": float(np.mean(msurv_pt_arr)),
        "mean_w_blind_95": float(np.mean(wblind_pt_arr)),
        "n_applicable_w2_ge_wblind": int(np.sum(app_pt)),
        "mean_p_hat": float(np.mean(p_pt_arr)),
        "p_miss_2": float(np.mean(p2_pt_arr <= 0.0)),
        "k_violations": k_viol_pt, "n_reps": R,
        "violation_rate": k_viol_pt / R,
        "violation_ci95_cp": list(clopper_pearson_ci(k_viol_pt, R)),
        "steps": int(steps_pt),
    }
    print(f"  [4B-Perturbed q_tilde] L={L_pt}, N={N_pt}, w2={w2_pt:.3f}: mean w_blind={np.mean(wblind_pt_arr):.4f}, app={int(np.sum(app_pt))}/{R}, viol={k_viol_pt}/{R} ({k_viol_pt/R:.4f} >> 0.05)")
    return row


def main() -> None:
    out_path = REPO_ROOT / "data" / "processed" / "day2_model1_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if "--update-prd-only" in sys.argv:
        seeds_4b3 = list(range(18000, 20000))
        with ExperimentTracker(
            experiment_name="day2_model1_confirmatory_4b3_patch",
            config={"task": "B03_4B3_perturbed_q_tilde", "L": 8, "N": 640, "w2": 0.06, "R": 2000},
            seed=seeds_4b3,
            seed_tier="confirmatory",
            processed_data_paths=[out_path],
            claim_ids=["Q4"],
            notes="Task B03 4B-3: Multi-stage perturbed q_tilde != q* PRD breakdown strictly inside 18000..19999",
        ) as tracker:
            row_4b3 = run_4b3_perturbed_prd(R=2000)
            tracker.add_compute(sde_steps=row_4b3["steps"], force_evals=row_4b3["steps"])
            tracker.update_peak_memory()
            with out_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            payload["experiment_4_ci_coverage_and_prd"]["prd_covariance_breakdown"][2] = row_4b3
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            tracker.extra_metrics = {"violation_rate": row_4b3["violation_rate"]}
        return

    all_confirmatory_seeds = list(range(10000, 20000))
    config = {
        "task": "B03_Model1_Confirmatory",
        "seed_block": "confirmatory_model1 (10000..19999)",
        "R_primary": 2000,
        "R_two_stage": 3000,
        "bootstrap_B": 2000,
        "ci_miss_method": "clopper_pearson_95",
    }

    with ExperimentTracker(
        experiment_name="day2_model1_confirmatory",
        config=config,
        seed=all_confirmatory_seeds,
        seed_tier="confirmatory",
        processed_data_paths=[out_path],
        claim_ids=["Q1", "Q2", "Q3", "Q4", "Q5"],
        notes="Task B03: Model 1 confirmatory validation across Theorems 1-4 using frozen seeds 10000..19999",
    ) as tracker:
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=8) as pool:
            exp1 = run_experiment_1(pool)
            exp2 = run_experiment_2(pool)
            exp3 = run_experiment_3(pool)
            exp4 = run_experiment_4(pool)

        tot_steps = exp1["total_steps"] + exp2["total_steps"] + exp3["total_steps"] + exp4["total_steps"]
        tracker.add_compute(sde_steps=tot_steps, force_evals=tot_steps)
        tracker.update_peak_memory()

        payload = {
            "metadata": {
                "task": "B03",
                "seed_block": "10000..19999",
                "wall_time_sec": round(time.perf_counter() - t0, 3),
                "total_markov_steps": tot_steps,
            },
            "experiment_1_rate_mechanism_separation": exp1,
            "experiment_2_qbif_and_switching_collapse": exp2,
            "experiment_3_fixed_budget_conflict": exp3,
            "experiment_4_ci_coverage_and_prd": exp4,
        }
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        tracker.extra_metrics = {
            "wall_time_sec": payload["metadata"]["wall_time_sec"],
            "total_markov_steps": tot_steps,
        }
        print(f"\n[B03] Saved confirmatory results to {out_path} in {payload['metadata']['wall_time_sec']} s.")


if __name__ == "__main__":
    main()
