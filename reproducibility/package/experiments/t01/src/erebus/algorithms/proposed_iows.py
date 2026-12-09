"""Algorithm (7): Proposed Oracle-Free Isocommittor-Orthogonal Weight-Conserving Splitting (IOWS)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from erebus.algorithms.base import SamplingResult, build_sampling_result
from erebus.algorithms.channel_stratified_oracle import systematic_stratified_counts
from erebus.algorithms.fixed_level_splitting import _clone_walkers
from erebus.diagnostics.prd import levelwise_coalescence_profile
from erebus.utils.logging_manifest import make_rng


def _transverse_coordinate(
    coords: np.ndarray,
    grads: np.ndarray,
) -> np.ndarray:
    """Project surviving positions onto the direction orthogonal to grad xi (non-oracle)."""
    n, d = coords.shape
    if n <= 1:
        return np.zeros(n, dtype=np.float64)

    mean_grad = np.mean(grads, axis=0)
    gnorm = float(np.linalg.norm(mean_grad))
    centered = coords - np.mean(coords, axis=0, keepdims=True)

    if d == 2 and gnorm > 1e-12:
        g_hat = mean_grad / gnorm
        t_hat = np.array([-g_hat[1], g_hat[0]], dtype=np.float64)
        return centered @ t_hat

    # General d-D fallback: project out mean gradient direction and take top tangent PCA mode
    if gnorm > 1e-12:
        g_hat = mean_grad / gnorm
        proj = centered - np.outer(centered @ g_hat, g_hat)
    else:
        proj = centered
    _, _, vt = np.linalg.svd(proj, full_matrices=False)
    return proj @ vt[0]


def _spatial_transverse_strata(z: np.ndarray, n_strata: int) -> np.ndarray:
    """Cluster transverse coordinate z into <= n_strata spatial strata (preserves outliers)."""
    if z.size == 0:
        return np.empty(0, dtype=np.int64)
    uniq = np.unique(z)
    if uniq.size <= n_strata:
        # Exact discrete values (e.g., Model 1 channels)
        return np.searchsorted(uniq, z)
    z_min, z_max = float(np.min(z)), float(np.max(z))
    if z_max - z_min <= 1e-14:
        return np.zeros(z.size, dtype=np.int64)
    edges = np.linspace(z_min, z_max, n_strata + 1, dtype=np.float64)
    bins = np.searchsorted(edges[1:-1], z, side="right")
    return bins.astype(np.int64)


def run_iows(
    adapter: Any,
    levels: list[float] | np.ndarray,
    m_init: int,
    target_n: int | None = None,
    n_strata: int = 6,
    alpha_uniform: float = 0.35,
    beta_clade: float = 0.25,
    kappa_min: float = 0.2,
    kappa_max: float = 8.0,
    rng: np.random.Generator | None = None,
    seed: int = 1100,
    seed_tier: str = "exploratory",
) -> SamplingResult:
    """Run Oracle-Free Isocommittor-Orthogonal Weight-Conserving Splitting (IOWS).

    1. Advances walkers across level sets Sigma_{l_r} of xi (q* or q_tilde).
    2. Clusters survivors transverse to grad xi without oracle channel labels.
    3. Guarantees >= 1 clone in every populated transverse stratum, blends stratum weights
       with uniform diversity and root-clade awareness, clamps kappa in [kappa_min, kappa_max],
       draws systematic stratified counts, and enforces W_child = W_parent / kappa_i^{(r)}.
    """
    if m_init <= 0:
        raise ValueError("m_init must be positive.")
    lvls = np.asarray(levels, dtype=np.float64)
    if lvls.ndim != 1 or lvls.size < 1 or lvls[-1] != 1.0 or np.any(np.diff(lvls) <= 0.0):
        raise ValueError("levels must be strictly increasing 1D array ending at 1.0.")
    if not (0.0 <= alpha_uniform <= 1.0):
        raise ValueError(f"alpha_uniform must lie in [0, 1], got {alpha_uniform}")
    if kappa_min <= 0.0 or kappa_max < kappa_min:
        raise ValueError("Require 0 < kappa_min <= kappa_max.")
    if rng is None:
        rng = make_rng(seed, tier=seed_tier)
    n_target = m_init if target_n is None else int(target_n)

    t0 = time.perf_counter()
    walkers = adapter.init_walkers(m_init)
    total_steps = 0
    total_force_evals = 0

    hitB_weights: list[np.ndarray] = []
    hitB_fc: list[np.ndarray] = []
    hitB_lc: list[np.ndarray] = []
    hitB_roots: list[np.ndarray] = []

    level_roots: list[np.ndarray] = [walkers["root_ids"].copy()]
    level_weights: list[np.ndarray] = [walkers["weights"].copy()]
    recorded_levels: list[float] = [float(np.mean(walkers["scores"]))]

    for l_val in lvls:
        if walkers["weights"].size == 0:
            break
        targ, hitB, st, fe = adapter.advance_walkers(walkers, rng=rng, l_target=float(l_val))
        total_steps += st
        total_force_evals += fe

        if hitB["weights"].size > 0:
            hitB_weights.append(hitB["weights"])
            hitB_fc.append(adapter.fc_to_channel(hitB["fc"]))
            hitB_lc.append(adapter.fc_to_channel(hitB["lc"]))
            hitB_roots.append(hitB["root_ids"])

        if l_val >= 1.0:
            break

        n_surv = targ["weights"].size
        if n_surv == 0:
            walkers = targ
            break

        level_roots.append(targ["root_ids"].copy())
        level_weights.append(targ["weights"].copy())
        recorded_levels.append(float(l_val))

        # Non-oracle orthogonal clustering on Sigma_{l_r}
        grads = adapter.eval_score_grads(targ["coords"])
        z_orth = _transverse_coordinate(targ["coords"], grads)
        strata = _spatial_transverse_strata(z_orth, n_strata=n_strata)
        unique_strata = np.unique(strata)
        G = unique_strata.size

        # Stratum weights & guaranteed >= 1 clone per populated stratum
        w_surv = targ["weights"]
        w_tot = float(np.sum(w_surv))
        stratum_w = np.array([float(np.sum(w_surv[strata == g])) for g in unique_strata], dtype=np.float64)
        prop_share = (stratum_w / w_tot) if w_tot > 0.0 else np.full(G, 1.0 / G, dtype=np.float64)
        unif_share = np.full(G, 1.0 / G, dtype=np.float64)
        blended = (1.0 - alpha_uniform) * prop_share + alpha_uniform * unif_share

        if n_target <= G:
            stratum_budgets = np.ones(G, dtype=np.float64)
        else:
            stratum_budgets = 1.0 + float(n_target - G) * blended

        # Root-clade occupancy counts for mild genealogical diversity preservation
        clade_counts = np.bincount(targ["root_ids"], minlength=m_init)
        clade_occ = np.maximum(1, clade_counts[targ["root_ids"]]).astype(np.float64)

        kappa = np.empty(n_surv, dtype=np.float64)
        counts = np.zeros(n_surv, dtype=np.int64)
        for g_pos, g in enumerate(unique_strata):
            g_idx = np.flatnonzero(strata == g)
            budget_g = float(stratum_budgets[g_pos])
            raw_prio = w_surv[g_idx] / (clade_occ[g_idx] ** beta_clade)
            prio_sum = float(np.sum(raw_prio))
            if prio_sum > 0.0:
                k_g = budget_g * (raw_prio / prio_sum)
            else:
                k_g = np.full(g_idx.size, budget_g / g_idx.size, dtype=np.float64)

            k_g = np.clip(k_g, kappa_min, kappa_max)
            # Guarantee sum(k_g) >= 1.0 inside every populated stratum
            k_sum = float(np.sum(k_g))
            if k_sum < 1.0:
                k_g = k_g * (1.0 / k_sum)

            kappa[g_idx] = k_g
            counts[g_idx] = systematic_stratified_counts(k_g, rng=rng)

        new_w = np.repeat(w_surv / kappa, counts)
        walkers = _clone_walkers(targ, counts, new_w)

    wall = time.perf_counter() - t0
    hw = np.concatenate(hitB_weights) if hitB_weights else np.empty(0, dtype=np.float64)
    hcf = np.concatenate(hitB_fc) if hitB_fc else np.empty(0, dtype=np.int64)
    hcl = np.concatenate(hitB_lc) if hitB_lc else np.empty(0, dtype=np.int64)
    hroots = np.concatenate(hitB_roots) if hitB_roots else np.empty(0, dtype=np.int64)

    coal_prof = levelwise_coalescence_profile(
        level_roots, level_weights, m_init=m_init, levels=recorded_levels
    )
    return build_sampling_result(
        algorithm="IOWS",
        is_oracle=False,
        m_init=m_init,
        n_channels=adapter.n_channels,
        hit_weights=hw,
        hit_channels_first=hcf,
        hit_channels_last=hcl,
        hit_root_ids=hroots,
        total_steps=total_steps,
        total_force_evals=total_force_evals,
        wall_time_s=wall,
        extra={
            "n_strata": n_strata,
            "alpha_uniform": alpha_uniform,
            "beta_clade": beta_clade,
            "kappa_bounds": [kappa_min, kappa_max],
            "levels": lvls.tolist(),
            "coalescence_profile": {k: v.tolist() for k, v in coal_prof.items()},
        },
    )
