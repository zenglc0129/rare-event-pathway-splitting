"""Algorithm (6): Channel-Stratified Splitting Oracle Benchmark (CSS_Oracle)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from erebus.algorithms.base import SamplingResult, build_sampling_result
from erebus.algorithms.fixed_level_splitting import _clone_walkers
from erebus.diagnostics.prd import levelwise_coalescence_profile
from erebus.utils.logging_manifest import make_rng


def systematic_stratified_counts(
    kappa: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw integer offspring counts K_i with E[K_i] = kappa_i and sum(K_i) >= 1 if sum(kappa) >= 1."""
    k = np.asarray(kappa, dtype=np.float64)
    n = k.size
    if n == 0:
        return np.empty(0, dtype=np.int64)
    cum = np.cumsum(k)
    total = float(cum[-1])
    if total <= 0.0:
        return np.zeros(n, dtype=np.int64)
    u = float(rng.random())
    n_ticks = max(0, int(np.ceil(total - u)))
    if n_ticks == 0:
        return np.zeros(n, dtype=np.int64)
    ticks = u + np.arange(n_ticks, dtype=np.float64)
    idx = np.searchsorted(cum, ticks, side="right")
    idx = np.minimum(idx, n - 1)
    return np.bincount(idx, minlength=n).astype(np.int64)


def run_css_oracle(
    adapter: Any,
    levels: list[float] | np.ndarray,
    m_init: int,
    target_n: int | None = None,
    kappa_min: float = 0.1,
    kappa_max: float = 16.0,
    rng: np.random.Generator | None = None,
    seed: int = 1100,
    seed_tier: str = "exploratory",
) -> SamplingResult:
    """Run Oracle Channel-Stratified Splitting (explicitly flagged is_oracle=True)."""
    if m_init <= 0:
        raise ValueError("m_init must be positive.")
    lvls = np.asarray(levels, dtype=np.float64)
    if lvls.ndim != 1 or lvls.size < 1 or lvls[-1] != 1.0 or np.any(np.diff(lvls) <= 0.0):
        raise ValueError("levels must be strictly increasing 1D array ending at 1.0.")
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

        # Oracle channel stratification
        strata = adapter.oracle_stratum(targ)
        unique_strata = np.unique(strata)
        G = unique_strata.size
        per_stratum_budget = max(1.0, float(n_target) / float(G))

        kappa = np.empty(n_surv, dtype=np.float64)
        counts = np.zeros(n_surv, dtype=np.int64)
        for g in unique_strata:
            g_idx = np.flatnonzero(strata == g)
            wg = targ["weights"][g_idx]
            wg_sum = float(np.sum(wg))
            if wg_sum > 0.0:
                k_g = per_stratum_budget * (wg / wg_sum)
            else:
                k_g = np.full(g_idx.size, per_stratum_budget / g_idx.size, dtype=np.float64)
            k_g = np.clip(k_g, kappa_min, kappa_max)
            # Ensure stratum total >= 1.0 so populated oracle channel cannot vanish
            if float(np.sum(k_g)) < 1.0:
                k_g *= 1.0 / float(np.sum(k_g))
            kappa[g_idx] = k_g
            counts[g_idx] = systematic_stratified_counts(k_g, rng=rng)

        new_w = np.repeat(targ["weights"] / kappa, counts)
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
        algorithm="CSS_Oracle",
        is_oracle=True,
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
            "levels": lvls.tolist(),
            "coalescence_profile": {k: v.tolist() for k, v in coal_prof.items()},
        },
    )
