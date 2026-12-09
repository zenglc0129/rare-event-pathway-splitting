"""Algorithm (2): Fixed-Level Splitting (FLS / CGS), Galton-Watson & Fixed-N modes."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np

from erebus.algorithms.base import SamplingResult, build_sampling_result
from erebus.diagnostics.prd import levelwise_coalescence_profile
from erebus.utils.logging_manifest import make_rng


def _clone_walkers(walkers: dict[str, np.ndarray], counts: np.ndarray, new_weights: np.ndarray) -> dict[str, np.ndarray]:
    """Repeat walker fields according to integer offspring counts and assign new_weights."""
    idx = np.repeat(np.arange(counts.size, dtype=np.int64), counts)
    out = {k: v[idx].copy() for k, v in walkers.items() if k != "weights"}
    out["weights"] = new_weights
    return out


def run_fixed_level_splitting(
    adapter: Any,
    levels: list[float] | np.ndarray,
    m_init: int,
    mode: Literal["galton_watson", "fixed_n"] = "galton_watson",
    k_split: int = 2,
    target_n: int | None = None,
    rng: np.random.Generator | None = None,
    seed: int = 1100,
    seed_tier: str = "exploratory",
) -> SamplingResult:
    """Run Fixed-Level Splitting along increasing score thresholds ending at 1.0.

    - mode='galton_watson': each survivor at intermediate level l_r splits into k_split clones
      with weight /= k_split.
    - mode='fixed_n': multinomial resampling of target_n walkers from survivors at l_r
      proportional to weights, assigning weight = sum(surv_weights) / target_n.
    """
    if m_init <= 0:
        raise ValueError("m_init must be positive.")
    lvls = np.asarray(levels, dtype=np.float64)
    if lvls.ndim != 1 or lvls.size < 1 or lvls[-1] != 1.0:
        raise ValueError("levels must be a 1D increasing sequence ending at 1.0.")
    if np.any(np.diff(lvls) <= 0.0):
        raise ValueError("levels must be strictly increasing.")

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

    for idx_lvl, l_val in enumerate(lvls):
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
            # Final level: survivors at B are already in hitB
            break

        n_surv = targ["weights"].size
        if n_surv == 0:
            walkers = targ
            break

        level_roots.append(targ["root_ids"].copy())
        level_weights.append(targ["weights"].copy())
        recorded_levels.append(float(l_val))

        if mode == "galton_watson":
            counts = np.full(n_surv, int(k_split), dtype=np.int64)
            new_w = np.repeat(targ["weights"] / float(k_split), counts)
            walkers = _clone_walkers(targ, counts, new_w)
        elif mode == "fixed_n":
            w_sum = float(np.sum(targ["weights"]))
            probs = targ["weights"] / w_sum
            chosen = rng.choice(n_surv, size=n_target, replace=True, p=probs)
            walkers = {k: v[chosen].copy() for k, v in targ.items() if k != "weights"}
            walkers["weights"] = np.full(n_target, w_sum / float(n_target), dtype=np.float64)
        else:
            raise ValueError(f"Unknown FLS mode: {mode!r}")

    wall = time.perf_counter() - t0
    hw = np.concatenate(hitB_weights) if hitB_weights else np.empty(0, dtype=np.float64)
    hcf = np.concatenate(hitB_fc) if hitB_fc else np.empty(0, dtype=np.int64)
    hcl = np.concatenate(hitB_lc) if hitB_lc else np.empty(0, dtype=np.int64)
    hroots = np.concatenate(hitB_roots) if hitB_roots else np.empty(0, dtype=np.int64)

    coal_prof = levelwise_coalescence_profile(
        level_roots, level_weights, m_init=m_init, levels=recorded_levels
    )
    return build_sampling_result(
        algorithm=f"FLS_{mode}",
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
            "mode": mode,
            "levels": lvls.tolist(),
            "coalescence_profile": {k: v.tolist() for k, v in coal_prof.items()},
        },
    )
