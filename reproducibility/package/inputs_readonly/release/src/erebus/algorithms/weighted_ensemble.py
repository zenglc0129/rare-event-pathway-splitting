"""Algorithm (4): 1D Huber-Kim Weighted Ensemble (WE1D) along scalar score xi."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from erebus.algorithms.base import SamplingResult, build_sampling_result
from erebus.utils.logging_manifest import make_rng


def _huber_kim_resample_bin(
    indices: np.ndarray,
    weights: np.ndarray,
    n_target: int,
    rng: np.random.Generator,
    w_min: float = 1e-15,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact weight-conserving Huber-Kim (1996) split-largest / merge-smallest within a bin."""
    items: list[tuple[int, float]] = [(int(idx), float(w)) for idx, w in zip(indices, weights)]
    if not items:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    # Split highest-weight walker (respecting w_min floor) until count >= n_target
    while len(items) < n_target:
        max_pos = max(range(len(items)), key=lambda i: items[i][1])
        idx_m, w_m = items[max_pos]
        if w_m < 2.0 * w_min:
            break
        items.pop(max_pos)
        half = 0.5 * w_m
        items.append((idx_m, half))
        items.append((idx_m, half))

    # Pairwise unbiased roulette merge of two smallest-weight walkers until count <= n_target
    while len(items) > n_target:
        items.sort(key=lambda t: t[1])
        idx_a, w_a = items.pop(0)
        idx_b, w_b = items.pop(0)
        w_sum = w_a + w_b
        if w_sum <= 0.0:
            items.append((idx_a, 0.0))
        else:
            keep_a = float(rng.random()) < (w_a / w_sum)
            items.append((idx_a if keep_a else idx_b, w_sum))

    out_idx = np.array([t[0] for t in items], dtype=np.int64)
    out_w = np.array([t[1] for t in items], dtype=np.float64)
    return out_idx, out_w


def run_weighted_ensemble(
    adapter: Any,
    m_init: int,
    n_bins: int = 20,
    n_per_bin: int = 4,
    tau_steps: int = 20,
    max_iters: int = 600,
    bin_edges: np.ndarray | None = None,
    w_min: float = 1e-15,
    rng: np.random.Generator | None = None,
    seed: int = 1100,
    seed_tier: str = "exploratory",
) -> SamplingResult:
    """Run finite-horizon 1D Huber-Kim Weighted Ensemble binned along scalar score xi."""
    if m_init <= 0 or n_bins < 1 or n_per_bin < 1:
        raise ValueError("m_init, n_bins, and n_per_bin must be positive.")
    if rng is None:
        rng = make_rng(seed, tier=seed_tier)

    edges = (
        np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float64)
        if bin_edges is None
        else np.asarray(bin_edges, dtype=np.float64)
    )
    n_b = edges.size - 1

    t0 = time.perf_counter()
    walkers = adapter.init_walkers(m_init)
    total_steps = 0
    total_force_evals = 0

    hitB_weights: list[np.ndarray] = []
    hitB_fc: list[np.ndarray] = []
    hitB_lc: list[np.ndarray] = []
    hitB_roots: list[np.ndarray] = []

    n_iters_run = 0
    for _ in range(max_iters):
        if walkers["weights"].size == 0:
            break
        n_iters_run += 1
        active, hitB, st, fe = adapter.advance_walkers(
            walkers, rng=rng, l_target=1.0, max_steps_run=tau_steps
        )
        total_steps += st
        total_force_evals += fe

        if hitB["weights"].size > 0:
            hitB_weights.append(hitB["weights"])
            hitB_fc.append(adapter.fc_to_channel(hitB["fc"]))
            hitB_lc.append(adapter.fc_to_channel(hitB["lc"]))
            hitB_roots.append(hitB["root_ids"])

        if active["weights"].size == 0:
            walkers = active
            break

        # Bin active walkers by scalar score xi
        sc = np.clip(active["scores"], edges[0], edges[-1] - 1e-15)
        bin_ids = np.searchsorted(edges, sc, side="right") - 1
        bin_ids = np.clip(bin_ids, 0, n_b - 1)

        sel_idx_list: list[np.ndarray] = []
        sel_w_list: list[np.ndarray] = []
        for b in np.unique(bin_ids):
            mask_b = np.flatnonzero(bin_ids == b)
            o_idx, o_w = _huber_kim_resample_bin(
                mask_b, active["weights"][mask_b], n_target=n_per_bin, rng=rng, w_min=w_min
            )
            sel_idx_list.append(o_idx)
            sel_w_list.append(o_w)

        chosen = np.concatenate(sel_idx_list)
        new_w = np.concatenate(sel_w_list)
        walkers = {k: v[chosen].copy() for k, v in active.items() if k != "weights"}
        walkers["weights"] = new_w

    rem_weight = float(np.sum(walkers["weights"])) if walkers["weights"].size > 0 else 0.0
    wall = time.perf_counter() - t0

    hw = np.concatenate(hitB_weights) if hitB_weights else np.empty(0, dtype=np.float64)
    hcf = np.concatenate(hitB_fc) if hitB_fc else np.empty(0, dtype=np.int64)
    hcl = np.concatenate(hitB_lc) if hitB_lc else np.empty(0, dtype=np.int64)
    hroots = np.concatenate(hitB_roots) if hitB_roots else np.empty(0, dtype=np.int64)

    return build_sampling_result(
        algorithm="WE1D",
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
            "n_bins": n_b,
            "n_per_bin": n_per_bin,
            "tau_steps": tau_steps,
            "n_iters": n_iters_run,
            "remaining_unabsorbed_weight": rem_weight,
        },
    )
