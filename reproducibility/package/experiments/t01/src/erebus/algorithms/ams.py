"""Algorithm (3): Unbiased Cerou-Guyader Adaptive Multilevel Splitting (AMS)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from erebus.algorithms.base import (
    Model1Adapter,
    Model2Adapter,
    Model3Adapter,
    SamplingResult,
    build_sampling_result,
)
from erebus.utils.logging_manifest import make_rng


def run_ams(
    adapter: Model1Adapter | Model2Adapter | Model3Adapter,
    m_init: int,
    k_kill: int | None = 1,
    alpha_kill: float | None = None,
    max_ams_iters: int = 50_000,
    rng: np.random.Generator | None = None,
    seed: int = 1100,
    seed_tier: str = "exploratory",
) -> SamplingResult:
    """Unbiased Fixed-K Cerou-Guyader Adaptive Multilevel Splitting (AMS).

    Supports K = 1 (single-kill) or K = max(1, floor(alpha_kill * N)) (batch-kill),
    restarting killed walkers strictly above L_m = Z_{(K)} from a uniformly chosen
    surviving parent's first passage tau_{> L_m} with exact weight W *= |S_m| / N.
    """
    if m_init < 2:
        raise ValueError(f"AMS requires m_init >= 2, got {m_init}")
    if alpha_kill is not None:
        if not (0.0 < alpha_kill < 1.0):
            raise ValueError(f"alpha_kill must lie in (0, 1), got {alpha_kill}")
        K = max(1, int(np.floor(alpha_kill * m_init)))
    elif k_kill is not None:
        K = int(k_kill)
        if not (1 <= K < m_init):
            raise ValueError(f"k_kill must lie in [1, {m_init - 1}], got {K}")
    else:
        K = 1

    if rng is None:
        rng = make_rng(seed, tier=seed_tier)

    t0 = time.perf_counter()
    is_m2 = isinstance(adapter, Model2Adapter)
    is_m3 = isinstance(adapter, Model3Adapter)
    N = m_init

    trajs: list[dict[str, Any]] = []
    max_scores = np.empty(N, dtype=np.float64)
    root_ids = np.arange(N, dtype=np.int64)
    total_steps = 0

    if is_m2:
        init_fc = (1 if adapter.x0[1] > 0.0 else -1) if adapter.x0[0] >= 0.0 else 0
    elif is_m3:
        init_fc = (1 if adapter.mins.u_0[1] > 0.0 else -1) if adapter.mins.u_0[0] >= 0.0 else 0
    else:
        init_fc = 0

    for i in range(N):
        if is_m2:
            tr = adapter.trace_ams_trajectory(
                rng, adapter.x0[0], adapter.x0[1], init_fc, init_fc
            )
        elif is_m3:
            tr = adapter.trace_ams_trajectory(
                rng, adapter.X_0, init_fc, init_fc
            )
        else:
            tr = adapter.trace_ams_trajectory(rng)
        trajs.append(tr)
        max_scores[i] = tr["max_score"]
        total_steps += tr["steps"]

    W_global = 1.0
    n_ams_iters = 0
    level_history: list[float] = []
    m_surv_history: list[int] = [N]

    for _ in range(max_ams_iters):
        sorted_sc = np.sort(max_scores)
        L_m = float(sorted_sc[K - 1])
        if L_m >= 1.0:
            break

        kill_idx = np.flatnonzero(max_scores <= L_m)
        surv_idx = np.flatnonzero(max_scores > L_m)
        if surv_idx.size == 0:
            W_global = 0.0
            break

        W_global *= float(surv_idx.size) / float(N)
        level_history.append(L_m)
        n_ams_iters += 1

        # Draw surviving parents uniformly for all killed trajectories
        parents = surv_idx[rng.integers(0, surv_idx.size, size=kill_idx.size)]
        for k_pos, p_idx in zip(kill_idx, parents):
            p_tr = trajs[int(p_idx)]
            root_ids[k_pos] = root_ids[int(p_idx)]

            if is_m2:
                px, py, psc, pfc, plc = p_tr["env"]
                idx_split = int(np.searchsorted(psc, L_m, side="right"))
                if idx_split >= psc.size:
                    # Parent jumped straight from < L_m into B (already absorbed in B)
                    new_tr = {
                        "outcome": 2,
                        "max_score": 1.0,
                        "fc": p_tr["fc"],
                        "lc": p_tr["lc"],
                        "env": (px, py, psc, pfc, plc),
                        "steps": 0,
                    }
                else:
                    pref = (
                        px[: idx_split + 1],
                        py[: idx_split + 1],
                        psc[: idx_split + 1],
                        pfc[: idx_split + 1],
                        plc[: idx_split + 1],
                    )
                    new_tr = adapter.trace_ams_trajectory(
                        rng,
                        float(px[idx_split]),
                        float(py[idx_split]),
                        int(pfc[idx_split]),
                        int(plc[idx_split]),
                        prefix_env=pref,
                    )
            elif is_m3:
                pX, psc, pfc, plc = p_tr["env"]
                idx_split = int(np.searchsorted(psc, L_m, side="right"))
                if idx_split >= psc.size:
                    new_tr = {
                        "outcome": 2,
                        "max_score": 1.0,
                        "fc": p_tr["fc"],
                        "lc": p_tr["lc"],
                        "env": (pX, psc, pfc, plc),
                        "steps": 0,
                    }
                else:
                    pref = (
                        pX[: idx_split + 1],
                        psc[: idx_split + 1],
                        pfc[: idx_split + 1],
                        plc[: idx_split + 1],
                    )
                    new_tr = adapter.trace_ams_trajectory(
                        rng,
                        pX[idx_split],
                        int(pfc[idx_split]),
                        int(plc[idx_split]),
                        prefix_env=pref,
                    )
            else:
                pst = p_tr["env_states"]
                psc = p_tr["env_scores"]
                idx_split = int(np.searchsorted(psc, L_m, side="right"))
                if idx_split >= psc.size:
                    new_tr = {
                        "outcome": 2,
                        "max_score": 1.0,
                        "fc": p_tr["fc"],
                        "lc": p_tr["lc"],
                        "env_states": pst,
                        "env_scores": psc,
                        "steps": 0,
                    }
                else:
                    new_tr = adapter.trace_ams_trajectory(
                        rng,
                        start_state=int(pst[idx_split]),
                        prefix_states=pst[: idx_split + 1],
                        prefix_scores=psc[: idx_split + 1],
                    )

            trajs[int(k_pos)] = new_tr
            max_scores[int(k_pos)] = new_tr["max_score"]
            total_steps += new_tr["steps"]

        m_surv_history.append(int(np.unique(root_ids).size))

    wall = time.perf_counter() - t0
    b_indices = [i for i, tr in enumerate(trajs) if tr["outcome"] == 2]
    if b_indices and W_global > 0.0:
        w_each = W_global / float(N)
        hw = np.full(len(b_indices), w_each, dtype=np.float64)
        hcf = adapter.fc_to_channel(np.array([trajs[i]["fc"] for i in b_indices], dtype=np.int64))
        hcl = adapter.fc_to_channel(np.array([trajs[i]["lc"] for i in b_indices], dtype=np.int64))
        hroots = root_ids[np.array(b_indices, dtype=np.int64)]
    else:
        hw = np.empty(0, dtype=np.float64)
        hcf = np.empty(0, dtype=np.int64)
        hcl = np.empty(0, dtype=np.int64)
        hroots = np.empty(0, dtype=np.int64)

    return build_sampling_result(
        algorithm=f"AMS_K{K}",
        is_oracle=False,
        m_init=m_init,
        n_channels=adapter.n_channels,
        hit_weights=hw,
        hit_channels_first=hcf,
        hit_channels_last=hcl,
        hit_root_ids=hroots,
        total_steps=total_steps,
        total_force_evals=total_steps,
        wall_time_s=wall,
        extra={
            "k_kill": K,
            "n_ams_iters": n_ams_iters,
            "W_global": W_global,
            "level_history": level_history,
            "m_surv_history": m_surv_history,
        },
    )
