"""Algorithm (5): Non-Oracle Diversity Baseline (REVO_WE, Donyapour et al. 2019)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from erebus.algorithms.base import SamplingResult, build_sampling_result
from erebus.utils.logging_manifest import make_rng


def _pairwise_dist_pow(coords: np.ndarray, dist_exp: float) -> np.ndarray:
    """Fast pairwise distance^dist_exp matrix in CPU FP64."""
    diff = coords[:, None, :] - coords[None, :, :]
    sq = np.einsum("ijk,ijk->ij", diff, diff)
    if dist_exp == 2.0:
        return sq
    return np.power(np.maximum(sq, 0.0), 0.5 * dist_exp)


def _revo_variation_and_contributions(
    dp: np.ndarray,
    weights: np.ndarray,
    w_ref: float,
) -> tuple[float, np.ndarray]:
    """Compute ensemble variation V = sum_{i<j} d(x_i,x_j)^p (phi_i + phi_j) and per-walker v_i."""
    phi = np.maximum(1e-3, np.log(np.maximum(weights, w_ref) / w_ref) + 1.0)
    np.fill_diagonal(dp, 0.0)
    row_sum_dp = np.sum(dp, axis=1)
    dp_phi = dp @ phi
    v_i = phi * row_sum_dp + dp_phi
    V_total = 0.5 * float(np.sum(v_i))
    return V_total, v_i


def _revo_resample(
    coords: np.ndarray,
    weights: np.ndarray,
    target_n: int,
    dist_exp: float,
    w_min: float = 1e-15,
    w_max: float = 0.25,
    max_swaps: int = 4,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Unbiased Huber-Kim weight-conserving REVO resampling without oracle channel labels."""
    n = weights.size
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    # Maintain working list of (orig_idx, weight, coord)
    orig_ids = list(range(n))
    w_list = weights.astype(np.float64).tolist()
    c_list = [coords[i] for i in range(n)]

    w_ref = max(w_min, 1e-12)

    def _compute_state() -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        c_arr = np.asarray(c_list, dtype=np.float64)
        w_arr = np.asarray(w_list, dtype=np.float64)
        dp = _pairwise_dist_pow(c_arr, dist_exp)
        V, v_i = _revo_variation_and_contributions(dp, w_arr, w_ref)
        return dp, w_arr, V, v_i

    # 1. Adjust count to target_n via REVO-guided unbiased merge/clone
    batch_recomp = max(1, target_n // 16)
    adj_step = 0
    while len(w_list) > target_n and len(w_list) >= 2:
        if adj_step % batch_recomp == 0:
            dmat, w_arr, _, v_i = _compute_state()
        else:
            w_arr = np.asarray(w_list, dtype=np.float64)
            # Recompute only if previous merge altered indices
            dmat, w_arr, _, v_i = _compute_state() if len(w_list) <= 32 else (dmat, w_arr, 0.0, v_i)
        adj_step += 1
        order = np.argsort(v_i[: len(w_list)])
        merged = False
        for i in order:
            if w_arr[i] >= w_max:
                continue
            dists = dmat[i, : len(w_list)].copy()
            dists[i] = np.inf
            # Prefer nearest neighbor satisfying weight cap
            nn_order = np.argsort(dists)
            for j in nn_order:
                if w_arr[i] + w_arr[j] <= w_max and w_arr[j] < w_max:
                    wi, wj = w_list[i], w_list[j]
                    ws = wi + wj
                    keep_i = True if ws <= 0.0 else (float(rng.random()) < (wi / ws))
                    surv_idx = i if keep_i else j
                    dead_idx = j if keep_i else i
                    w_list[surv_idx] = ws
                    orig_ids.pop(dead_idx)
                    w_list.pop(dead_idx)
                    c_list.pop(dead_idx)
                    if len(w_list) > 32:
                        keep_m = np.ones(dmat.shape[0], dtype=bool)
                        keep_m[dead_idx] = False
                        dmat = dmat[np.ix_(keep_m, keep_m)]
                        v_i = v_i[keep_m]
                    merged = True
                    break
            if merged:
                break
        if not merged:
            # Fallback: merge two smallest-weight walkers
            s_ord = np.argsort(w_arr)
            i, j = int(s_ord[0]), int(s_ord[1])
            wi, wj = w_list[i], w_list[j]
            ws = wi + wj
            keep_i = True if ws <= 0.0 else (float(rng.random()) < (wi / ws))
            surv_idx, dead_idx = (i, j) if keep_i else (j, i)
            w_list[surv_idx] = ws
            orig_ids.pop(dead_idx)
            w_list.pop(dead_idx)
            c_list.pop(dead_idx)
            if len(w_list) > 32:
                keep_m = np.ones(dmat.shape[0], dtype=bool)
                keep_m[dead_idx] = False
                dmat = dmat[np.ix_(keep_m, keep_m)]
                v_i = v_i[keep_m]

    if len(w_list) < target_n:
        _, w_arr, _, v_i = _compute_state()
        # Batch clone highest-v eligible walkers while respecting w_min
        while len(w_list) < target_n:
            w_curr = np.asarray(w_list, dtype=np.float64)
            eligible = np.flatnonzero(w_curr >= 2.0 * w_min)
            if eligible.size == 0:
                break
            # Pad v_i for newly appended clones (half weight -> slightly reduced v)
            if v_i.size < w_curr.size:
                pad = np.full(w_curr.size - v_i.size, float(np.median(v_i)), dtype=np.float64)
                v_i = np.concatenate([v_i, pad])
            k = int(eligible[np.argmax(v_i[eligible])])
            half = 0.5 * w_list[k]
            w_list[k] = half
            orig_ids.append(orig_ids[k])
            w_list.append(half)
            c_list.append(c_list[k])
            v_i[k] *= 0.7
            v_i = np.append(v_i, v_i[k])

    # 2. Fixed-size variation-maximizing merge+clone moves (decision made BEFORE coin flip -> unbiased!)
    for _ in range(max_swaps):
        if len(w_list) < 3:
            break
        dmat, w_arr, V_curr, v_i = _compute_state()
        eligible_clone = np.flatnonzero(w_arr >= 2.0 * w_min)
        if eligible_clone.size == 0:
            break
        k = int(eligible_clone[np.argmax(v_i[eligible_clone])])

        # Candidate merge: lowest-v walker i != k with nearest neighbor j != k
        merge_cands = [idx for idx in np.argsort(v_i) if idx != k and w_arr[idx] < w_max]
        if not merge_cands:
            break
        i = int(merge_cands[0])
        dists = dmat[i].copy()
        dists[i] = np.inf
        dists[k] = np.inf
        j = int(np.argmin(dists))
        if not np.isfinite(dists[j]) or w_arr[i] + w_arr[j] > w_max:
            break

        # Evaluate expected post-move variation BEFORE flipping the merge coin
        wi, wj = w_arr[i], w_arr[j]
        ws = wi + wj
        if ws <= 0.0:
            break
        p_i = wi / ws

        def _hypothetical_V(surv: int, dead: int) -> float:
            w_tmp = w_arr.copy()
            w_tmp[surv] = ws
            w_tmp[k] = 0.5 * w_arr[k]
            keep_mask = np.ones(w_arr.size, dtype=bool)
            keep_mask[dead] = False
            w_sub = np.append(w_tmp[keep_mask], 0.5 * w_arr[k])
            idx_sub = np.append(np.flatnonzero(keep_mask), k)
            dp_sub = dmat[np.ix_(idx_sub, idx_sub)]
            v_val, _ = _revo_variation_and_contributions(dp_sub, w_sub, w_ref)
            return v_val

        E_V_new = p_i * _hypothetical_V(i, j) + (1.0 - p_i) * _hypothetical_V(j, i)
        if E_V_new <= V_curr * (1.0 + 1e-12):
            break

        # Accepted pre-coin: now perform unbiased Huber-Kim merge + clone
        keep_i = float(rng.random()) < p_i
        surv_idx, dead_idx = (i, j) if keep_i else (j, i)
        w_list[surv_idx] = ws
        half_k = 0.5 * w_list[k]
        w_list[k] = half_k
        orig_ids.append(orig_ids[k])
        w_list.append(half_k)
        c_list.append(c_list[k])
        orig_ids.pop(dead_idx)
        w_list.pop(dead_idx)
        c_list.pop(dead_idx)

    return np.array(orig_ids, dtype=np.int64), np.array(w_list, dtype=np.float64)


def run_revo_we(
    adapter: Any,
    m_init: int,
    target_n: int | None = None,
    tau_steps: int = 20,
    max_iters: int = 600,
    dist_exp: float = 2.0,
    w_min: float = 1e-15,
    w_max: float = 0.25,
    max_swaps: int = 4,
    rng: np.random.Generator | None = None,
    seed: int = 1100,
    seed_tier: str = "exploratory",
) -> SamplingResult:
    """Run non-oracle REVO Weighted Ensemble (Donyapour et al. 2019) with exact weight conservation."""
    if m_init <= 0:
        raise ValueError("m_init must be positive.")
    if rng is None:
        rng = make_rng(seed, tier=seed_tier)
    n_targ = m_init if target_n is None else int(target_n)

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

        chosen, new_w = _revo_resample(
            active["coords"],
            active["weights"],
            target_n=n_targ,
            dist_exp=dist_exp,
            w_min=w_min,
            w_max=w_max,
            max_swaps=max_swaps,
            rng=rng,
        )
        walkers = {k: v[chosen].copy() for k, v in active.items() if k != "weights"}
        walkers["weights"] = new_w

    rem_weight = float(np.sum(walkers["weights"])) if walkers["weights"].size > 0 else 0.0
    wall = time.perf_counter() - t0

    hw = np.concatenate(hitB_weights) if hitB_weights else np.empty(0, dtype=np.float64)
    hcf = np.concatenate(hitB_fc) if hitB_fc else np.empty(0, dtype=np.int64)
    hcl = np.concatenate(hitB_lc) if hitB_lc else np.empty(0, dtype=np.int64)
    hroots = np.concatenate(hitB_roots) if hitB_roots else np.empty(0, dtype=np.int64)

    return build_sampling_result(
        algorithm="REVO_WE",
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
            "target_n": n_targ,
            "tau_steps": tau_steps,
            "dist_exp": dist_exp,
            "n_iters": n_iters_run,
            "remaining_unabsorbed_weight": rem_weight,
        },
    )
