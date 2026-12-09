"""Pathway Reliability Diagnostic (PRD), genealogical ESS, Clopper-Pearson CIs, and cluster bootstrap."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import beta as beta_dist

from erebus.utils.logging_manifest import make_rng


@dataclass(frozen=True)
class PRDReport:
    """Summary of Pathway Reliability Diagnostic metrics for a single run."""

    m_init: int
    m_surv: int
    m_eff: float
    yaglom_ratio: float
    w_blind_95: float
    delta: float


def compute_m_surv(root_weights: np.ndarray) -> int:
    """Count surviving root lineages (W_l > 0)."""
    w = np.asarray(root_weights, dtype=np.float64)
    return int(np.sum(w > 0.0))


def compute_m_eff(root_weights: np.ndarray) -> float:
    """Root-level Kish effective sample size M_eff = (sum W_l)^2 / sum W_l^2."""
    w = np.asarray(root_weights, dtype=np.float64)
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("root weights must be finite and nonnegative")
    scale = float(np.max(w, initial=0.0))
    if scale == 0.0:
        return 0.0
    normalized = w / scale
    s1 = float(np.sum(normalized))
    s2 = float(np.sum(normalized * normalized))
    return float((s1 * s1) / s2)


def exponential_threshold(m_eff: float, delta: float = 0.05) -> float:
    """Minimum known channel share for the neutral-genealogy exponential bound."""
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must lie in (0, 1), got {delta}")
    if not np.isfinite(m_eff) or m_eff < 0:
        raise ValueError("m_eff must be finite and nonnegative")
    return float(-np.log(delta) / m_eff) if m_eff else float("inf")


def classify_prd(
    m_eff: float, channel_share: float | None, *, neutral_genealogy: bool, delta: float = 0.05
) -> str:
    """Classify one named channel. The caller must establish the neutral skeleton model."""
    threshold = exponential_threshold(m_eff, delta)
    if channel_share is not None and not 0.0 <= channel_share <= 1.0:
        raise ValueError("channel_share must lie in [0, 1]")
    if not neutral_genealogy:
        return "outside_scope"
    if not m_eff:
        return "no_surviving_roots"
    if channel_share is None:
        return "unknown_share"
    return "eligible" if channel_share >= threshold else "below_resolution"


def compute_w_blind(m_eff: float, delta: float = 0.05) -> float:
    """Legacy capped plotting statistic. Use classify_prd for a certification decision."""
    return min(1.0, exponential_threshold(m_eff, delta))


def compute_prd_summary(root_weights: np.ndarray, delta: float = 0.05) -> PRDReport:
    """Compute M_surv, M_eff, M_eff/M_surv ratio, and w_blind(delta) from root weights."""
    w = np.asarray(root_weights, dtype=np.float64)
    m_init = int(w.size)
    m_surv = compute_m_surv(w)
    m_eff = compute_m_eff(w)
    ratio = (m_eff / m_surv) if m_surv > 0 else 0.0
    w_blind = compute_w_blind(m_eff, delta=delta)
    return PRDReport(
        m_init=m_init,
        m_surv=m_surv,
        m_eff=m_eff,
        yaglom_ratio=float(ratio),
        w_blind_95=w_blind,
        delta=float(delta),
    )


def levelwise_coalescence_profile(
    level_root_ids: list[np.ndarray],
    level_weights: list[np.ndarray],
    m_init: int,
    levels: list[float] | np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute root-survival and Kish-ESS profile across splitting levels."""
    n_lvls = len(level_root_ids)
    m_surv_arr = np.zeros(n_lvls, dtype=np.int64)
    m_eff_arr = np.zeros(n_lvls, dtype=np.float64)
    surv_frac = np.zeros(n_lvls, dtype=np.float64)

    for r in range(n_lvls):
        rids = np.asarray(level_root_ids[r], dtype=np.int64)
        ws = np.asarray(level_weights[r], dtype=np.float64)
        if rids.size == 0:
            continue
        root_w = np.bincount(rids, weights=ws, minlength=m_init)
        ms = int(np.sum(root_w > 0.0))
        me = compute_m_eff(root_w)
        m_surv_arr[r] = ms
        m_eff_arr[r] = me
        surv_frac[r] = ms / m_init if m_init > 0 else 0.0

    # Incremental coalescence loss fraction between consecutive levels
    coal_rate = np.zeros(max(0, n_lvls - 1), dtype=np.float64)
    for r in range(n_lvls - 1):
        if m_surv_arr[r] > 0:
            coal_rate[r] = max(0.0, 1.0 - (m_surv_arr[r + 1] / m_surv_arr[r]))

    out: dict[str, np.ndarray] = {
        "m_surv": m_surv_arr,
        "m_eff": m_eff_arr,
        "survival_fraction": surv_frac,
        "coalescence_loss": coal_rate,
    }
    if levels is not None:
        out["levels"] = np.asarray(levels, dtype=np.float64)
    return out


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval."""
    if n <= 0:
        return (0.0, 1.0)
    k = int(k)
    n = int(n)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lo, hi)


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score confidence interval for binomial proportions."""
    if n <= 0:
        return (0.0, 1.0)
    from scipy.stats import norm

    z = float(norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def root_lineage_bootstrap_ci(
    root_weights: np.ndarray,
    root_channel_weights: np.ndarray | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 1999,
    seed_tier: str = "exploratory",
) -> dict[str, object]:
    """Root-lineage cluster percentile bootstrap (resampling roots 0..m_init-1, never clones)."""
    w_root = np.asarray(root_weights, dtype=np.float64)
    m = w_root.size
    if m == 0:
        raise ValueError("root_weights must be non-empty.")

    rng = make_rng(seed, tier=seed_tier)
    idx = rng.integers(0, m, size=(n_boot, m))

    w_boot = w_root[idx]  # (n_boot, m)
    p_boot = np.mean(w_boot, axis=1)

    s1 = np.sum(w_boot, axis=1)
    s2 = np.sum(w_boot * w_boot, axis=1)
    m_eff_boot = np.where(s2 > 0.0, (s1 * s1) / s2, 0.0)

    q_lo = 100.0 * (alpha / 2.0)
    q_hi = 100.0 * (1.0 - alpha / 2.0)

    res: dict[str, object] = {
        "n_boot": int(n_boot),
        "m_init": int(m),
        "p_ci": (float(np.percentile(p_boot, q_lo)), float(np.percentile(p_boot, q_hi))),
        "m_eff_ci": (float(np.percentile(m_eff_boot, q_lo)), float(np.percentile(m_eff_boot, q_hi))),
    }

    if root_channel_weights is not None:
        wc = np.asarray(root_channel_weights, dtype=np.float64)
        if wc.shape[0] != m or wc.ndim != 2:
            raise ValueError(f"root_channel_weights must have shape ({m}, K), got {wc.shape}")
        K = wc.shape[1]
        wc_boot = wc[idx]  # (n_boot, m, K)
        pj_boot = np.mean(wc_boot, axis=1)  # (n_boot, K)
        wj_boot = np.full_like(pj_boot, np.nan)
        pos = p_boot > 0.0
        wj_boot[pos] = pj_boot[pos] / p_boot[pos, None]

        pj_cis = [
            (float(np.percentile(pj_boot[:, j], q_lo)), float(np.percentile(pj_boot[:, j], q_hi)))
            for j in range(K)
        ]
        wj_cis = []
        for j in range(K):
            vals = wj_boot[pos, j]
            if vals.size > 0:
                wj_cis.append((float(np.percentile(vals, q_lo)), float(np.percentile(vals, q_hi))))
            else:
                wj_cis.append((float("nan"), float("nan")))
        res["p_channels_ci"] = pj_cis
        res["w_channels_ci"] = wj_cis

    return res
