"""Algorithm (1): Direct Monte Carlo (non-oracle baseline)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from erebus.algorithms.base import SamplingResult, build_sampling_result
from erebus.utils.logging_manifest import make_rng


def run_direct_mc(
    adapter: Any,
    m_init: int,
    rng: np.random.Generator | None = None,
    seed: int = 1100,
    seed_tier: str = "exploratory",
) -> SamplingResult:
    """Run unbiased Direct Monte Carlo with m_init independent trajectories."""
    if m_init <= 0:
        raise ValueError(f"m_init must be positive, got {m_init}")
    if rng is None:
        rng = make_rng(seed, tier=seed_tier)

    t0 = time.perf_counter()
    walkers = adapter.init_walkers(m_init)
    _, hitB, total_steps, total_force_evals = adapter.advance_walkers(
        walkers, rng=rng, l_target=1.0
    )
    wall = time.perf_counter() - t0

    return build_sampling_result(
        algorithm="DirectMC",
        is_oracle=False,
        m_init=m_init,
        n_channels=adapter.n_channels,
        hit_weights=hitB["weights"],
        hit_channels_first=adapter.fc_to_channel(hitB["fc"]),
        hit_channels_last=adapter.fc_to_channel(hitB["lc"]),
        hit_root_ids=hitB["root_ids"],
        total_steps=total_steps,
        total_force_evals=total_force_evals,
        wall_time_s=wall,
        extra={"score_type": getattr(adapter, "score_type", "markov")},
    )
