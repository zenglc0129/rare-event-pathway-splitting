"""Scope-sensitive PRD decisions and replay across simulation entry points."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from erebus.algorithms.base import Model2Adapter, Model3Adapter
from erebus.algorithms.ams import run_ams
from erebus.diagnostics import classify_prd, compute_m_eff, compute_w_blind, exponential_threshold
from erebus.models.model3_highdim_noneq import Model3Config


def test_certificate_eligibility():
    assert compute_w_blind(1) == 1
    assert exponential_threshold(1) > 1
    assert classify_prd(1, 1, neutral_genealogy=True) == "below_resolution"
    assert classify_prd(0, 1, neutral_genealogy=True) == "no_surviving_roots"
    assert classify_prd(10, None, neutral_genealogy=True) == "unknown_share"
    assert classify_prd(10, 1, neutral_genealogy=False) == "outside_scope"
    t = exponential_threshold(10)
    assert classify_prd(10, t, neutral_genealogy=True) == "eligible"
    assert classify_prd(10, np.nextafter(t, 0), neutral_genealogy=True) == "below_resolution"
    for scale in (1e-300, 1, 1e300):
        assert compute_m_eff(np.array([scale, scale])) == 2


@pytest.mark.parametrize("factory", [
    lambda: Model2Adapter(x0=(-0.55, -0.20), D=.06, delta=.20, dt=.0005, score_type="geometric"),
    lambda: Model3Adapter(Model3Config()),
])
def test_reused_adapter_uses_new_stream(factory):
    def sample(adapter, seed):
        walkers = adapter.init_walkers(3)
        survivors, _, steps, force = adapter.advance_walkers(
            walkers, np.random.default_rng(seed), l_target=1.0, max_steps_run=1
        )
        assert force == steps == 3
        return survivors["coords"]

    reused = factory()
    first = sample(reused, 1761)
    later = sample(reused, 1762)
    assert not np.array_equal(first, later)
    np.testing.assert_array_equal(later, sample(factory(), 1762))
    np.testing.assert_array_equal(first, sample(reused, 1761))


@pytest.mark.parametrize("factory", [
    lambda: Model2Adapter(x0=(-0.55, -0.20), D=.06, delta=.20, dt=.0005, score_type="geometric"),
    lambda: Model3Adapter(Model3Config()),
])
def test_ams_replay_after_another_seed(factory):
    def draw(adapter, seed):
        return run_ams(adapter, m_init=8, k_kill=1, max_ams_iters=80, seed=seed)

    adapter = factory()
    previous = draw(adapter, 1753)
    continued = draw(adapter, 1754)
    isolated = draw(factory(), 1754)
    assert continued.extra["level_history"] != previous.extra["level_history"]
    assert continued.extra["level_history"] == isolated.extra["level_history"]
    assert continued.total_force_evals == isolated.total_force_evals
    np.testing.assert_array_equal(continued.root_weights, isolated.root_weights)
    np.testing.assert_array_equal(continued.p_channels_hat, isolated.p_channels_hat)
