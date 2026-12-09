"""Model 1: Exact absorbing multi-channel Markov chains and lineage-cloning simulators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from erebus.models.model0_double_well import wilson_ci_95
from erebus.utils.logging_manifest import make_rng


@dataclass(frozen=True)
class Model1ExactResult:
    """Exact CPU FP64 solution from (I - Q)^{-1} R."""

    p: float
    p_channels: np.ndarray
    w_channels: np.ndarray
    q_star: np.ndarray
    p_channels_by_state: np.ndarray
    mean_steps_by_state: np.ndarray
    fundamental_matrix: np.ndarray
    condition_number: float


@dataclass(frozen=True)
class Model1SimResult:
    """Monte Carlo / lineage-cloning simulation summary for Model 1."""

    n_repeats: int
    m: int
    k: int
    p_mean: float
    p_std: float
    p_channels_mean: np.ndarray
    p_channels_std: np.ndarray
    w_channels_mean: np.ndarray
    miss_rate_channels: np.ndarray
    miss_ci95_channels: list[tuple[float, float]]
    mean_successful_lineages: np.ndarray
    total_steps: int


class AbsorbingMarkovChain:
    """General absorbing multi-channel Markov chain in CPU FP64.

    Transient states: 0 .. n_t - 1.
    Absorbing states: [A, B_0, B_1, ..., B_{K-1}] (K + 1 columns in R).
    """

    def __init__(
        self,
        Q: np.ndarray,
        R: np.ndarray,
        state_labels: list[str] | None = None,
        channel_labels: list[str] | None = None,
    ) -> None:
        self.Q = np.asarray(Q, dtype=np.float64)
        self.R = np.asarray(R, dtype=np.float64)
        if self.Q.ndim != 2 or self.Q.shape[0] != self.Q.shape[1]:
            raise ValueError(f"Q must be square, got shape {self.Q.shape}")
        n_t = self.Q.shape[0]
        if self.R.ndim != 2 or self.R.shape[0] != n_t or self.R.shape[1] < 2:
            raise ValueError(f"R must have shape ({n_t}, K+1) with K>=1, got {self.R.shape}")
        if np.any(self.Q < -1e-15) or np.any(self.R < -1e-15):
            raise ValueError("Transition probabilities must be non-negative.")

        row_sums = self.Q.sum(axis=1) + self.R.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-12):
            raise ValueError(f"Row sums of [Q | R] must equal 1, got range [{row_sums.min()}, {row_sums.max()}]")

        self.n_transient = n_t
        self.n_channels = self.R.shape[1] - 1
        self.state_labels = state_labels or [f"s{i}" for i in range(n_t)]
        self.channel_labels = channel_labels or [f"ch{j}" for j in range(self.n_channels)]

    def solve_exact(self, start_state: int = 0) -> Model1ExactResult:
        """Compute exact fundamental matrix N = (I - Q)^{-1} and U = N R in FP64."""
        n_t = self.n_transient
        eye = np.eye(n_t, dtype=np.float64)
        A_sys = eye - self.Q
        cond = float(np.linalg.cond(A_sys))
        N = np.linalg.solve(A_sys, eye)
        U = N @ self.R

        p_channels_by_state = U[:, 1:]
        q_star = p_channels_by_state.sum(axis=1)
        p = float(q_star[start_state])
        p_channels = p_channels_by_state[start_state].copy()
        w_channels = p_channels / p if p > 0.0 else np.zeros_like(p_channels)
        mean_steps = N.sum(axis=1)

        return Model1ExactResult(
            p=p,
            p_channels=p_channels,
            w_channels=w_channels,
            q_star=q_star,
            p_channels_by_state=p_channels_by_state,
            mean_steps_by_state=mean_steps,
            fundamental_matrix=N,
            condition_number=cond,
        )

    def simulate_direct(
        self,
        n_traj: int,
        start_state: int = 0,
        max_steps: int = 100_000,
        rng: np.random.Generator | None = None,
        seed: int = 1001,
        seed_tier: str = "exploratory",
    ) -> dict[str, object]:
        """Vectorized NumPy direct trajectory simulation from start_state to absorption."""
        if rng is None:
            rng = make_rng(seed, tier=seed_tier)
        n_t = self.n_transient
        n_abs = self.R.shape[1]
        P_full = np.hstack([self.Q, self.R])
        cdf = np.cumsum(P_full, axis=1)
        cdf[:, -1] = 1.0  # exact upper bound

        states = np.full(n_traj, start_state, dtype=np.int64)
        active = np.ones(n_traj, dtype=bool)
        absorbed_state = np.full(n_traj, -1, dtype=np.int64)
        total_steps = 0

        step = 0
        while np.any(active) and step < max_steps:
            idx = np.flatnonzero(active)
            n_act = idx.size
            u = rng.random(n_act)
            row_cdfs = cdf[states[idx]]
            # Vectorized inverse CDF sampling: count how many CDF thresholds u exceeds
            next_idx = (u[:, None] >= row_cdfs).sum(axis=1)
            next_idx = np.minimum(next_idx, n_t + n_abs - 1)
            total_steps += n_act

            is_abs = next_idx >= n_t
            if np.any(is_abs):
                abs_mask = idx[is_abs]
                absorbed_state[abs_mask] = next_idx[is_abs] - n_t
                active[abs_mask] = False
            if np.any(~is_abs):
                cont_mask = idx[~is_abs]
                states[cont_mask] = next_idx[~is_abs]
            step += 1

        counts_abs = np.bincount(absorbed_state[absorbed_state >= 0], minlength=n_abs)
        n_done = int(counts_abs.sum())
        n_B_by_ch = counts_abs[1:]
        p_channels_hat = n_B_by_ch / n_done if n_done > 0 else np.zeros(self.n_channels)
        p_hat = float(p_channels_hat.sum())
        w_channels_hat = p_channels_hat / p_hat if p_hat > 0.0 else np.zeros(self.n_channels)
        return {
            "n_traj": int(n_traj),
            "n_completed": n_done,
            "n_truncated": int(np.sum(active)),
            "counts_A": int(counts_abs[0]),
            "counts_B_channels": n_B_by_ch,
            "p_hat": p_hat,
            "p_channels_hat": p_channels_hat,
            "w_channels_hat": w_channels_hat,
            "p_ci95_wilson": wilson_ci_95(int(n_B_by_ch.sum()), n_done),
            "total_steps": int(total_steps),
        }


class TwoStageChannelChain(AbsorbingMarkovChain):
    """Section 5.2 two-stage multi-channel absorbing chain (no switching).

    Transient states: 0 (init), 1..K (in channel j).
    Absorbing states: A, B_1..B_K.
    """

    def __init__(self, pi: np.ndarray | list[float], r: np.ndarray | list[float]) -> None:
        pi_arr = np.asarray(pi, dtype=np.float64)
        r_arr = np.asarray(r, dtype=np.float64)
        if pi_arr.ndim != 1 or r_arr.ndim != 1 or pi_arr.shape != r_arr.shape:
            raise ValueError("pi and r must be 1D arrays of equal length.")
        if not np.isclose(pi_arr.sum(), 1.0, atol=1e-12) or np.any(pi_arr < 0.0):
            raise ValueError("pi must be a valid probability distribution.")
        if np.any(r_arr < 0.0) or np.any(r_arr > 1.0):
            raise ValueError("r entries must lie in [0, 1].")

        K = pi_arr.size
        n_t = 1 + K
        Q = np.zeros((n_t, n_t), dtype=np.float64)
        R = np.zeros((n_t, K + 1), dtype=np.float64)

        # From s0 -> channel state 1 + j with prob pi[j]
        Q[0, 1:] = pi_arr
        # From channel state 1 + j -> B_{j+1} with prob r[j], A with prob 1 - r[j]
        for j in range(K):
            R[1 + j, 0] = 1.0 - r_arr[j]
            R[1 + j, 1 + j] = r_arr[j]

        labels = ["s0"] + [f"ch_{j}" for j in range(K)]
        super().__init__(Q, R, state_labels=labels, channel_labels=[f"ch_{j}" for j in range(K)])
        self.pi = pi_arr
        self.r = r_arr

    def exact_closed_form(self) -> dict[str, object]:
        """Closed-form Section 5.2 quantities p_j, p, w_j."""
        p_j = self.pi * self.r
        p = float(p_j.sum())
        w_j = p_j / p if p > 0.0 else np.zeros_like(p_j)
        return {"p": p, "p_channels": p_j, "w_channels": w_j}

    def miss_probability(self, m: int, k: int) -> np.ndarray:
        """Exact Section 5.2 channel miss probability: [1 - pi_j (1 - (1 - r_j)^k)]^m."""
        return (1.0 - self.pi * (1.0 - (1.0 - self.r) ** k)) ** m

    def miss_lower_bound(self, m: int) -> np.ndarray:
        """Exact Section 5.2 lower bound: (1 - pi_j)^m."""
        return (1.0 - self.pi) ** m

    def simulate_lineage_cloning(
        self,
        m: int,
        k: int,
        n_repeats: int = 1000,
        rng: np.random.Generator | None = None,
        seed: int = 1001,
        seed_tier: str = "exploratory",
    ) -> Model1SimResult:
        """Fast vectorized NumPy lineage-cloning simulator for the 2-stage model."""
        if m <= 0 or k <= 0 or n_repeats <= 0:
            raise ValueError("m, k, and n_repeats must be positive integers.")
        if rng is None:
            rng = make_rng(seed, tier=seed_tier)

        K = self.n_channels
        cdf_pi = np.cumsum(self.pi)
        cdf_pi[-1] = 1.0

        u = rng.random((n_repeats, m))
        channels = np.searchsorted(cdf_pi, u, side="right")
        channels = np.minimum(channels, K - 1)

        succ_counts = rng.binomial(k, self.r[channels])  # (n_repeats, m)

        total_samples_per_rep = m * k
        p_ch_reps = np.empty((n_repeats, K), dtype=np.float64)
        succ_lin_reps = np.empty((n_repeats, K), dtype=np.float64)
        for j in range(K):
            mask_j = channels == j
            hits_j = (succ_counts * mask_j).sum(axis=1)
            p_ch_reps[:, j] = hits_j / total_samples_per_rep
            succ_lin_reps[:, j] = ((succ_counts > 0) & mask_j).sum(axis=1)

        p_reps = p_ch_reps.sum(axis=1)
        valid = p_reps > 0.0
        w_ch_reps = np.full_like(p_ch_reps, np.nan)
        w_ch_reps[valid] = p_ch_reps[valid] / p_reps[valid, None]

        missed = p_ch_reps == 0.0
        miss_counts = missed.sum(axis=0)
        miss_rates = miss_counts / n_repeats
        miss_cis = [wilson_ci_95(int(miss_counts[j]), n_repeats) for j in range(K)]

        return Model1SimResult(
            n_repeats=int(n_repeats),
            m=int(m),
            k=int(k),
            p_mean=float(np.mean(p_reps)),
            p_std=float(np.std(p_reps, ddof=1)) if n_repeats > 1 else 0.0,
            p_channels_mean=np.mean(p_ch_reps, axis=0),
            p_channels_std=np.std(p_ch_reps, axis=0, ddof=1) if n_repeats > 1 else np.zeros(K),
            w_channels_mean=np.nanmean(w_ch_reps, axis=0),
            miss_rate_channels=miss_rates,
            miss_ci95_channels=miss_cis,
            mean_successful_lineages=np.mean(succ_lin_reps, axis=0),
            total_steps=int(n_repeats * m * (1 + k)),
        )


class LStageDualChannelChain(AbsorbingMarkovChain):
    """L-stage dual-channel absorbing Markov chain with inter-channel switching rate gamma.

    Transient states:
      - 0: initial state s0 (transitions with probability pi_0, pi_1 to stage 1 of channel 0, 1)
      - 1 + 2*ell + c: stage ell in {0..L-1} (1..L), channel c in {0, 1}.
    Absorbing states: [A, B_0, B_1].
    """

    def __init__(
        self,
        L: int,
        pi: tuple[float, float] | list[float],
        forward_probs: tuple[float, float] | np.ndarray,
        backward_probs: tuple[float, float] | np.ndarray | None = None,
        gamma: float | tuple[float, float] = 0.0,
        failure_mode: Literal["ladder", "direct"] = "ladder",
    ) -> None:
        if L < 1:
            raise ValueError(f"L must be >= 1, got {L}")
        pi_arr = np.asarray(pi, dtype=np.float64)
        if pi_arr.shape != (2,) or not np.isclose(pi_arr.sum(), 1.0, atol=1e-12) or np.any(pi_arr < 0.0):
            raise ValueError("pi must be a length-2 probability vector.")

        if np.ndim(gamma) == 0:
            gam = np.array([float(gamma), float(gamma)], dtype=np.float64)
        else:
            gam = np.asarray(gamma, dtype=np.float64)
            if gam.shape != (2,):
                raise ValueError("gamma must be scalar or length-2.")

        f_arr = np.asarray(forward_probs, dtype=np.float64)
        if f_arr.shape == (2,):
            f_mat = np.tile(f_arr, (L, 1))
        elif f_arr.shape == (L, 2):
            f_mat = f_arr.copy()
        else:
            raise ValueError(f"forward_probs must have shape (2,) or ({L}, 2), got {f_arr.shape}")

        if backward_probs is None:
            b_mat = 1.0 - f_mat - gam[None, :]
        else:
            b_arr = np.asarray(backward_probs, dtype=np.float64)
            if b_arr.shape == (2,):
                b_mat = np.tile(b_arr, (L, 1))
            elif b_arr.shape == (L, 2):
                b_mat = b_arr.copy()
            else:
                raise ValueError(f"backward_probs must have shape (2,) or ({L}, 2)")

        stay_mat = 1.0 - f_mat - b_mat - gam[None, :]
        if np.any(f_mat < -1e-15) or np.any(b_mat < -1e-15) or np.any(gam < -1e-15) or np.any(stay_mat < -1e-15):
            raise ValueError("All transition probabilities (f, b, gamma, 1-f-b-gamma) must be >= 0.")

        n_t = 1 + 2 * L
        Q = np.zeros((n_t, n_t), dtype=np.float64)
        R = np.zeros((n_t, 3), dtype=np.float64)

        # s0 -> stage 0, channels 0 and 1
        Q[0, 1] = pi_arr[0]
        Q[0, 2] = pi_arr[1]

        for ell in range(L):
            for c in range(2):
                idx = 1 + 2 * ell + c
                f = float(f_mat[ell, c])
                b = float(b_mat[ell, c])
                g = float(gam[c])
                s = max(0.0, float(stay_mat[ell, c]))

                # Self-loop
                Q[idx, idx] += s
                # Switching at same stage
                Q[idx, 1 + 2 * ell + (1 - c)] += g
                # Forward
                if ell < L - 1:
                    Q[idx, 1 + 2 * (ell + 1) + c] += f
                else:
                    R[idx, 1 + c] += f  # B_c
                # Backward / failure
                if failure_mode == "direct" or ell == 0:
                    R[idx, 0] += b  # A
                elif failure_mode == "ladder":
                    Q[idx, 1 + 2 * (ell - 1) + c] += b
                else:
                    raise ValueError(f"Unknown failure_mode: {failure_mode!r}")

        labels = ["s0"] + [f"L{ell + 1}_ch{c}" for ell in range(L) for c in range(2)]
        super().__init__(Q, R, state_labels=labels, channel_labels=["ch_0", "ch_1"])
        self.L = L
        self.pi = pi_arr
        self.forward_probs = f_mat
        self.backward_probs = b_mat
        self.gamma = gam
        self.failure_mode = failure_mode

    def _simulate_batch_from_states(
        self,
        init_states: np.ndarray,
        rng: np.random.Generator,
        max_steps: int = 100_000,
    ) -> tuple[np.ndarray, int]:
        """Simulate trajectories from arbitrary initial transient states until absorption."""
        n = init_states.size
        n_t = self.n_transient
        n_abs = self.R.shape[1]
        P_full = np.hstack([self.Q, self.R])
        cdf = np.cumsum(P_full, axis=1)
        cdf[:, -1] = 1.0

        states = init_states.copy()
        active = np.ones(n, dtype=bool)
        absorbed = np.full(n, -1, dtype=np.int64)
        steps = 0

        it = 0
        while np.any(active) and it < max_steps:
            idx = np.flatnonzero(active)
            n_act = idx.size
            u = rng.random(n_act)
            row_cdfs = cdf[states[idx]]
            nxt = (u[:, None] >= row_cdfs).sum(axis=1)
            nxt = np.minimum(nxt, n_t + n_abs - 1)
            steps += n_act

            is_abs = nxt >= n_t
            if np.any(is_abs):
                abs_idx = idx[is_abs]
                absorbed[abs_idx] = nxt[is_abs] - n_t
                active[abs_idx] = False
            if np.any(~is_abs):
                cont_idx = idx[~is_abs]
                states[cont_idx] = nxt[~is_abs]
            it += 1

        return absorbed, steps

    def simulate_lineage_cloning(
        self,
        m: int,
        k: int,
        split_stage: int = 1,
        n_repeats: int = 500,
        max_steps: int = 100_000,
        rng: np.random.Generator | None = None,
        seed: int = 1001,
        seed_tier: str = "exploratory",
    ) -> Model1SimResult:
        """Simulate m initial lineages cloned into k descendants at split_stage (1..L)."""
        if m <= 0 or k <= 0 or n_repeats <= 0:
            raise ValueError("m, k, and n_repeats must be positive.")
        if not (1 <= split_stage <= self.L):
            raise ValueError(f"split_stage must be in [1, {self.L}], got {split_stage}")
        if rng is None:
            rng = make_rng(seed, tier=seed_tier)

        n_t = self.n_transient
        n_abs = self.R.shape[1]
        P_full = np.hstack([self.Q, self.R])
        cdf = np.cumsum(P_full, axis=1)
        cdf[:, -1] = 1.0

        # Stage 1..L transient state indices for target split_stage
        target_states = {1 + 2 * (split_stage - 1), 1 + 2 * (split_stage - 1) + 1}

        total_init = n_repeats * m
        states = np.zeros(total_init, dtype=np.int64)
        active = np.ones(total_init, dtype=bool)
        reached_split = np.zeros(total_init, dtype=bool)
        split_state = np.full(total_init, -1, dtype=np.int64)
        total_steps = 0

        it = 0
        while np.any(active) and it < max_steps:
            idx = np.flatnonzero(active)
            u = rng.random(idx.size)
            nxt = (u[:, None] >= cdf[states[idx]]).sum(axis=1)
            nxt = np.minimum(nxt, n_t + n_abs - 1)
            total_steps += idx.size

            is_abs = nxt >= n_t
            if np.any(is_abs):
                active[idx[is_abs]] = False

            cont = ~is_abs
            if np.any(cont):
                cont_idx = idx[cont]
                cont_nxt = nxt[cont]
                states[cont_idx] = cont_nxt
                hit_split = np.isin(cont_nxt, list(target_states))
                if np.any(hit_split):
                    hs_idx = cont_idx[hit_split]
                    reached_split[hs_idx] = True
                    split_state[hs_idx] = cont_nxt[hit_split]
                    active[hs_idx] = False
            it += 1

        # Clone surviving lineages into k descendants each
        surv_idx = np.flatnonzero(reached_split)
        n_surv = surv_idx.size
        desc_absorbed = np.zeros((total_init, k), dtype=np.int64)  # default 0 = absorbed in A
        if n_surv > 0:
            clone_init = np.repeat(split_state[surv_idx], k)
            clone_abs, clone_steps = self._simulate_batch_from_states(
                clone_init, rng=rng, max_steps=max_steps
            )
            total_steps += clone_steps
            desc_absorbed[surv_idx] = clone_abs.reshape(n_surv, k)

        desc_absorbed = desc_absorbed.reshape(n_repeats, m, k)
        # Channel 0 hits = absorbed==1, Channel 1 hits = absorbed==2
        p_ch_reps = np.empty((n_repeats, 2), dtype=np.float64)
        succ_lin_reps = np.empty((n_repeats, 2), dtype=np.float64)
        for c in range(2):
            hit_c = desc_absorbed == (1 + c)
            p_ch_reps[:, c] = hit_c.sum(axis=(1, 2)) / (m * k)
            succ_lin_reps[:, c] = (hit_c.sum(axis=2) > 0).sum(axis=1)

        p_reps = p_ch_reps.sum(axis=1)
        valid = p_reps > 0.0
        w_ch_reps = np.full_like(p_ch_reps, np.nan)
        w_ch_reps[valid] = p_ch_reps[valid] / p_reps[valid, None]

        missed = p_ch_reps == 0.0
        miss_counts = missed.sum(axis=0)
        miss_rates = miss_counts / n_repeats
        miss_cis = [wilson_ci_95(int(miss_counts[c]), n_repeats) for c in range(2)]

        return Model1SimResult(
            n_repeats=int(n_repeats),
            m=int(m),
            k=int(k),
            p_mean=float(np.mean(p_reps)),
            p_std=float(np.std(p_reps, ddof=1)) if n_repeats > 1 else 0.0,
            p_channels_mean=np.mean(p_ch_reps, axis=0),
            p_channels_std=np.std(p_ch_reps, axis=0, ddof=1) if n_repeats > 1 else np.zeros(2),
            w_channels_mean=np.nanmean(w_ch_reps, axis=0),
            miss_rate_channels=miss_rates,
            miss_ci95_channels=miss_cis,
            mean_successful_lineages=np.mean(succ_lin_reps, axis=0),
            total_steps=int(total_steps),
        )
