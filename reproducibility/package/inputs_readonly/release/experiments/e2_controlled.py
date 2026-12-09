"""Controlled two-dimensional bifurcation intervention with fixed absorbing disks."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from erebus.models.model3_highdim_noneq import (
    compute_model3_2d_commitment_profile,
    solve_model3_2d_pde,
)


def run(grid: int, location: float, level_counts: list[int]) -> dict:
    start = time.perf_counter()
    pde = solve_model3_2d_pde(
        D=0.060, delta=0.20, x_bif=location, eta=0.08, nx=grid, ny=grid,
        absorption_centers=((-1.0, 0.0), (1.0, 0.0)), r_A=0.2, r_B=0.2,
    )
    if pde.q_star.dtype != np.float64:
        raise ValueError("E2 requires binary64 fields")
    q_left = pde.q_star[:pde.ix_zero + 1, :]
    point = pde.eval_point(-0.55, 0.0)
    if not 0 < point["p"] < 1 or not 0 < point["w_plus"] < 1:
        raise ValueError("launch requires a nondegenerate probability and positive-channel fraction")
    def channel_bounds(channel):
        # Evaluate before the profile routine's division floor and clipping.
        domain = q_left > 1e-15
        relevant = q_left >= point["p"]
        raw = channel[domain] / q_left[domain]
        at_levels = channel[relevant] / q_left[relevant]
        return {
            "absolute_mass_violation": max(0.0, float(-channel.min()), float((channel-q_left).max())),
            "ratio_range_q_above_floor": [float(raw.min()), float(raw.max())],
            "ratio_range_q_at_least_launch": [float(at_levels.min()), float(at_levels.max())],
            "clipped_cells_q_above_floor": int(np.count_nonzero((raw < 0) | (raw > 1))),
            "cells_q_at_or_below_floor": int(np.count_nonzero(~domain)),
        }
    result = {
        "grid": grid, "x_bif": location, "noise": pde.D, "bias": pde.delta,
        "eta": pde.eta, "gamma_bath": 0.0, "w_bif": 0.18, "alpha_asym": 0.15,
        "kappa_neck": 2.0, "disk_centers": [pde.min_A, pde.min_B],
        "disk_radii": [0.2, 0.2], "launch": [-0.55, 0.0],
        "reflecting_box": [[-1.8, 1.8], [-2.0, 2.0]],
        "q_range": [float(pde.q_star.min()), float(pde.q_star.max())],
        "pde_residual": pde.residual_q_linf, "channel_sum_error": pde.conservation_err_linf,
        "max_cell_peclet": pde.peclet_max, "dtype": str(pde.q_star.dtype), "profiles": [],
        "point": point, "pde_seconds": time.perf_counter() - start,
        "left_q_excess_over_dividing_section": max(0.0, float(q_left.max()-q_left[-1].max())),
        "channel_bounds": {"plus": channel_bounds(pde.p_plus), "minus": channel_bounds(pde.p_minus)},
    }
    for count in level_counts:
        profile = compute_model3_2d_commitment_profile(
            pde, n_levels=count, x0=(-0.55, 0.0), record_diagnostics=True
        )
        log_width = np.diff(np.log(profile.levels)) / profile.abs_ln_p
        drop = max(0.0, float(-np.min(np.diff(profile.phi_plus))))
        result["profiles"].append({
            "count": count, "level": profile.levels.tolist(), "phi": profile.phi_plus.tolist(),
            "mean_chi": profile.mean_chi_plus.tolist(), "p": profile.p, "w": profile.w_plus,
            "lambda_eff": profile.lambda_plus_eff, "lograrity": profile.abs_ln_p,
            "normalized_depth": profile.lambda_plus_eff / profile.abs_ln_p,
            "level_diagnostics": list(profile.level_diagnostics),
            "p_start_over_p": float(profile.levels[1] / profile.p),
            "first_interval_width_over_L": float(log_width[0]),
            "max_phi_decrease": drop,
            "left_rectangle_sum_over_L": float(log_width @ profile.phi_plus[:-1]),
            "right_rectangle_sum_over_L": float(log_width @ profile.phi_plus[1:]),
        })
    result["elapsed_seconds"] = time.perf_counter() - start
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grid", type=int, required=True)
    parser.add_argument("--x-bif", type=float, required=True)
    parser.add_argument("--levels", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a fresh output path")
    if args.grid < 5 or args.grid % 2 == 0 or min(args.levels) < 7:
        parser.error("choose an odd grid and at least seven levels")
    result = run(args.grid, args.x_bif, args.levels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
    print(args.out, result["point"], [r["lambda_eff"] for r in result["profiles"]])


if __name__ == "__main__":
    main()
