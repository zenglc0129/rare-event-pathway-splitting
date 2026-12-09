"""Assess the six preregistered E2 grid/arm reports. No diffusion solver is called."""

import argparse
import json
import math
from pathlib import Path


def outside(interval, tolerance):
    return interval[0] < -tolerance or interval[1] > 1 + tolerance


def quality(result, profile):
    failures = []
    if outside(result["q_range"], 1e-8) or result["left_q_excess_over_dividing_section"] > 1e-8:
        failures.append("committor maximum-principle check")
    if result["pde_residual"] > 1e-7 or result["channel_sum_error"] > 1e-8:
        failures.append("global solve residual or channel conservation")
    for channel, bounds in result["channel_bounds"].items():
        if bounds["absolute_mass_violation"] > 1e-8 or outside(bounds["ratio_range_q_at_least_launch"], 1e-6):
            failures.append(f"raw {channel} field outside range")
    if outside([min(profile["phi"]), max(profile["phi"])], 1e-5) or profile["max_phi_decrease"] > 0.02:
        failures.append("profile range or monotonicity")
    if any(b <= a for a, b in zip(profile["level"], profile["level"][1:])):
        failures.append("non-increasing levels")
    if any(len(profile[name]) != profile["count"] for name in ("phi", "mean_chi", "level", "level_diagnostics")):
        failures.append("incomplete profile")
    solved = 0
    for i, row in enumerate(profile["level_diagnostics"]):
        status = row["status"]
        if status == "solved":
            solved += 1
            if row["normalizer_relative_error"] > 1e-6:
                failures.append(f"level {i} survival-weight identity")
            if max(row["backward_residuals_second_first_norm"]) > 1e-10:
                failures.append(f"level {i} linear backward residual")
            if abs(profile["mean_chi"][i] - profile["w"]) > 1e-5:
                failures.append(f"level {i} channel martingale")
        elif status not in ("launch_identity", "terminal_identity", "saturated_identity"):
            failures.append(f"level {i} {status}")
    if solved == 0:
        failures.append("no interior level solved")
    return failures


def adjudicate(reports):
    locations = (-0.85, -0.12)
    resolutions = ((241, 24), (401, 24), (601, 24), (601, 48))
    indexed = {}
    issues = []
    peclet_warning = []
    for result in reports:
        arm, grid = result["x_bif"], result["grid"]
        if (arm not in locations or grid not in (241, 401, 601)
                or result["noise"] != .06 or result["bias"] != .2 or result["eta"] != .08
                or result["gamma_bath"] != 0 or result["w_bif"] != .18
                or result["alpha_asym"] != .15 or result["kappa_neck"] != 2
                or result["disk_radii"] != [.2,.2] or result["disk_centers"] != [[-1.,0.],[1.,0.]]
                or result["reflecting_box"] != [[-1.8,1.8],[-2.,2.]] or result["launch"] != [-.55,0.]
                or result["dtype"] != "float64"):
            issues.append(f"arm {arm} grid {grid} model mismatch")
        if result["max_cell_peclet"] > 1:
            peclet_warning.append([arm, grid, result["max_cell_peclet"]])
        for profile in result["profiles"]:
            key = (arm, grid, profile["count"])
            if key in indexed:
                issues.append(f"duplicate report {key}")
            indexed[key] = profile
            issues.extend(f"{key}: {reason}" for reason in quality(result, profile))
    expected = {(arm, grid, count) for arm in locations for grid, count in resolutions}
    if set(indexed) != expected:
        return {"decision":"INCOMPLETE", "missing": sorted(expected-set(indexed)),
                "unexpected":sorted(set(indexed)-expected), "issues":issues}
    contrasts = []
    for grid, count in resolutions:
        early, late = (indexed[arm,grid,count] for arm in locations)
        contrasts.append({
            "grid":grid, "levels":count,
            "late_minus_early_depth":late["normalized_depth"]-early["normalized_depth"],
            "delta_p":late["p"]-early["p"], "delta_w_plus":late["w"]-early["w"],
            "delta_lambda":late["lambda_eff"]-early["lambda_eff"],
            "first_interval_widths_over_L":[early["first_interval_width_over_L"],late["first_interval_width_over_L"]],
            "first_level_over_launch":[early["p_start_over_p"],late["p_start_over_p"]],
        })
    signed = [r["late_minus_early_depth"] for r in contrasts]
    refinements = {}
    for arm in locations:
        vals = [indexed[arm,g,n]["normalized_depth"] for g,n in resolutions]
        refinements[str(arm)] = [abs(vals[2]-vals[1])/max(abs(vals[2]),1e-15),
                                  abs(vals[3]-vals[2])/max(abs(vals[3]),1e-15)]
    finest = [indexed[a,601,48] for a in locations]
    # These envelopes concern quadrature conditional on exact sampled ordinates.
    # In a slightly nonmonotone numerical profile they are sensitivity measures.
    envelope = [finest[1]["left_rectangle_sum_over_L"]-finest[0]["right_rectangle_sum_over_L"],
                finest[1]["right_rectangle_sum_over_L"]-finest[0]["left_rectangle_sum_over_L"]]
    envelope_sign_resolved = min(envelope)*max(envelope)>0 and envelope[0]*signed[-1]>0
    if issues or not (all(x < 0 for x in signed) or all(x > 0 for x in signed)):
        decision = "INCONCLUSIVE"
    elif (any(x>.10 for v in refinements.values() for x in v)
          or not envelope_sign_resolved
          or any(p["max_phi_decrease"]>1e-8 for p in finest)
          or abs(signed[-1]) <= max(abs(signed[2]-signed[1]), abs(signed[3]-signed[2]))):
        decision = "GRID_TREND_ONLY"
    else:
        decision = "RESOLVED_ON_TESTED_GRIDS"
    return {"decision":decision, "issues":issues, "contrasts":contrasts,
            "relative_changes_401_to_601_then_24_to_48_by_arm":refinements,
            "conditional_rectangle_contrast":envelope,
            "peclet_above_one_by_grid_arm":peclet_warning,
            "scope":"Discrete 2D model and registered resolutions. No continuum error certificate or matched-rarity assumption."}


def finite_json(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    def check_finite(item):
        if isinstance(item, dict):
            return all(check_finite(v) for v in item.values())
        if isinstance(item, list):
            return all(check_finite(v) for v in item)
        return not isinstance(item, float) or math.isfinite(item)
    if not check_finite(data):
        raise ValueError(f"nonfinite diagnostic in {path}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(adjudicate([finite_json(p) for p in args.reports]), stream, indent=2, allow_nan=False)
