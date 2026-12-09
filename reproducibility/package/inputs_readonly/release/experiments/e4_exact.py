"""Enumerate grouped terminal-root mass vectors exactly in two specified models."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, localcontext
from fractions import Fraction as F
from math import comb
from pathlib import Path
from time import perf_counter


def decimal(value):
    return Decimal(value.numerator) / Decimal(value.denominator)


def neutral_bins(config):
    n = config["roots"]
    survival = F(config["terminal_survival"])
    w = F(config["conditional_pathway_fraction"])
    for k in range(n + 1):
        mass = comb(n, k) * survival**k * (1 - survival)**(n - k)
        yield n - k, 0, k, mass, (1 - w)**k


def trace_bins(config):
    n = config["roots"]
    s = F(config["branch_level"])
    reach = F(config["launch_level"]) / s
    w = F(config["conditional_pathway_fraction"])
    if (config["target_offspring"], config["other_offspring"]) != (1, 2):
        raise ValueError("the trace model requires unchanged or two half-weight continuations")
    # Aggregate unit-root mass in half-units. joint_miss includes extinction.
    mass, joint_miss = defaultdict(F), defaultdict(F)
    mass[0] = joint_miss[0] = 1 - reach
    for copies, path_fraction, is_target in ((1, w, True), (2, 1-w, False)):
        for successes in range(copies + 1):
            prob = reach * path_fraction * comb(copies, successes)
            prob *= s**successes * (1-s)**(copies-successes)
            half_units = 2*successes//copies
            mass[half_units] += prob
            if not is_target or successes == 0:
                joint_miss[half_units] += prob
    assert sum(mass.values()) == 1
    assert sum(F(i, 2)*q for i, q in mass.items()) == F(config["launch_level"])
    assert sum(F(i, 2)*(mass[i]-joint_miss[i]) for i in mass) == F(config["launch_level"])*w
    for n0 in range(n + 1):
        for n1 in range(n - n0 + 1):
            counts = (n0, n1, n - n0 - n1)
            prob = F(comb(n, n0) * comb(n - n0, n1))
            cond = F(1)
            for i, count in enumerate(counts):
                prob *= mass[i]**count
                cond *= (joint_miss[i]/mass[i])**count
            yield *counts, prob, cond


def enumerate_model(name, config, delta, cutoff, writer):
    w = F(config["conditional_pathway_fraction"])
    cases = neutral_bins(config) if name == "neutral" else trace_bins(config)
    total = eligible_mass = eligible_miss_mass = zero_mass = F(0)
    count = violating = 0
    for n0, n_half, n_full, mass, miss in cases:
        m_s = n_half + n_full
        m_eff = F((n_half + 2*n_full)**2, n_half + 4*n_full) if m_s else F(0)
        exact_bound = (1-w)**m_s
        eligible = bool(m_eff) and decimal(m_eff*w) >= cutoff
        count += 1
        total += mass
        if not m_s:
            zero_mass += mass
            assert miss == 1 and not eligible
        if name == "scalar_trace" and n_half == config["roots"]:
            assert miss == 1 and m_eff == n_half
            assert eligible and miss > delta
        if eligible:
            eligible_mass += mass
            eligible_miss_mass += mass*miss
        violating += (miss > exact_bound)
        writer.writerow([name, n0, n_half, n_full, str(mass), str(miss),
                         m_s, str(m_eff), str(exact_bound), str(eligible)])
    assert total == 1
    if name == "neutral":
        assert violating == 0 and eligible_miss_mass <= delta*eligible_mass
    else:
        assert violating > 0
    return {
        "grouped_mass_vectors": count,
        "mass_vectors_exceeding_neutral_root_count_bound": violating,
        "zero_success_probability": str(zero_mass),
        "eligible_probability": str(eligible_mass),
        "eligible_joint_miss_probability": str(eligible_miss_mass),
        "miss_given_eligible": str(eligible_miss_mass/eligible_mass) if eligible_mass else None
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true",
                        help="check a separate three-/two-root fixture")
    args = parser.parse_args()
    with localcontext() as ctx:
        ctx.prec = 70
        start = perf_counter()
        timestamp = datetime.now(timezone.utc).isoformat()
        content = args.config.read_bytes()
        params = json.loads(content)
        if args.smoke:
            params["neutral"].update(roots=3, conditional_pathway_fraction="1/2")
            params["scalar_trace"]["roots"] = 2
            params["delta"] = "1/2"
        delta = F(params["delta"])
        cutoff = -decimal(delta).ln()
        # Creating a fresh directory protects earlier exact results.
        args.output.mkdir(parents=True, exist_ok=False)
        path = args.output / "conditional_atoms.csv"
        results = {}
        with path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(["model", "zero_roots", "half_mass_roots", "full_mass_roots",
                             "atom_probability", "miss_given_atom", "surviving_roots",
                             "kish_roots", "neutral_root_count_bound", "threshold_eligible"])
            for name in ("neutral", "scalar_trace"):
                results[name] = enumerate_model(name, params[name], delta, cutoff, writer)
        report = {
            "start_utc": timestamp,
            "wall_seconds": perf_counter()-start,
            "mode": "smoke" if args.smoke else "frozen",
            "effective_parameters": params,
            "seeds": [],
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "input_config_sha256": hashlib.sha256(content).hexdigest(),
            "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "results": results
        }
        (args.output / "summary.json").write_text(json.dumps(report, indent=2)+"\n",
                                                  encoding="utf-8")
        for model, outcome in results.items():
            print(f"{model}: {outcome['grouped_mass_vectors']} grouped terminal mass vectors")
        print(f"mode={report['mode']}; wall_seconds={report['wall_seconds']:.6f}")


if __name__ == "__main__":
    main()
