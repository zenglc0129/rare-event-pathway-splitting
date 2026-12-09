"""Post-run check of all stored E4 groups using the prespecified finite laws."""

from collections import defaultdict
import csv
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from math import comb, exp, prod
from pathlib import Path


def expected_neutral():
    # A root has probabilities 1/4 (zero), 291/400 (other), 9/400 (target).
    # Joint miss mass in group k counts k non-target successes and n-k failures.
    n = 160
    return {
        (n-k, 0, k):
        (F(comb(n, k)*3**k, 4**n), F(comb(n, k)*291**k*100**(n-k), 400**n))
        for k in range(n+1)
    }


def expected_trace():
    # Per-root probabilities in units of 1/32 for 0, half and full terminal mass.
    # Among the 7 full-mass outcomes 4 are on-target, 3 are off-target.
    all_counts, missed_counts = defaultdict(int), defaultdict(int)
    weights, off_target = (23, 2, 7), (23, 2, 3)
    for ordered in product(range(3), repeat=6):
        counts = tuple(ordered.count(i) for i in range(3))
        all_counts[counts] += prod(weights[i] for i in ordered)
        missed_counts[counts] += prod(off_target[i] for i in ordered)
    return {key: (F(v,32**6), F(missed_counts[key],32**6)) for key,v in all_counts.items()}


def main():
    release = Path(__file__).resolve().parents[1]
    results = release / "results" / "e4"
    report = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    csv_path = results / "conditional_atoms.csv"
    assert sha256(csv_path.read_bytes()).hexdigest() == report["csv_sha256"]
    assert report["mode"] == "frozen" and not report["seeds"]
    expected = {"neutral":expected_neutral(), "scalar_trace":expected_trace()}
    seen = defaultdict(set)
    eligible = defaultdict(lambda:[F(0),F(0)])
    misses_over = defaultdict(int)
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            model = row["model"]
            key = tuple(int(row[f]) for f in ("zero_roots","half_mass_roots","full_mass_roots"))
            assert key not in seen[model]
            seen[model].add(key)
            mass, joint = expected[model][key]
            miss = joint/mass
            assert mass == F(row["atom_probability"]) and miss == F(row["miss_given_atom"])
            _, n_half, n_full = key
            count = n_half+n_full
            kish = F((n_half+2*n_full)**2,n_half+4*n_full) if count else F(0)
            assert count == int(row["surviving_roots"]) and kish == F(row["kish_roots"])
            w = F(3,100) if model=="neutral" else F(1,2)
            check_exp = exp(-float(kish*w))
            assert abs(check_exp - 0.05) > 1e-8
            is_eligible = kish>0 and check_exp <= 0.05
            assert (row["threshold_eligible"]=="True") == is_eligible
            exact_root_bound=(1-w)**count
            assert F(row["neutral_root_count_bound"]) == exact_root_bound
            misses_over[model] += miss>exact_root_bound
            if is_eligible:
                eligible[model][0] += mass
                eligible[model][1] += joint
    for model, dist in expected.items():
        assert seen[model] == set(dist) and sum(pair[0] for pair in dist.values())==1
        model_report = report["results"][model]
        population = 160 if model=="neutral" else 6
        assert dist[population,0,0][0] == F(model_report["zero_success_probability"])
        p_elig, p_joint = eligible[model]
        assert p_elig == F(model_report["eligible_probability"])
        assert p_joint == F(model_report["eligible_joint_miss_probability"])
        assert p_joint/p_elig == F(model_report["miss_given_eligible"])
        assert misses_over[model] == model_report["mass_vectors_exceeding_neutral_root_count_bound"]
        print(f"{model}: {len(dist)} groups; eligible mass {float(p_elig):.15g}; "
              f"joint eligible and miss {float(p_joint):.15g}; "
              f"conditional miss {float(p_joint/p_elig):.15g}; "
              f"groups above neutral root-count comparator {misses_over[model]}")
    all_half = expected["scalar_trace"][0,6,0]
    assert all_half == (F(1,16**6),F(1,16**6))
    assert eligible["scalar_trace"] == [F(7**6+2**6,32**6), F(3**6+2**6,32**6)]
    print("six half-mass roots: 1/16777216 probability, miss=1, comparator exp(-3)")
    print("all result rows and group denominators independently checked")


if __name__ == "__main__":
    main()
