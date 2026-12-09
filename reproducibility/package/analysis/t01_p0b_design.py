"""Recompute candidate sizes and analytical precision, without drawing any random numbers."""
import argparse
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist


TIERS = {
    "low": (6, 384, 12, 256),
    "medium": (12, 768, 12, 512),
    "high": (24, 1024, 18, 768),
}
LEVEL = range(58000, 84624)
STEP = range(84624, 98448)
REFERENCE = range(99000, 99900)
ANALYSIS = range(99900, 99950)


def compute(release):
    config = release / "configs"
    legacy = json.loads((release / "evidence/historical_seed_registry.json").read_text(encoding="utf-8-sig"))
    registry = json.loads((config / "jcp_seed_registry.json").read_text(encoding="utf-8-sig"))
    old = set()
    for block in legacy["seed_isolation_policy"]["blocks"].values():
        if block["max_seed"] < 100000:
            old.update(range(block["min_seed"], block["max_seed"] + 1))
    with (config / "e1_e3_schedule.csv").open(encoding="utf-8-sig", newline="") as stream:
        schedule = [int(row["seed"]) for row in csv.DictReader(stream)]
    assert len(set(schedule)) == len(schedule) == 384
    old.update(schedule)
    for a, b in registry["optional_8d_reserved_blocks"]:
        old.update(range(a, b + 1))
    old.add(registry["bootstrap_seed"])
    occupied = [*LEVEL, *STEP, *REFERENCE, *ANALYSIS]
    assert len(occupied) == len(set(occupied)) and set(occupied).isdisjoint(old)
    assert 10000 <= min(occupied) <= max(occupied) <= 99999
    size = {}
    for name, (exact_cells, exact_runs, step_cells, step_runs) in TIERS.items():
        first = (exact_cells + 2) * exact_runs
        second = step_cells * step_runs
        assert first <= len(LEVEL) and second <= len(STEP)
        size[name] = dict(level_main_cells=exact_cells, budget_cells_max=2,
                          level_runs_per_cell=exact_runs, level_total_max=first,
                          step_cells=step_cells, step_runs_per_cell=step_runs,
                          step_total=second, total_max=first + second)
    normal = NormalDist()
    z = normal.inv_cdf(1 - 0.05 / 12)
    precision = {}
    for n in sorted({runs for _, a, _, b in TIERS.values() for runs in (a,b)}):
        precision[n] = {k: round(z * sqrt((k - (n-3)/(n-1))/n), 5) for k in (3, 6, 12)}
    return dict(status="T01 planning candidates only", tiers=size,
                variance_ratio_planning_log_halfwidths_6_claim_bonferroni=precision,
                normal_two_sided_z=z, normal_one_sided_z=normal.inv_cdf(1-0.05/6),
                configured_legacy_overlap=sorted(set(occupied) & old),
                legacy_inputs="two historical registries and 384-row E1/E3 schedule only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-release", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compute(args.legacy_release), indent=2))
