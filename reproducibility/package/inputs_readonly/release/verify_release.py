"""Validate the local release and regenerate numerical summaries without new production draws."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic


ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="fresh directory for verification outputs")
    parser.add_argument("--manifest", action="store_true", help="also check the final SHA256SUMS")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", EREBUS_SOURCE_DIR=str(ROOT/"src"),
               EREBUS_PROJECT_ROOT=str(ROOT), NUMBA_CACHE_DIR=str(out/"numba_cache"))
    if args.manifest:
        manifest = ROOT / "SHA256SUMS"
        listed = set()
        for line in manifest.read_text(encoding="utf-8-sig").splitlines():
            expected, rel = line.split("  ",1)
            path = (ROOT / rel).resolve()
            assert path not in listed, f"duplicate manifest entry {rel}"
            assert path.is_relative_to(ROOT) and digest(path) == expected, rel
            listed.add(path)
        actual = {p for p in ROOT.rglob("*") if p.is_file() and p != manifest
                  and not p.is_relative_to(out)
                  and not {"__pycache__", ".pytest_cache", ".numba_cache"}.intersection(p.parts)
                  and p.suffix not in {".pyc", ".pyo"}}
        assert actual == listed, f"manifest discrepancies: {actual ^ listed}"
        print("Verified manifest files and exact coverage", len(listed), flush=True)
    exp = ROOT / "experiments"
    results = ROOT / "results"
    commands = {
        "regressions":["-m","pytest","-q","-p","no:cacheprovider",str(ROOT/"tests")],
        "neutral_genealogy":[str(ROOT/"checks/d2_blind_generator.py")],
        "iows_mechanics":[str(ROOT/"checks/verify_iows.py")],
        "exact_joint":[str(ROOT/"checks/d3_joint_slots.py")],
        "budget_bounds":[str(ROOT/"checks/check_allocation_bounds.py")],
        "prd_controls":[str(ROOT/"checks/verify_e4_output.py")],
        "local_geometry":[str(ROOT/"checks/check_local.py")],
        "geometry_arms":[str(exp/"summarize_runs.py"),"--rows",str(results/"e1_e3"),
                         "--output",str(out/"e1_e3_tables"),"--bootstrap-seed","99990"],
        "grid":[str(exp/"e2_adjudicate.py"),*map(str,sorted((results/"e2_grid").glob("grid_*.json"))),
                "--out",str(out/"grid.json")],
        "direct_paths":[str(exp/"analyze_dmc.py"),"--rows",str(results/"e2_8d"),
                        "--output",str(out/"e2_8d_summary.json")],
    }
    for label, command in commands.items():
        t0 = monotonic()
        with (out/(label+".log")).open("x", encoding="utf-8") as stream:
            rc = subprocess.run([sys.executable,"-B",*command], cwd=ROOT, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=600).returncode
        print(label, "exit", rc, "seconds", round(monotonic()-t0,3), flush=True)
        if rc:
            raise SystemExit(rc)
    for fresh,stored in [
        ("e1_e3_tables/arm_summary.json","e1_e3_tables/arm_summary.json"),
        ("e1_e3_tables/level_diagnostics.csv","e1_e3_tables/level_diagnostics.csv"),
        ("grid.json","e2_grid/disposition.json"), ("e2_8d_summary.json","e2_8d_summary.json")]:
        left, right = out/fresh, results/stored
        if left.suffix == ".json":
            assert json.loads(left.read_text(encoding="utf-8")) == json.loads(right.read_text(encoding="utf-8")), fresh
        else:
            assert left.read_text(encoding="utf-8") == right.read_text(encoding="utf-8"), fresh
    print("Four regenerated tables agree with the frozen results.", flush=True)


if __name__ == "__main__":
    main()
