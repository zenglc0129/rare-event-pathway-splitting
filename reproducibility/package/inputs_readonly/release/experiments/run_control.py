"""Run an independently specified scientific control with a hard process timeout."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", choices=("e4", "e2_8d"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    out = args.output.resolve()
    if out.exists():
        parser.error("provide an unused output path")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.control == "e4":
        command = [str(here / "e4_exact.py"), "--config", str(here.parent / "configs/e4_config.json"),
                   "--output", str(out)]
        cap = 60
    else:
        command = [str(here / "controlled_dmc.py"), "--phase", "confirmatory",
                   "--batches-per-arm", "64", "--paths-per-seed", "16384",
                   "--output", str(out), "--max-seconds", "1760"]
        cap = 1800
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMBA_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-B", "-u", *command]
    t0 = monotonic()
    with out.with_suffix(".log").open("x", encoding="utf-8") as log:
        print(json.dumps(dict(start=datetime.now(timezone.utc).isoformat(), command=cmd, cap=cap)),
              file=log, flush=True)
        try:
            rc = subprocess.run(cmd, env=env, timeout=cap, stdout=log, stderr=subprocess.STDOUT).returncode
        except subprocess.TimeoutExpired:
            rc = 124
        print(json.dumps(dict(end=datetime.now(timezone.utc).isoformat(), exit=rc,
                              elapsed_s=monotonic()-t0)), file=log)
    return rc


if __name__ == "__main__":
    sys.exit(main())
