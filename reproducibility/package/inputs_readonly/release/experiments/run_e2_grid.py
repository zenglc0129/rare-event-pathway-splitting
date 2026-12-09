"""Execute the six preregistered CPU grid bundles, preserving failures and timings."""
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent
    design = json.loads((here / "e2_design.json").read_text(encoding="utf-8-sig"))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMBA_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    stop = monotonic() + design["time_cap_s"]
    files = []
    with (output / "execution.jsonl").open("x", encoding="utf-8") as entries:
        for grid, counts in design["grids_and_level_counts"].items():
            for i, location in enumerate(design["x_bif"]):
                key = f"grid_{grid}_arm_{i}"
                path = output / (key + ".json")
                cmd = [sys.executable, "-B", "-u", str(here / "e2_controlled.py"),
                       "--grid", grid, "--x-bif", str(location), "--out", str(path),
                       "--levels", *map(str, counts)]
                remaining = stop - monotonic()
                start = monotonic()
                timestamp = datetime.now(timezone.utc).isoformat()
                code = 124
                with (output / (key + ".log")).open("x", encoding="utf-8") as log:
                    if remaining > 0:
                        try:
                            code = subprocess.run(cmd, timeout=remaining, stdout=log,
                                                  stderr=subprocess.STDOUT, env=env).returncode
                        except subprocess.TimeoutExpired:
                            print("time limit reached", file=log)
                event = dict(command=cmd, started_utc=timestamp, elapsed_s=monotonic()-start,
                             exit_code=code, output_exists=path.is_file())
                print(json.dumps(event), file=entries, flush=True)
                print(key, code, round(event["elapsed_s"], 2), flush=True)
                if code == 0 and path.is_file():
                    files.append(path)
    if not files:
        return 1
    decision = subprocess.run([sys.executable, "-B", str(here / "e2_adjudicate.py"),
                               *map(str, files), "--out", str(output / "disposition.json")],
                              timeout=60, env=env)
    return decision.returncode or int(len(files) != 6)


if __name__ == "__main__":
    sys.exit(main())
