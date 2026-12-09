"""Replay the sealed strip extension into a new directory and compare scientific fields."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "rare_regime"
PACKAGE = ROOT / "reproducibility/package"


def read_rows(path):
    with path.open(newline="",encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    output = cli.parse_args().output.resolve()
    if output.exists() and any(output.iterdir()):
        cli.error("Use a new or empty output directory to preserve previous runs.")
    output.mkdir(parents=True,exist_ok=True)
    seal_name = "preregistration_sha256.json"
    seal = json.loads((SOURCE / seal_name).read_text(encoding="utf-8"))
    for name in [*seal["inputs"],seal_name]:
        shutil.copyfile(SOURCE/name,output/name)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",NUMBA_NUM_THREADS="1",MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1",NUMBA_CACHE_DIR=str(output/".cache/numba"))
    timings = []
    for stage, script in [("Q04","run_formal.py"),("Q09","analyze.py")]:
        cmd = [sys.executable,"-B",str(SOURCE/"bounded.py"),str(output),stage,str(SOURCE/script),
               "--output",str(output),"--package",str(PACKAGE)]
        started = datetime.now(timezone.utc).isoformat()
        run = subprocess.run(cmd,env=env,timeout=3600,capture_output=True,text=True)
        timings.append(dict(script=script,started_utc=started,returncode=run.returncode,
                            stdout=run.stdout,stderr=run.stderr))
        if run.returncode:
            raise RuntimeError(f"{script} failed. See logs inside {output}: {run.stderr} {run.stdout}")
    old = read_rows(SOURCE/"raw_runs.csv")
    new = read_rows(output/"raw_runs.csv")
    transient = {"wall_s","peak_rss_bytes"}
    assert len(old)==len(new) and len({r["run_id"] for r in new})==len(old)
    for a,b in zip(old,new,strict=True):
        assert {k:v for k,v in a.items() if k not in transient} == {k:v for k,v in b.items() if k not in transient},a["run_id"]
    result = (output/"summary.csv").read_bytes()
    assert result == (SOURCE/"summary.csv").read_bytes()
    proof = dict(raw_rows_matching=len(old),excluded_observational_fields=sorted(transient),
                 summary_sha256=hashlib.sha256(result).hexdigest(),processes=timings)
    (output/"extension_replay.json").write_text(json.dumps(proof,indent=2),encoding="utf-8")
    print(f"{len(old)} registered runs and the complete statistical summary matched.")


if __name__=="__main__":
    main()
