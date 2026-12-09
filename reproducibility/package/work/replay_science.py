"""Recompute archived ensembles without touching original registration, records or clock."""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
for item in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMBA_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[item]="1"
from diffusion import simulate

def recompute(row):
    x=simulate(row["layer"],int(row["n"]),float(row["p"]),float(row["c"]),
               float(row["eta"]),float(row["dt"]),int(row["seed"]))
    p,w,k,work,ties,dead,rare,over=x
    exact={"p_hat":p,"w_hat":w,"j_hat":0. if dead else p*w,"w_rare":rare,"j_rare":0. if dead else p*rare,
           "kills":k,"work":work,"tie_rounds":ties,"extinct":dead,"max_overshoot":over}
    return all(v==float(row[key]) or (math.isnan(v) and math.isnan(float(row[key]))) for key,v in exact.items())

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--all",action="store_true",help="recompute all registered physical simulations")
    cli.add_argument("--workers",type=int,choices=[1,2],default=2)
    cli.add_argument("--cache",type=Path,required=True,help="an unarchived directory for temporary compiled kernels")
    args=cli.parse_args()
    os.environ["NUMBA_CACHE_DIR"]=str(args.cache.resolve())
    files=sorted((ROOT/"experiments/production").glob("*/block_*.csv"))
    if not files:raise SystemExit("No registered raw blocks")
    chosen=[]
    seen=set()
    for path in files:
        with path.open(newline="",encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ident=tuple(row[k] for k in ("layer","p","n","c","dt"))
                if args.all or ident not in seen:chosen.append(row)
                seen.add(ident)
    with ProcessPoolExecutor(args.workers) as pool:
        for row,ok in zip(chosen,pool.map(recompute,chosen,chunksize=32)):
            if not ok:raise SystemExit("Scientific replay differs for "+row["run_id"])
    print(json.dumps(dict(checked=len(chosen),cells=len(seen),exact=True)))
