"""Run a sealed layer in immutable blocks; restart recomputes only incomplete blocks."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import psutil
from diffusion import simulate

root=Path(__file__).resolve().parents[1]
def digest(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def stamp(): return datetime.now(timezone.utc).isoformat()

def evaluate(row):
    start=time.perf_counter()
    try:
        p,w,k,work,ties,extinct,rare,overshoot=simulate(row["layer"],int(row["n"]),float(row["p"]),
             float(row["c"]),float(row["eta"]),float(row["dt"]),int(row["seed"]))
        value=dict(p_hat=p,w_hat=w,j_hat=0. if extinct else p*w,w_rare=rare,j_rare=0. if extinct else p*rare,
                   kills=k,work=work,tie_rounds=ties,extinct=extinct,max_overshoot=overshoot,
                   status="extinct" if extinct else "ok",error="")
    except Exception:
        value=dict.fromkeys(("p_hat","w_hat","j_hat","w_rare","j_rare","kills","work","tie_rounds","extinct","max_overshoot"),"")
        value.update(status="failed",error=traceback.format_exc())
    return {**row,**value,"seconds":time.perf_counter()-start,"peak_worker_bytes":psutil.Process().memory_info().peak_wset}

def job():
    arg=argparse.ArgumentParser()
    arg.add_argument("layer",choices=["level","grid"])
    arg.add_argument("--workers",default=2,type=int,choices=[1,2])
    opt=arg.parse_args()
    seal=json.loads((root/"configs/preregistration_sha256.json").read_text(encoding="utf-8-sig"))
    for name,expected in seal.items():
        if digest(root/name)!=expected: raise RuntimeError(f"Registration changed: {name}")
    schedule=list(csv.DictReader((root/"configs/schedule.csv").open(encoding="utf-8")))
    jobs=[r for r in schedule if r["layer"]==opt.layer]
    out=root/"experiments/production"/opt.layer
    out.mkdir(parents=True,exist_ok=True)
    log=out/"attempts.jsonl"
    block_size=64
    registry=json.loads((root/"audit/task_registry.json").read_text())
    task=registry["T06" if opt.layer=="level" else "T09"]
    deadlines=[datetime.fromisoformat(task["deadline"]),
        datetime.fromisoformat(json.loads((root/"audit/clock.json").read_text(encoding="utf-8-sig"))["freeze"])]
    def event(**state):
        with log.open("a",encoding="utf-8") as f:
            f.write(json.dumps({"time":stamp(),**state})+"\n")
    with ProcessPoolExecutor(opt.workers) as pool:
        for idx in range(0,len(jobs),block_size):
            block=jobs[idx:idx+block_size]
            output=out/f"block_{idx//block_size:04d}.csv"
            if output.exists():
                with output.open(encoding="utf-8") as f:
                    prior=list(csv.DictReader(f))
                if [r["run_id"] for r in prior]!=[r["run_id"] for r in block]: raise RuntimeError(output)
                continue
            avail=psutil.virtual_memory().available
            mem=sum(proc.memory_info().rss for proc in [psutil.Process(),*psutil.Process().children(recursive=True)] if proc.is_running())
            if datetime.now(timezone.utc)>=min(deadlines) or avail<3*2**30 or mem>min(3*2**30,.7*(avail+mem)):
                event(block=idx,stage="resource_or_time_stop",rss=mem,available=avail);raise SystemExit(2)
            event(block=idx,stage="started",count=len(block),rss=mem,available=avail)
            rows=list(pool.map(evaluate,block,chunksize=8))
            tmp=output.with_suffix(".partial")
            with tmp.open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
            os.replace(tmp,output)
            event(block=idx,stage="finished",failed=sum(r["status"]=="failed" for r in rows),sha256=digest(output))
    print(opt.layer,len(jobs),"scheduled rows across",math.ceil(len(jobs)/block_size),"committed blocks.")
if __name__=="__main__": job()
