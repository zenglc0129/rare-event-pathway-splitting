"""Run once in a fresh output directory. Retain partial evidence on resource stops."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import monotonic, sleep

import psutil


HERE = Path(__file__).resolve().parent
LIMIT = 3 * 1024**3


def dump(path, obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    out=ap.parse_args().out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    cache=out/"numba_cache"
    cache.mkdir()
    env=os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS",
                "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"):
        env[key]="1"
    env.update(CUDA_VISIBLE_DEVICES="-1",PYTHONDONTWRITEBYTECODE="1",NUMBA_CACHE_DIR=str(cache))
    me=psutil.Process()
    allowed=me.cpu_affinity()
    cores=allowed[::2][:4] if len(allowed)>=7 else allowed[:4]
    if len(cores)<4:
        raise RuntimeError("four logical CPUs unavailable")
    me.cpu_affinity(cores)
    start=monotonic()
    deadline=start+600
    clock0=datetime.now(timezone.utc).isoformat()
    groups=[]
    live=[]
    handles=[]
    logs=[]
    raw=[]
    recent=0

    def observe():
        nonlocal recent
        tree=[me,*me.children(recursive=True)]
        rss=0
        for proc in tree:
            try:
                rss+=proc.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        recent=rss
        free=psutil.virtual_memory().available
        if rss>.94*LIMIT or free < 1024**3:
            raise MemoryError(f"precautionary resident memory stop: {rss} bytes, {free} available")
        if monotonic()>deadline:
            raise TimeoutError("ten-minute pilot wall limit")
        return rss

    try:
        for phase,width in [("prepare",1),("sample",1),("sample",2),("sample",4)]:
            live.clear()
            peak=observe()
            free0=psutil.virtual_memory().available
            wall0=monotonic()
            for rank in range(width):
                # Serialize process import peaks; measured production starts together.
                # Project next worker RSS from existing single-worker peaks before dispatch.
                if rank and groups:
                    observed_one=max(g["peak_tree_rss_bytes"] for g in groups if g["width"]==1)
                    if recent+observed_one>.94*LIMIT:
                        raise MemoryError(f"next worker exceeds projected memory budget at width {width}")
                tag=f"{phase}_{width}_{rank}"
                fh=(out/f"{tag}.log").open("x",encoding="utf-8")
                handles.append(fh)
                cmd=[sys.executable,"-B","-u",str(HERE/"pilot_worker.py"),"--out",str(out),
                     "--phase",phase,"--width",str(width),"--rank",str(rank),"--cpu",str(cores[rank])]
                proc=subprocess.Popen(cmd,stdout=fh,stderr=subprocess.STDOUT,env=env)
                live.append(proc)
                event={"command":cmd,"phase":phase,"width":width,"rank":rank,"start_utc":datetime.now(timezone.utc).isoformat()}
                logs.append(event)
                while proc.poll() is None and (phase=="prepare" or not (out/f"{tag}.ready").exists()):
                    peak=max(peak,observe())
                    sleep(.05)
                if proc.poll() not in (None,0):
                    raise RuntimeError(f"{tag} startup failed; see log")
            ready=monotonic()
            if phase=="sample":
                (out/f"go_{width}").touch(exist_ok=False)
            while any(p.poll() is None for p in live):
                peak=max(peak,observe())
                sleep(.025)
            done=monotonic()
            codes=[p.wait() for p in live]
            for event,code in zip(logs[-width:],codes):
                event["exit_code"]=code
            if max(codes)!=0 or min(codes)!=0:
                raise RuntimeError(f"{phase} width {width} failed, codes {codes}")
            g=dict(phase=phase,width=width,peak_tree_rss_bytes=peak,available_before=free0,
                   end_to_end_s=done-wall0,setup_s=ready-wall0,process_exit_codes=codes)
            if phase=="sample":
                rec=[load(out/f"sample_{width}_{i}.json") for i in range(width)]
                rows=[r for v in rec for r in v["rows"]]
                assert len(rows)==len({r["seed"] for r in rows})==64
                barrier_elapsed=done-ready
                g.update(timed_dispatch_to_exit_s=barrier_elapsed,wall_max_worker_s=max(v["worker_sample_s"] for v in rec),
                         steps=sum(r["steps"] for r in rows),force=sum(r["force"] for r in rows),
                         cpu_s=sum(v["worker_cpu_s"] for v in rec),
                         runs_per_s=len(rows)/barrier_elapsed,
                         steps_per_s=sum(r["steps"] for r in rows)/barrier_elapsed,
                         median_single_run_s=statistics.median(r["wall_s"] for r in rows),
                         max_single_run_s=max(r["wall_s"] for r in rows),
                         warm_replay_all_exact=True)
                if raw:
                    baseline={r["seed"]:r for r in raw if r["width"]==1}
                    assert all((r["steps"],r["p_hat"],r["p_plus_hat"])==
                               (baseline[r["seed"]]["steps"],baseline[r["seed"]]["p_hat"],baseline[r["seed"]]["p_plus_hat"])
                               for r in rows)
                raw.extend(dict(width=width,**r) for r in rows)
            groups.append(g)
            print(phase,width,g,flush=True)
            dump(out/f"group_{phase}_{width}.json",g)
    finally:
        for proc in reversed(me.children(recursive=True)):
            try:
                proc.kill()
            except psutil.NoSuchProcess:
                pass
        for fh in handles: fh.close()
        for event,p in zip(logs[-len(live):],live):
            event.setdefault("exit_code",p.poll())
        dump(out/"events.json",dict(start_utc=clock0,end_utc=datetime.now(timezone.utc).isoformat(),
                                    logical_cpu_ids=cores,rss_hard_budget_bytes=LIMIT,events=logs))
        if raw:
            with (out/"per_run.csv").open("x",newline="",encoding="utf-8") as f:
                writer=csv.DictWriter(f,fieldnames=list(raw[0]));writer.writeheader();writer.writerows(raw)
        dump(out/"groups.json",groups)


if __name__=="__main__":
    main()
