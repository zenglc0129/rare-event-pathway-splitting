"""Launch a preregistered E1/E3 schedule with a hard wall clock including startup."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",required=True,choices=["exploratory","confirmatory"])
    parser.add_argument("--schedule",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--max-seconds",required=True,type=int)
    args=parser.parse_args()
    if not 10<=args.max_seconds<=7*3600:
        parser.error("wall budget must be 10 s to 7 h")
    output=args.output.resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        parser.error("output directory already exists")
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
               NUMBA_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="-1",PYTHONDONTWRITEBYTECODE="1")
    cache=Path(env.get("NUMBA_CACHE_DIR",output.parent/".numba_cache")).resolve()
    env["NUMBA_CACHE_DIR"]=str(cache)
    cmd=[sys.executable,"-B","-u",str(Path(__file__).with_name("e1_ablation.py")),
         "--schedule",str(args.schedule.resolve()),"--output",str(output),
         "--phase",args.phase,"--max-seconds",str(args.max_seconds-2)]
    logfile=output.parent/(output.name+".log")
    started=monotonic()
    with logfile.open("x",encoding="utf8") as log:
        print("utc",datetime.now(timezone.utc).isoformat(),"command",cmd,file=log,flush=True)
        try:
            rc=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,
                              timeout=args.max_seconds).returncode
        except subprocess.TimeoutExpired:
            rc=124
        print("exit",rc,"wall_seconds",monotonic()-started,"utc",
              datetime.now(timezone.utc).isoformat(),file=log,flush=True)
    print(logfile,"exit",rc)
    sys.exit(rc)
