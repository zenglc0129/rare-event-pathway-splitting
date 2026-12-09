"""Controlled full-8D DMC. Only x_bif changes; geometry and launch refer to the early arm."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import platform
import sys
from time import monotonic
import traceback

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import numpy as np

def source_dir():
    if "EREBUS_SOURCE_DIR" in os.environ:
        return Path(os.environ["EREBUS_SOURCE_DIR"]).resolve()
    for root in Path(__file__).resolve().parents:
        for path in (root/"jcp_revision/release/src",root/"src"):
            if (path/"erebus/models/model3_highdim_noneq.py").is_file():
                return path
    raise FileNotFoundError("Set EREBUS_SOURCE_DIR to the project source directory")


sys.path.insert(0,str(source_dir()))
from erebus.models import model3_highdim_noneq as physics
from erebus.utils.logging_manifest import make_rng

ARMS={"early":-.85,"late":-.12}


def clock():
    return datetime.now(timezone.utc).isoformat()


def config(arm):
    return physics.Model3Config(D=.060,delta=.20,gamma_bath=.25,eta=.08,x_bif=ARMS[arm],dt=.0005)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write_json(path,data):
    with path.open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


def propagate(cfg,well,seed,tier,n,max_steps,deadline):
    """Retain path records while calling the stock Numba integrator on the fixed geometry."""
    x=np.tile(well.X_0,(n,1))
    assert x.dtype==np.float64
    mark=(1 if well.u_0[1]>0 else -1) if well.u_0[0]>=0 else 0
    first=np.full(n,mark,dtype=np.int8)
    last=first.copy()
    crossings=np.zeros(n,dtype=np.int32)
    outcome=np.zeros(n,dtype=np.int8)
    steps=np.zeros(n,dtype=np.int64)
    score=np.zeros(n,dtype=np.float64)
    mid=(well.X_A+well.X_B)*.5
    diff=well.X_B-well.X_A
    direction=diff/np.linalg.norm(diff)
    ax,ay=well.u_A[:2]
    bx,by=well.u_B[:2]
    sigma=np.sqrt(2*cfg.D*cfg.dt)
    rng=make_rng(seed,tier=tier)
    buf=rng.standard_normal((32768,8))
    pos=0; force=0; timed_out=False
    while np.any((outcome==0)&(steps<max_steps)):
        if monotonic()>=deadline:
            timed_out=True
            break
        count,pos=physics._nb_advance_batch_model3(
            x,first,last,crossings,score,outcome,steps,buf,pos,1.,max_steps,
            cfg.dt,sigma,physics.Q_SO8,physics.Q_SO8_T,physics.LATENT_BOUNDS_LO,physics.LATENT_BOUNDS_HI,
            ax,ay,cfg.r_A**2,bx,by,cfg.r_B**2,cfg.delta,cfg.x_bif,cfg.w_bif,cfg.alpha_asym,
            cfg.kappa_neck,cfg.gamma_bath,cfg.eta,physics.OMEGA_BATH,physics.C_BATH_X,physics.C_BATH_Y,
            mid,direction,cfg.beta_surr)
        force+=count
        if pos>=len(buf):
            buf=rng.standard_normal((32768,8))
            pos=0
    assert int(steps.sum())==force
    assert np.all((outcome!=2)|(first!=0)), "B absorption without an inherited first-crossing sign"
    return dict(outcome=outcome,first=first,last=last,crossings=crossings,steps=steps),timed_out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase",choices=["exploratory","confirmatory"],required=True)
    ap.add_argument("--paths-per-seed",type=int,required=True)
    ap.add_argument("--batches-per-arm",type=int,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--max-seconds",type=int,required=True)
    args=ap.parse_args()
    if not 10<=args.max_seconds<=18000 or not 1<=args.paths_per_seed<=16384:
        ap.error("Invalid E2 budget")
    first_seeds=(1660,1668) if args.phase=="exploratory" else (56000,57000)
    if not 1<=args.batches_per_arm<=(8 if args.phase=="exploratory" else 64):
        ap.error("Invalid E2 batch count")
    args.output.mkdir(parents=True,exist_ok=False)
    t0=monotonic(); deadline=t0+args.max_seconds
    cfgs=[config("early"),config("late")]
    params0,params1=[asdict(c) for c in cfgs]
    assert {k for k in params0 if params0[k]!=params1[k]}=={"x_bif"}
    wells=physics.find_model3_minima(cfgs[0])
    assert np.linalg.norm(wells.u_0[:2]-wells.u_A[:2])>cfgs[0].r_A
    assert np.linalg.norm(wells.u_0[:2]-wells.u_B[:2])>cfgs[0].r_B
    geometry={k:getattr(wells,k).tolist() for k in ("u_A","u_B","u_0","X_A","X_B","X_0")}
    jobs=[]
    for i in range(args.batches_per_arm):
        for a in (i%2,1-i%2):
            jobs.append((("early","late")[a],first_seeds[a]+i))
    meta=dict(phase=args.phase,started_utc=clock(),n=args.paths_per_seed,cap_steps=1_000_000,
              max_seconds=args.max_seconds,geometry=geometry,arm_parameters=dict(early=params0,late=params1),
              source_module=str(Path(physics.__file__).relative_to(source_dir())),kernel_sha256=digest(physics.__file__),
              runner_sha256=digest(__file__),jobs=jobs,platform=platform.platform(),numpy=np.__version__,
              independent_arm_streams=True,first_crossing="left-to-right at x=0; y linearly interpolated",
              units="one Euler step is one 8D force evaluation")
    write_json(args.output/"metadata.json",meta)
    for arm,seed in jobs:
        cfg=config(arm); stem=f"{arm}_{seed}"; started=monotonic()
        if started>=deadline:
            write_json(args.output/"stop.json",dict(reason="deadline",next_seed=seed,utc=clock()))
            return 124
        try:
            paths,partial=propagate(cfg,wells,seed,args.phase,args.paths_per_seed,1_000_000,deadline)
            pathfile=args.output/(stem+".npz")
            np.savez_compressed(pathfile,**paths)
            out=paths["outcome"]; first=paths["first"]; last=paths["last"]; steps=paths["steps"]
            b=out==2; censor=(out==0)&(steps==1_000_000)
            row=dict(status="timeout" if partial else "completed",arm=arm,seed=seed,scheduled=len(out),
              hit_A=int((out==1).sum()),hit_B=int(b.sum()),hit_B_plus=int((b&(first>0)).sum()),
              hit_B_minus=int((b&(first<0)).sum()),hit_B_plus_last=int((b&(last>0)).sum()),
              recurrent_hits_B=int((b&(paths["crossings"]>1)).sum()),censored=int(censor.sum()),
              incomplete=int(((out==0)&~censor).sum()),force_evals=int(steps.sum()),
              elapsed_s=monotonic()-started,finished_utc=clock(),pathfile=pathfile.name,
              path_sha256=digest(pathfile))
            assert row["hit_A"]+row["hit_B"]+row["censored"]+row["incomplete"]==len(out)
        except Exception as error:
            write_json(args.output/(stem+".json"),dict(status="error",arm=arm,seed=seed,
                       error=str(error),trace=traceback.format_exc(),utc=clock()))
            raise
        write_json(args.output/(stem+".json"),row)
        print(stem,row["status"],"force",row["force_evals"],"elapsed",round(row["elapsed_s"],3),flush=True)
        if partial: return 124
    return 0


if __name__=="__main__":
    raise SystemExit(main())
