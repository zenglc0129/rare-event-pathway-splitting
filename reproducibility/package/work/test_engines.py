"""Exploratory checks before registration, using only the 1000--1999 namespace."""
import csv
import json
import math
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import integrate
from diffusion import extend_records, simulate, transverse_increment

def checklist(spec):
    layer,n,p,c,dt,seed=spec
    return simulate(layer,n,p,c,.18,dt,seed)

def path_tests():
    # A stored crossing is copied even if two later descendants have very different futures.
    x=np.array([.125,.51,.65]+[0.]*125)
    y=np.array([0.,.21,-.9]+[0.]*125)
    children=[extend_records(x.copy(),y.copy(),3,.02,np.random.default_rng(i),np.random.default_rng(i+10)) for i in (1791,1792)]
    for xs,ys,steps in children:
        assert xs[1]==.51 and ys[np.searchsorted(xs,.5)]==.21 and steps>0
    assert not np.array_equal(children[0][0],children[1][0])
    # Expensive integral formula independently checks characteristic function of strip sampler.
    a,b=.125,.5
    rng=np.random.default_rng(1793)
    draw=np.array([transverse_increment(a,b,rng) for _ in range(20000)])
    measures={}
    for k in (1.,3.,7.):
        expected=(b/a)*math.sinh(a*k)/math.sinh(b*k)
        observed=np.cos(k*draw)
        z=(observed.mean()-expected)/(observed.std(ddof=1)/math.sqrt(len(draw)))
        assert abs(z)<5
        measures[str(k)]=float(z)
    return measures

if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]
    dst=root/"experiments/t05"
    dst.mkdir(exist_ok=True)
    spec=[(l,n,p,p**.75,dt,seed) for l,n,p,dt in
          (("level",512,.125,0.),("level",256,.03125,0.),("grid",256,.125,.004),("grid",256,.125,.00025))
          for seed in range(1760,1776)]
    rows=[]
    forward={}
    for s in spec:
        t=time.perf_counter()
        forward[s]=checklist(s)
        rows.append(dict(layer=s[0],n=s[1],p=s[2],c=s[3],dt=s[4],seed=s[5],seconds=time.perf_counter()-t,
                         work=forward[s][3],status="ok"))
    def equal(a,b):return np.array_equal(a,b,equal_nan=True)
    assert all(equal(checklist(s),forward[s]) for s in reversed(spec))
    with ProcessPoolExecutor(2) as pool:
        assert all(equal(a,forward[s]) for a,s in zip(pool.map(checklist,spec),spec))
    # Simulate interruption between whole-run checkpoints by loading the saved complete rows
    # into an uninitialized process and computing only the second half of the seed list.
    save=dst/"restart_checkpoint.json"
    save.write_text(json.dumps([list(forward[s]) for s in spec[:32]]))
    with ProcessPoolExecutor(1) as pool:
        restored=json.loads(save.read_text())+list(pool.map(checklist,spec[32:]))
    assert all(equal(a,forward[s]) for a,s in zip(restored,spec))
    with (dst/"extreme_cell_timings.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    details=dict(tested=len(spec),order_replay=True,parallel_replay=True,resume_across_complete_runs=True,
                 clone_keeps_first_label=True,distinct_future_realizations=True,strip_characteristic_z=path_tests(),
                 note="Timing first rows include JIT load. Separate motion X, Y and mark RNG streams for grid AMS.")
    (dst/"engine_checks.json").write_text(json.dumps(details,indent=2))
    print(details)
