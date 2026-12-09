"""Independent deterministic reference for the Gaussian endpoint absorption algorithm."""
import csv
import math
import time
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.special import ndtr, roots_legendre

def evaluate(p,dt,nodes):
    tick=time.perf_counter()
    z,wt=roots_legendre(nodes)
    x=(z+1)*.5
    wt=wt*.5
    sigma=math.sqrt(dt)
    def row(points):
        return np.exp(-.5*((np.asarray(points)[:,None]-x[None,:])/sigma)**2)*wt/(math.sqrt(2*math.pi)*sigma)
    op=row(x)
    rhs=ndtr((x-1)/sigma)
    h=solve(np.eye(nodes)-op,rhs)
    ph=float(ndtr((p-1)/sigma)+(row([p])@h)[0])
    return dict(p=p,dt=dt,nodes=nodes,p_grid=ph,w_grid=.5,j_grid=.5*ph,
                residual_inf=float(np.max(abs(h-rhs-op@h))),symmetry=float(max(abs(h+h[::-1]-1))),
                wall_seconds=time.perf_counter()-tick)

if __name__=="__main__":
    rows=[evaluate(.125,step,n) for step in (.004,.001,.00025) for n in (64,128,256,512)]
    path=Path(__file__).resolve().parents[1]/"analysis/discrete_reference.csv"
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for row in rows[3::4]: print(row)
