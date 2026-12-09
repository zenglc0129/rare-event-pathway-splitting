"""Verify stored path outcomes and compute discrete-time binomial estimates."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta,norm


def exact(k,n):
    if n==0: return None
    return [float(beta.ppf(.025,k,n-k+1)) if k else 0.,
            float(beta.ppf(.975,k+1,n-k)) if k<n else 1.]


def risk_difference(a,b):
    if not a[1] or not b[1]: return None
    def wilson(k,n):
        p=k/n; z=float(norm.ppf(.975)); den=1+z*z/n
        c=(p+z*z/(2*n))/den
        s=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
        return c-s,c+s
    p=a[0]/a[1]; q=b[0]/b[1]
    lo1,hi1=wilson(*a); lo2,hi2=wilson(*b)
    return dict(late_minus_early=p-q,newcombe95=[p-q-math.hypot(p-lo1,hi2-q),
                                                 p-q+math.hypot(hi1-p,q-lo2)])


def report(folder):
    meta=json.loads((folder/"metadata.json").read_text())
    tab={}; comparisons={}
    for arm in ["early","late"]:
        jobs=[s for label,s in meta["jobs"] if label==arm]
        total=meta["n"]*len(jobs)
        a=b=j=c=missing=steps=present=0
        times=[]
        for seed in jobs:
            jf=folder/f"{arm}_{seed}.json"
            if not jf.exists():
                missing+=meta["n"]; continue
            row=json.loads(jf.read_text())
            if row["status"]=="error":
                missing+=meta["n"]; continue
            file=folder/row["pathfile"]
            with file.open("rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==row["path_sha256"]
            with np.load(file,allow_pickle=False) as paths:
                outcome=paths["outcome"]; first=paths["first"]; ticks=paths["steps"]
                assert len(outcome)==meta["n"] and set(np.unique(outcome))<={0,1,2}
                assert np.all((outcome!=2)|(first!=0))
                obs=[int((outcome==1).sum()),int((outcome==2).sum()),
                     int(((outcome==2)&(first>0)).sum()),
                     int(((outcome==0)&(ticks==meta["cap_steps"])).sum()),
                     int(((outcome==0)&(ticks<meta["cap_steps"])).sum()),int(ticks.sum())]
            assert obs==[row[k] for k in ("hit_A","hit_B","hit_B_plus","censored","incomplete","force_evals")]
            a+=obs[0];b+=obs[1];j+=obs[2];c+=obs[3];missing+=obs[4];steps+=obs[5]
            present+=1;times.append(row["elapsed_s"])
        assert a+b+c+missing==total
        def estim(k,n):
            return dict(events=k,denominator=n,point=(k/n if n else None),cp95=exact(k,n))
        rec=dict(planned_paths=total,present_batches=present,batches=len(jobs),A=a,B=b,B_plus=j,
                 censored=c,unknown_due_to_interruption=missing,force_evals=steps,
                 batch_wall_sum_s=sum(times),mean_batch_s=(float(np.mean(times)) if times else None),
                 max_batch_s=(max(times) if times else None))
        if not missing:
            for key,k,n in [("p_T",b,total),("p_plus_T",j,total),("w_plus_T",j,b),("censor_probability",c,total)]:
                rec[key]=estim(k,n)
                comparisons.setdefault(key,{})[arm]=(k,n)
        else:
            rec["point_inference"]="withheld due to missing path outcomes"
        # Two one-sided CP limits at 97.5%, union bound for the eventual probability.
        rec["eventual_p_sensitivity95"]=[exact(b,total)[0],exact(b+c+missing,total)[1]]
        rec["eventual_p_plus_sensitivity95"]=[exact(j,total)[0],exact(j+c+missing,total)[1]]
        tab[arm]=rec
    contrasts={key:risk_difference(val["late"],val["early"]) for key,val in comparisons.items()
               if key!="censor_probability" and len(val)==2}
    return dict(phase=meta["phase"],arms=tab,contrasts=contrasts,
                target="8D Euler-Maruyama model with dt=.0005; restricted first crossing at x=0",
                intervals="two-sided exact binomial by arm; independent Newcombe differences; secondary intervals nominal")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    with args.output.open("x",encoding="utf8") as f:
        json.dump(report(args.rows),f,indent=2,allow_nan=False)
