"""Summarize a frozen schedule by whole, independent replicates."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta, norm


def exact_interval(k,n):
    return (float(beta.ppf(.025,k,n-k+1)) if k else 0.,
            float(beta.ppf(.975,k+1,n-k)) if k<n else 1.)


def wilson(k,n):
    p=k/n
    z=float(norm.ppf(.975))
    d=1+z*z/n
    c=(p+z*z/(2*n))/d
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h,c+h


def difference(a,b):
    ka,na=a; kb,nb=b
    pa,pb=ka/na,kb/nb
    la,ha=wilson(ka,na); lb,hb=wilson(kb,nb)
    d=pa-pb
    return dict(direction="tangent minus unstratified",risk_difference=d,
                newcombe95=[d-math.hypot(pa-la,hb-pb),d+math.hypot(ha-pa,pb-lb)],
                tangent=[ka,na],unstratified=[kb,nb])


def boot_mean(vals,rng):
    a=np.array(vals,dtype=float)
    if not len(a):
        return None,None
    # Probability-ratio and panel metrics condition on being defined; record their n.
    if len(a)==1:
        return float(a[0]),None
    samples=rng.choice(a,size=(2000,len(a)),replace=True).mean(axis=1)
    return float(a.mean()),np.quantile(samples,[.025,.975]).tolist()


def analyze(path,bootstrap_seed):
    meta=json.loads((path/"metadata.json").read_text())
    rng=np.random.default_rng(bootstrap_seed)
    groups={}
    for job in meta["schedule"]:
        m,s=job["method"],job["seed"]
        record=path/f"{m}_{s}.json"
        row=json.loads(record.read_text()) if record.exists() else dict(status="missing")
        groups.setdefault(m,[]).append(row)
    summary={}; by_level=[]; primary={}
    for arm,planned in groups.items():
        rows=[r for r in planned if r["status"]=="completed"]
        n=len(rows)
        tab=dict(scheduled=len(planned),completed=n,failed=sum(r["status"]=="failed" for r in planned),
                 missing=sum(r["status"]=="missing" for r in planned))
        summary[arm]=tab
        if not n:
            continue
        for key in ("miss_plus","zero_total","descriptive_eligible"):
            k=sum(bool(r[key]) for r in rows)
            tab[key]=dict(events=k,denominator=n,rate=k/n,cp95=exact_interval(k,n))
        if arm in ("tangent","unstratified"):
            primary[arm]=(tab["miss_plus"]["events"],n)
        tab["missing_outcome_miss_range"]=[tab["miss_plus"]["events"]/len(planned),
                             (tab["miss_plus"]["events"]+len(planned)-n)/len(planned)]
        for key in ("p_hat","p_plus_hat","w_plus_hat","m_eff","m_surv","force_evals",
                    "replicate_wall_s","simulation_wall_s","remaining_weight","truncated_weight"):
            vals=[r[key] for r in rows if r[key] is not None]
            avg,ci=boot_mean(vals,rng)
            tab[key]=dict(mean=avg,whole_run_bootstrap95=ci,denominator=len(vals))
        tab["remaining_weight_max"]=max(r["remaining_weight"] for r in rows)
        tab["rows_with_positive_residual"]=sum(r["remaining_weight"]>0 for r in rows)
        tab["prd_scope"]=sorted(set(r["prd_status"] for r in rows))
        costkeys=rows[0]["costs"].keys()
        tab["cost_means"]={k:float(np.mean([r["costs"][k] for r in rows])) if all(
            r["costs"].get(k) is not None for r in rows) else None for k in costkeys}
        if rows[0]["physical_horizon"] is None:
            errors={}
            for field,target in [("p_hat","p"),("p_plus_hat","p_plus"),("w_plus_hat","w_plus")]:
                diff=np.array([r[field]-r["reference"][target] for r in rows if r[field] is not None])
                ref=rows[0]["reference"][target]
                avg,ci=boot_mean(diff,rng)
                mse,mseci=boot_mean(diff*diff,rng)
                rmse=math.sqrt(mse) if mse is not None else None
                errors[field]=dict(bias=avg,bias_boot95=ci,rmse=rmse,
                        rmse_boot95=None if mseci is None else [math.sqrt(max(0.,v)) for v in mseci],
                        relative_rmse=rmse/ref if rmse is not None and ref else None,n_defined=len(diff))
            tab["errors_against_801_grid"]=errors
        else:
            tab["physical_horizon"]=rows[0]["physical_horizon"]
            tab["errors_against_801_grid"]=None
        for level in meta["levels"][:-1]:
            panels=[p for r in rows for p in r["panels"] if p["level"]==level]
            if rows[0]["physical_horizon"] is not None: continue
            vals=[p["r_strata"] for p in panels if p["r_strata"] is not None]
            mu,ci=boot_mean(vals,rng)
            by_level.append(dict(method=arm,level=level,scheduled=len(planned),completed=n,
                reached=len(panels),defined=len(vals),mean_r=mu,lower=None if ci is None else ci[0],
                upper=None if ci is None else ci[1],invalid_reference=sum(p["invalid_reference"] for p in panels)))
    effect=None
    if {"tangent","unstratified"}<=primary.keys():
        effect=difference(primary["tangent"],primary["unstratified"])
    return dict(phase=meta["phase"],analysis="unpaired independent replicate design; descriptive secondary intervals",
                bootstrap_seed=bootstrap_seed,bootstrap_draws=2000,arms=summary,primary=effect),by_level


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--bootstrap-seed",type=int,required=True)
    args=ap.parse_args()
    summary,panels=analyze(args.rows,args.bootstrap_seed)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"arm_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")
    if panels:
        with (args.output/"level_diagnostics.csv").open("w",encoding="utf8",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=list(panels[0]))
            writer.writeheader(); writer.writerows(panels)
