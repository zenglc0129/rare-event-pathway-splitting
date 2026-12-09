"""Read-only independent checks for the frozen author-side revision audit."""
import hashlib
import json
import math
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist, mean
import subprocess
import sys

from pypdf import PdfReader


def manifest(path):
    items = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        sha, name = line.split("  ", 1)
        assert name not in items and len(sha) == 64
        items[name] = sha
    return items


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def custody(candidate, audit):
    index = candidate/"SHA256SUMS"
    assert sha(index) == "0317e74934a423d97ea6cd163e85b5035b706cb10b3b9a6ceec229cefc7bdb9d"
    entries = manifest(index)
    actual = {p.relative_to(candidate).as_posix():sha(p) for p in candidate.rglob("*") if p.is_file() and p != index}
    assert entries == actual and len(entries) == 1152
    prior = manifest(audit/"D4_RC1_INPUT_SHA256SUMS.txt")
    changed = sorted(n for n,h in prior.items() if entries[n] != h)
    print("Manifest",sha(index),"entries",len(entries),"RC1 inputs",len(prior),"changed",changed)
    for prefix in ("results/","src/","experiments/","configs/","figures/"):
        names = {n for n in entries if n.startswith(prefix)}
        assert names and all(prior[n] == entries[n] for n in names)
        print(prefix,len(names),"unchanged")


def independent_scalars(candidate):
    half, rare = Fraction(1,2), Fraction(1,1000)
    w = rare/(rare+half)
    within = ((1-w)**2 * rare*(1-rare) + w*w*half*(1-half))/2
    between = ((1-w)**2 * rare*rare + w*w*half*half)/2
    assert within / between == 500
    upper = 6-1
    bounds = [min(upper,max(1,math.sqrt(float(within/between))))]
    assert bounds == [5] and all((within/k+between)*(1+k) > (within/5+between)*6 for k in range(1,5))
    ess=(99+.7)**2/(99+.7**2)
    assert math.log(20)/.03 < ess < 100 and math.exp(-.03*ess) < .05
    print("k0, kmax at C=6", math.sqrt(within/between), upper, "real threshold and test weights",math.log(20)/.03,ess)

    for arm in ("WE1D","REVO"):
        rows=[json.loads(p.read_text()) for p in (candidate/"results/e1_e3").glob(arm+"_*.json")]
        assert len(rows)==64
        print(arm,"mean terminal-weight founder ESS",mean(r["m_eff"] for r in rows),"remaining-positive",sum(r["remaining_weight"]>0 for r in rows))

    counts=json.loads((candidate/"data/processed/day3_model2_stat_tables.json").read_text())["prd_aggregate_by_method"]
    print("historical eligible",[(arm,counts[arm]["total_reps"],counts[arm]["total_applicable"],counts[arm]["total_violations"]) for arm in ("AMS_q","CGS_q","IOWS_q","IOWS_qtilde","CSS_Oracle")])


def wilson(k,n):
    p=k/n
    z=NormalDist().inv_cdf(.975)
    center=p+z*z/(2*n)
    delta=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    denom=1+z*z/n
    return (center-delta)/denom,(center+delta)/denom


def amendments(candidate):
    numerical=candidate/"results"
    err=[]
    depth_err=[]
    mean_err=[]
    nprof=0
    for f in sorted((numerical/"e2_grid").glob("grid_*.json")):
        for profile in json.loads(f.read_text())["profiles"]:
            nprof+=1
            for phi,d in zip(profile["phi"],profile["level_diagnostics"]):
                if d["status"]=="solved":
                    norm=d["normalizer"]
                    mu=d["first_moment_numerator"]/norm
                    moment=d["second_moment_numerator"]/norm
                    err.append(abs(phi-(moment-mu*mu)/(mu*(1-mu))))
                    mean_err.append(abs(mu-profile["w"]))
            ell=profile["level"]; v=profile["phi"]
            total=sum(.5*(v[i+1]+v[i])*math.log(ell[i+1]/ell[i]) for i in range(len(v)-1))
            depth_err.append(abs(total-profile["lambda_eff"]))
    print("planar profiles, solved ordinates, max phi error, max mean-weight difference, max depth error",nprof,len(err),max(err),max(mean_err),max(depth_err))
    assert nprof==8 and max(err)<1e-10 and max(depth_err)<1e-11
    pca=json.loads((candidate/"evidence/pca_cleanroom_results.json").read_text())["part4_sde_and_frobenius_audit"]["per_omega1"]
    errors=[v["rel_frob_C1_vs_D2a_denom_D2a"] for v in pca.values()]
    print("PCA sampled-covariance denominators, four errors",errors)
    assert round(100*min(errors))==28 and round(100*max(errors))==63
    run=json.loads((numerical/"e2_8d_summary.json").read_text())
    n=1048576; late=2/n; early=9/n; diff=late-early
    ll,ul=wilson(2,n); le,ue=wilson(9,n)
    lo=diff-math.hypot(late-ll,ue-early); hi=diff+math.hypot(ul-late,early-le)
    c=run["contrasts"]["p_plus_T"]
    assert max(abs(a-b) for a,b in zip((diff,lo,hi),(c["late_minus_early"],*c["newcombe95"])))<1e-16
    print("8D launch-based difference, 95% Newcombe, and separate conditional difference",diff,lo,hi,2/9-9/62)


def typeset(candidate,audit):
    for n in ("main_jcp_revised","supplement_jcp_revised"):
        original=candidate/(n+".pdf"); rebuild=audit/"d5_a5_build"/(n+".pdf")
        a=PdfReader(original);b=PdfReader(rebuild)
        assert len(a.pages)==len(b.pages) and all(x.extract_text()==y.extract_text() for x,y in zip(a.pages,b.pages))
        def pixels(path):
            return subprocess.run(["pdftoppm","-scale-to","650",str(path)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout
        x=pixels(original); y=pixels(rebuild)
        assert len(x)>650*500*len(a.pages) and x==y
        print(n,"candidate",sha(original),"rebuild",sha(rebuild),"text and RGB match on",len(a.pages),"pages; raster bytes",len(x))


if __name__ == "__main__":
    print("start UTC", datetime.now(timezone.utc).isoformat(),flush=True)
    q=Path(sys.argv[1]).resolve()
    audit=Path(__file__).resolve().parent
    custody(q,audit)
    independent_scalars(q)
    amendments(q)
    typeset(q,audit)
    print("PASS end UTC", datetime.now(timezone.utc).isoformat())
