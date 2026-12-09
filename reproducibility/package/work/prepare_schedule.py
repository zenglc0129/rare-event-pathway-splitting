"""Create the fixed, interleaved high-tier schedule after reference budget inversion."""
import argparse
import csv
import itertools
from pathlib import Path

root=Path(__file__).resolve().parents[1]
sections={"early":.25,"middle":.5,"late":.75}

def cells(layer,np_budget,nw_budget):
    p=.125
    if layer=="level":
        entries=[(p,n,section,0.) for n in (16,32,64,128,256,512) for section in sections]
        entries.extend((.03125,n,section,0.) for n in (16,64,256) for section in ("early","late"))
        entries.extend((p,n,"early",0.) for n in (np_budget,nw_budget))
    else:
        entries=[(p,n,section,dt) for n in (16,64,256) for section in ("early","late") for dt in (.004,.001,.00025)]
    return sorted(set(entries),key=lambda x:(x[0],x[1],sections[x[2]],x[3]))

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--np-budget",required=True,type=int)
    cli.add_argument("--nw-budget",required=True,type=int)
    args=cli.parse_args()
    out=root/"configs/schedule.csv"
    if out.exists(): raise SystemExit("Schedule exists.")
    fields=["run_id","layer","p","c","section","n","dt","seed","rep","eta","budget_p","budget_w"]
    with out.open("x",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for layer,start,r in (("level",58000,1024),("grid",84624,768)):
            conditions=cells(layer,args.np_budget,args.nw_budget)
            for rep,idx in itertools.product(range(r),range(len(conditions))):
                p,n,section,dt=conditions[idx]
                seed=start+idx*r+rep
                eligible=layer=="level" and p==.125 and section=="early"
                w.writerow(dict(run_id=f"{layer}-{seed}",layer=layer,p=p,c=p**(1-sections[section]),section=section,
                                n=n,dt=dt,seed=seed,rep=rep,eta=.18,budget_p=int(eligible and n==args.np_budget),
                                budget_w=int(eligible and n==args.nw_budget)))
if __name__=="__main__":
    main()
