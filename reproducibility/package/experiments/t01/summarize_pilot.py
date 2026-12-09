"""Summarize a completed pilot; project by force budget, not by unmeasured scientific outcomes."""
import argparse
import csv
import json
import statistics
from pathlib import Path


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("run",type=Path)
    d=ap.parse_args().run
    read=lambda p: json.loads(p.read_text(encoding="utf8"))
    g=read(d/"groups.json")
    pre=read(d/"preflight.json")
    with (d/"per_run.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    modes=[a for a in g if a["phase"]=="sample"]
    comparisons=[]
    for a in modes:
        width=a["width"]
        workers=[read(d/f"sample_{width}_{i}.json") for i in range(width)]
        for n in (32,96):
            selected=[r for r in rows if int(r["width"])==width and int(r["n"])==n]
            elapsed=[float(r["wall_s"]) for r in selected]
            comparisons.append(dict(width=width,n=n,repeats=len(selected),mean_s=statistics.mean(elapsed),
                median_s=statistics.median(elapsed),max_s=max(elapsed),
                mean_force=statistics.mean(int(r["force"]) for r in selected),
                max_process_peak_rss_MiB=max(w["process_peak_working_set_bytes"] for w in workers)/2**20,
                max_reference_read_s=max(w["reference_read_s"] for w in workers)))
    rate=modes[-1]["steps_per_s"]
    avg_force=modes[-1]["force"]/64
    # Illustrative fixed work envelopes equivalent to a 50/50 mix of the two
    # measured populations; T05 must price the new model and its refinements.
    tiers=[]
    for label,k in [("low",1200),("medium",6000),("high",36000)]:
        steps=round(k*avg_force)
        parallel=modes[-1]
        # One full fresh four-worker startup per 30 min of steady-state work.
        batches=max(1, __import__("math").ceil((steps/rate)/1800))
        setup=batches*parallel["setup_s"]+g[0]["end_to_end_s"]
        compute=steps/rate
        analysis_reserve=max(60,.10*compute)
        tiers.append(dict(tier=label,baseline_equivalent_runs=k,force_budget=steps,workers=parallel["width"],
            restart_batches=batches,prepare_startup_s=setup,compute_s=compute,
            analysis_validation_reserve_s=analysis_reserve,
            projected_wall_s=1.25*(setup+compute+analysis_reserve),
            kernel_cpu_core_hours=k*parallel["cpu_s"]/64/3600))
    summary=dict(comparisons=comparisons,budget_tiers=tiers,
                 mean_force_per_equivalent_run=avg_force,
                 measured_group_steps_per_second={a["width"]:a["steps_per_s"] for a in modes},
                 efficiencies={a["width"]:a["steps_per_s"]/(a["width"]*modes[0]["steps_per_s"]) for a in modes},
                 raw_rows=len(rows),unique_measured_seeds=len(set(r["seed"] for r in rows)),
                 partial_run01_excluded=True,reference_io=pre["reference_write_s"])
    with (d/"summary.json").open("x",encoding="utf8") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    with (d/"scaling.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(comparisons[0]));w.writeheader();w.writerows(comparisons)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
