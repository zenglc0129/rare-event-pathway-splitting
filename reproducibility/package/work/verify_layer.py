"""Verify complete rows, checkpoint digests, status domains and target arithmetic."""
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
root=Path(__file__).resolve().parents[1]
layer=sys.argv[1]
out=root/"experiments/production"/layer
schedule={r["run_id"]:r for r in csv.DictReader((root/"configs/schedule.csv").open()) if r["layer"]==layer}
logs=[json.loads(line) for line in (out/"attempts.jsonl").read_text().splitlines()]
digests={e["block"]//64:e["sha256"] for e in logs if e["stage"]=="finished"}
observed=set()
statuses=Counter()
for path in sorted(out.glob("block_*.csv")):
    index=int(path.stem.split("_")[1])
    assert digests[index]==hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(newline="",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key=r["run_id"]
            assert key not in observed and all(r[k]==v for k,v in schedule[key].items())
            observed.add(key);statuses[r["status"]]+=1
            if r["status"]=="ok":
                p,w,j,rare,jr=map(float,[r[k] for k in ("p_hat","w_hat","j_hat","w_rare","j_rare")])
                assert 0<p<=1 and 0<=rare<=w<=1 and abs(p*w-j)<1e-14 and abs(p*rare-jr)<1e-14
            elif r["status"]=="extinct":
                assert float(r["p_hat"])==float(r["j_hat"])==0 and math.isnan(float(r["w_hat"]))
            else:assert r["status"]=="failed" and r["error"]
assert observed==set(schedule)
report=dict(layer=layer,rows=len(observed),blocks=len(digests),status=dict(statuses),
            verified=["sealed run and seed metadata","unique complete schedule","raw checkpoint SHA-256","joint mass arithmetic","failures retained"])
(root/"audit"/f"verified_{layer}.json").write_text(json.dumps(report,indent=2))
print(report)
