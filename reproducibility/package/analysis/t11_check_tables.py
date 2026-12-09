"""Independently check row counts, moments, work and posted block hashes with stdlib only."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, variance


def table(path):
    with path.open(newline='',encoding='utf-8-sig') as h: return list(csv.DictReader(h))


def identity(row):
    return (row['layer'],float(row['p']),row['section'],int(row['n']),float(row['dt']))


def confirm_equal(a,b):
    assert math.isclose(a,b,rel_tol=1e-12,abs_tol=3e-14),(a,b)


def check(root):
    summary=root/'analysis/T11_tables'; results=root/'experiments/production'
    quantities={'P':'p_hat','W':'w_hat','J':'j_hat','W_rare':'w_rare','J_rare':'j_rare'}
    observations=defaultdict(list); known=table(root/'configs/schedule.csv'); sched={v['run_id']:v for v in known}
    totals={}; seen=set(); checked=0
    for layer in ('level','grid'):
        events=[json.loads(line) for line in (results/layer/'attempts.jsonl').read_text().splitlines()]
        athash=[v['sha256'] for v in events if v.get('stage')=='finished']; block_hash=[]; sums=Counter(); statuses=Counter()
        for file in sorted((results/layer).glob('block_*.csv')):
            block_hash.append(hashlib.sha256(file.read_bytes()).hexdigest())
            for r in table(file):
                rid=r['run_id']; assert rid not in seen and all(r[k]==v for k,v in sched[rid].items()); seen.add(rid)
                observations[identity(r)].append(r); statuses[r['status']]+=1
                if r['status'] in ('ok','extinct'):
                    for col in ('kills','work','tie_rounds','extinct'): sums[col]+=int(r[col])
                    sums['zero_p']+=float(r['p_hat'])==0; sums['zero_j']+=float(r['j_hat'])==0
                    sums['zero_rare_j']+=float(r['j_rare'])==0; sums['rows_with_ties']+=int(r['tie_rounds'])>0
                    sums['peak_worker_bytes']=max(sums['peak_worker_bytes'],int(r['peak_worker_bytes']))
                    sums['max_overshoot']=max(sums['max_overshoot'],float(r['max_overshoot']))
                sums['worker_seconds']+=float(r['seconds'])
        assert Counter(block_hash)==Counter(athash)
        time=[datetime.fromisoformat(r['time']) for r in events]
        totals[layer]=dict(**sums,statuses=dict(statuses),blocks=len(block_hash),
                           wall_seconds=(max(time)-min(time)).total_seconds(),
                           start=min(time).isoformat(),end=max(time).isoformat())
    assert seen==set(sched)
    for r in table(summary/'estimators.csv'):
        raw=observations[identity(r)]; col=quantities[r['quantity']]; truth=float(r['target'])
        x=[float(v[col]) for v in raw if v['status'] in ('ok','extinct') and math.isfinite(float(v[col]))];
        assert len(x)==int(r['defined']); confirm_equal(mean(x),float(r['mean'])); confirm_equal(variance(x),float(r['variance']))
        confirm_equal(math.sqrt(mean((z-truth)**2 for z in x)),float(r['rmse'])); checked+=1
    return dict(complete_run_ids=len(seen),cells=len(observations),rows_reaggregated=checked,layers=totals)


if __name__=='__main__':
    print(json.dumps(check(Path(__file__).resolve().parents[1]),indent=2))
