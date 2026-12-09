"""Replay every registered direct trajectory and recompute every reported interval."""
from common import HERE, ROOT, digest, peak, read_csv, stamp, verify_seal, write_json
import argparse
import json
import math
import time
from statistics import fmean
import numpy as np

def replay(row, cfg):
    sx, sy = np.random.SeedSequence(int(row['seed'])).spawn(2)
    # Fill each complete coordinate stream once and replay the two-dimensional
    # path in plain Python, without importing the production generator.
    steps = int(row['work'])
    s = math.sqrt(cfg['dt'])
    dx = memoryview(np.random.Generator(np.random.PCG64(sx)).standard_normal(steps)*s)
    dy = memoryview(np.random.Generator(np.random.PCG64(sy)).standard_normal(steps)*s)
    x,y = cfg['p'],0.
    mark = None
    upper=plus=exits=0
    for ax,ay in zip(dx,dy,strict=True):
        x += ax
        y += ay
        if mark is None and x>=cfg['c']:
            mark=y
        if x>=1. or x<=0.:
            exits+=1
            if x>=1.:
                upper+=1
                plus+=int(mark>0.)
            x,y=cfg['p'],0.
            mark=None
    assert exits==int(row['launches']) and x==cfg['p'] and y==0. and mark is None
    assert (upper,plus)==(int(row['upper']),int(row['upper_positive']))
    return steps,exits

def close(actual,wanted):
    assert math.isclose(float(actual),float(wanted),rel_tol=2e-12,abs_tol=1e-14), (actual,wanted)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run',default='run')
    run=(HERE/parser.parse_args().run).resolve(); assert run.parent==HERE
    t=time.perf_counter()
    cfg=verify_seal()
    result=run/'analysis'
    receipt=json.loads((result/'receipt.json').read_text())
    for name,fp in receipt['outputs'].items(): assert fp==digest(result/name)
    dr=read_csv(run/'direct_rows.csv'); am=read_csv(result/'ams_rows.csv')
    rr=json.loads((run/'run_receipt.json').read_text())
    assert rr['rows_sha256']==digest(run/'direct_rows.csv') and rr['seal_sha256']==digest(HERE/'seal.json')
    ss=read_csv(HERE/'schedule.csv')
    assert len(dr)==len(ss)==540 and len(am)==2304
    assert all(all(d[k]==p[k] for k in p) for d,p in zip(dr,ss,strict=True))
    full_schedule={int(r['seed']) for r in read_csv(ROOT/'configs/schedule.csv')}
    seeds={int(r['seed']) for r in dr}
    assert len(seeds)==540 and seeds==set(range(98448,98988)) and not (seeds & full_schedule)
    step_sum=launches=0
    for row in dr:
        steps,nstarts=replay(row,cfg)
        step_sum+=steps; launches+=nstarts
    replay_s=time.perf_counter()-t
    assert all(r['status']=='ok' for r in am+dr)
    ms=read_csv(result/'cost_rmse.csv'); cs=read_csv(result/'costs.csv'); rs=read_csv(result/'rmse_ratios.csv')
    find=lambda records,**keys: next(r for r in records if all(r[k]==str(v) for k,v in keys.items()))
    obs=list(cfg['targets'])
    streams=dict(zip(cfg['bootstrap_stream_order'],np.random.SeedSequence(cfg['bootstrap_seed']).spawn(6),strict=True))
    cells={}
    for n in (16,64,256):
        for method,all_rows in [('AMS',am),('DMC',dr)]:
            rows=sorted((r for r in all_rows if int(r['n'])==n),key=lambda r:int(r['seed']))
            size=len(rows); assert size==(768 if method=='AMS' else 180)
            data=np.array([[(float(r[k])-cfg['targets'][q])**2 for r in rows] for q,k in
                           zip(obs,('p_hat','w_hat','j_hat'),strict=True)]+
                          [[float(r[k]) for r in rows] for k in ('work','seconds')])
            rng=np.random.default_rng(streams[method+str(n)])
            batches=[]
            for _ in range(cfg['bootstrap_replicates']//100):
                sel=rng.integers(0,size,size=(100,size),dtype=np.int32)
                batches.append(np.vstack([np.mean(np.take(v,sel),axis=1) for v in data]))
            boot=np.column_stack(batches)
            boot[:3]=np.sqrt(boot[:3])
            points=np.array([fmean(v) for v in data])
            points[:3]=np.sqrt(points[:3]); cells[n,method]=(points,boot)
            cost=find(cs,method=method,matched_n=n)
            assert int(cost['step_sum'])==sum(int(r['work']) for r in rows)
            for j,key in enumerate(('mean_steps','mean_seconds'),3):
                close(cost[key],points[j])
                lo,hi=np.quantile(boot[j],[.025,.975]); close(cost[key+'_lo'],lo); close(cost[key+'_hi'],hi)
            for j,q in enumerate(obs):
                out=find(ms,method=method,matched_n=n,quantity=q)
                lo,hi=np.quantile(boot[j],[.025,.975]); close(out['rmse'],points[j]);close(out['rmse_lo'],lo);close(out['rmse_hi'],hi)
                assert int(out['defined'])==size and int(out['missing_or_undefined'])==int(out['failed'])==0
        for j,q in enumerate(obs):
            ratio=find(rs,matched_n=n,quantity=q)
            dp,db=cells[n,'DMC']; ap,ab=cells[n,'AMS']
            close(ratio['direct_over_ams_rmse'],dp[j]/ap[j])
            lo,hi=np.quantile(db[j]/ab[j],[.025,.975]);close(ratio['lower'],lo);close(ratio['upper'],hi)
    write_json(run/'verification.json',dict(verified_utc=stamp(),replayed_ensembles=len(dr),replayed_paths=launches,
               replayed_steps=step_sum,replay_s=replay_s,all_exit_and_channel_counts_match=True,ams_ensembles=len(am),
               verified_core_seeds=len(full_schedule),verified_rmse_rows=len(ms),verified_ratio_rows=len(rs),
               verified_cost_rows=len(cs),bootstrap_replicates=cfg['bootstrap_replicates'],peak_rss_bytes=peak(),
               elapsed_s=time.perf_counter()-t,analysis_receipt_sha256=digest(result/'receipt.json')))
    print(run/'verification.json', time.perf_counter()-t, peak(),flush=True)

if __name__=='__main__':
    main()
