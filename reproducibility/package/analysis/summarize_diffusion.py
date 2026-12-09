"""Summarize frozen whole-ensemble records and registered comparisons, single CPU."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
from scipy.stats import beta


FRACTION = {'early': .25, 'middle': .5, 'late': .75}
ALPHA = .05/6
DRAWS = 20000


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def write(path, rows):
    keys = dict.fromkeys(k for row in rows for k in row)
    with path.open('x', newline='', encoding='utf-8') as file:
        stream = csv.DictWriter(file, fieldnames=keys); stream.writeheader(); stream.writerows(rows)


def key(row):
    return row['layer'], float(row['p']), row['section'], int(row['n']), float(row['dt'])


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def reference(root):
    path=root/'theory/T05_verified_reference/predictions.csv'
    rows=read(path)+read(root/'theory/budget_predictions.csv')
    specs={(float(v['p']),float(v['f']),int(v['N']),float(v['eta'])):v for v in rows}
    disc=read(root/'analysis/discrete_reference.csv')
    return specs,{(float(r['p']),float(r['dt'])):r for r in disc if int(r['nodes'])==512}


def collect(schedule, data, layer):
    plan = {r['run_id']:r for r in schedule if layer=='all' or r['layer']==layer}
    if len(plan)!=sum(layer=='all' or r['layer']==layer for r in schedule): raise ValueError('duplicate scheduled run')
    if len({r['seed'] for r in schedule})!=len(schedule): raise ValueError('duplicate formal seed')
    matched={}; provenance={}
    for part in (('level','grid') if layer=='all' else (layer,)):
        for path in sorted((data/part).glob('block_*.csv')):
            provenance[path.relative_to(data).as_posix()]=digest(path)
            for row in read(path):
                rid=row['run_id']
                if rid in matched or rid not in plan or any(row.get(c)!=v for c,v in plan[rid].items()):
                    raise ValueError(f'unregistered/duplicate or mutated {rid} in {path}')
                matched[rid]=row
    by_cell=defaultdict(list)
    for rid, expected in plan.items():
        row=matched.get(rid,{**expected,'status':'unrecorded','error':''}); by_cell[key(expected)].append(row)
    return by_cell, provenance


def checked(row):
    status=row['status']
    if status not in ('ok','extinct','failed','unrecorded'): raise ValueError(status)
    if status not in ('ok','extinct'): return False
    P,W,J,WR,JR=[float(row[k]) for k in ('p_hat','w_hat','j_hat','w_rare','j_rare')]
    assert 0<=P<=1 and 0<=J<=P+1e-14 and 0<=JR<=P+1e-14
    assert int(row['work'])>=0 and int(row['kills'])>=0 and int(row['tie_rounds'])>=0
    assert float(row['max_overshoot'])>=0 and float(row['seconds'])>=0 and int(row['peak_worker_bytes'])>0
    if status=='extinct':
        assert int(row['extinct'])==1 and P==J==JR==0 and np.isnan(W) and np.isnan(WR)
    else:
        assert int(row['extinct'])==0 and P>0 and 0<=WR<=W<=1
        assert math.isclose(P*W,J,rel_tol=1e-12,abs_tol=1e-15)
        assert math.isclose(P*WR,JR,rel_tol=1e-12,abs_tol=1e-15)
    return True


def rng_for(cell):
    layer,p,section,n,dt=cell
    msg=struct.pack('!bdBid',int(layer=='grid'),p,{'early':1,'middle':2,'late':3}[section],n,dt)
    spawn=tuple(int(v) for v in np.frombuffer(hashlib.sha256(msg).digest()[:16],dtype='<u4'))
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(99900,spawn_key=spawn)))


def bootstrap(values, rng, draws):
    # Support extinction without breaking row-wise covariance of P, W and J.
    n,k=values.shape; dist=np.full((draws,k,2),np.nan)
    if n==0: return dist
    for start in range(0,draws,64):
        count=min(64,draws-start); ids=rng.integers(n,size=(count,n),dtype=np.int32)
        for j in range(k):
            x=values[:,j][ids]; valid=np.isfinite(x); size=valid.sum(axis=1); x=np.where(valid,x,0.)
            mu=np.divide(x.sum(axis=1),size,out=np.full(count,np.nan),where=size>0)
            v=np.divide(np.square(np.where(valid,x-mu[:,None],0.)).sum(axis=1),size-1,
                        out=np.full(count,np.nan),where=size>1)
            dist[start:start+count,j,0]=mu; dist[start:start+count,j,1]=v
    return dist


def quant(values, probs):
    valid=values[np.isfinite(values)]
    return np.quantile(valid,probs).tolist() if valid.size else [None]*len(probs)


def variance_bounds(values, tail):
    finite=values[np.isfinite(values)]
    if not len(finite): return None,None
    if np.all(finite>0): return np.exp(np.quantile(np.log(finite),[tail,1-tail])).tolist()
    return quant(finite,[tail,1-tail])


def predictor(ref, obs, truth):
    if ref is None: return None
    rv={'P':'rv_p','W':'rv_w','J':'rv_joint','W_rare':'rv_w','J_rare':'rv_joint'}[obs]
    return tuple(float(ref.get(rv+post,ref[rv]))*truth**2 for post in ('_lo','','_hi'))


def cp(k,n):
    return [float(beta.ppf(.025,k,n-k+1)) if k else 0.,float(beta.ppf(.975,k+1,n-k)) if k<n else 1.] if n else [None,None]


def summarize_cell(cell, rows, specs, disc, draws):
    layer,p,section,n,dt=cell; f=FRACTION[section]; rows=sorted(rows,key=lambda v:int(v['seed']))
    counts=Counter(r['status'] for r in rows); good=[r for r in rows if checked(r)]
    base=dict(layer=layer,p=p,section=section,c=float(rows[0]['c']),n=n,dt=dt)
    header={**base,'planned':len(rows),'complete':len(good),'failed':counts['failed'],
            'unrecorded':counts['unrecorded'],'extinct':counts['extinct']}
    header['extinct_lo'],header['extinct_hi']=cp(counts['extinct'],len(good))
    for col in ('work','seconds','kills','tie_rounds','max_overshoot','peak_worker_bytes'):
        valid=[float(r[col]) for r in rows if r.get(col,'')!='']; header[col+'_observed_n']=len(valid)
        header[col+'_mean']=float(np.mean(valid)) if valid else None; header[col+'_max']=max(valid,default=None)
        header[col+'_sum']=sum(valid) if col in ('work','seconds','kills','tie_rounds') else None
    header['runs_with_ties']=sum(int(r['tie_rounds'])>0 for r in good)
    eta=float(rows[0]['eta']); ref=specs[p,f,n,0.]; rare=specs.get((p,f,n,eta))
    channels=[('P','p_hat',p,ref),('W','w_hat',float(ref['w']),ref),('J','j_hat',float(ref['p_channel']),ref)]
    if rare is not None and p==.125 and section in ('early','late') and n in (16,64,256):
        channels += [('W_rare','w_rare',float(rare['w']),rare),('J_rare','j_rare',float(rare['p_channel']),rare)]
    variables=[v[1] for v in channels]+['work','seconds']
    values=np.array([[float(r[col]) for col in variables] for r in good],float).reshape(len(good),len(variables))
    boot=bootstrap(values,rng_for(cell),draws)
    for off,col in enumerate(('work','seconds'),len(channels)):
        header[col+'_mean_lo'],header[col+'_mean_hi']=quant(boot[:,off,0],[.025,.975])
    out=[]; comparisons=[]; stepstats={}
    for i,(obs,col,truth,pred) in enumerate(channels):
        x=values[:,i]; x=x[np.isfinite(x)]; missing=len(rows)-len(x); R=len(rows)
        m={**base,'quantity':obs,'target':truth,'estimand':'conditional on defined runs' if missing else 'all scheduled runs',
           'defined':len(x),'missing_or_undefined':missing,'zero_count':int(np.sum(x==0))}
        m['zero_lo'],m['zero_hi']=cp(m['zero_count'],len(x)); observed_sum=float(x.sum())
        m['mean_id_lower']=observed_sum/R; m['mean_id_upper']=(observed_sum+missing)/R
        mse_sum=float(np.square(x-truth).sum()); m['mse_id_lower']=mse_sum/R
        m['mse_id_upper']=(mse_sum+missing*max(truth**2,(1-truth)**2))/R
        primary=layer=='level' and p==.125 and n==64 and section in ('early','late') and obs in ('W','J')
        flag={'P':'budget_p','W':'budget_w'}.get(obs)
        budget=bool(flag and int(rows[0][flag]))
        if not len(x):
            if primary or budget:
                comparisons.append({**base,'quantity':obs,'test':'variance_ratio' if primary else 'budget_relative_rmse',
                                    'point':None,'lower':None,'upper':None,'decision':'unresolved'})
            out.append(m); continue
        mean=float(x.mean()); var=float(x.var(ddof=1)) if len(x)>1 else None
        bmean,bvar=boot[:,i,:].T
        # Recover bootstrap MSE about any target from variance and random valid count.
        # The stochastic number of defined values matters when a run becomes extinct.
        if len(x)!=len(good):
            aux=np.column_stack([np.where(np.isfinite(values[:,i]),(values[:,i]-truth)**2,np.nan)])
            bmse=bootstrap(aux,rng_for(cell),draws)[:,0,0]
        else: bmse=(bmean-truth)**2+np.nan_to_num(bvar)*(len(x)-1)/len(x)
        brmse=np.sqrt(np.maximum(bmse,0.)); rmse=math.sqrt(mse_sum/len(x)); m.update(mean=mean,bias=mean-truth,
            variance=var,relative_variance=None if var is None else var/truth**2,rmse=rmse,relative_rmse=rmse/truth,
            mean_mcse=None if var is None else math.sqrt(var/len(x)))
        for metric,vec in [('mean',bmean),('bias',bmean-truth),('variance',bvar),('relative_variance',bvar/truth**2),
                           ('rmse',brmse),('relative_rmse',brmse/truth)]:
            m[metric+'_lo'],m[metric+'_hi']=quant(vec,[.025,.975])
        vlo,vt,vhi=predictor(pred,obs,truth); m.update(predicted_variance=vt,pred_lower=vlo,pred_upper=vhi,
            reference_law='continuous neutral level',empirical_over_theory=None if var is None else var/vt)
        if var is not None:
            qlo,qhi=variance_bounds(bvar,.025); m['ratio_lo']=qlo/vhi; m['ratio_hi']=qhi/vlo
        if obs in ('W','P','J'):
            delta=.025 if obs=='W' else .10*truth
            m['bias_margin']=delta
            m['bias_screen']='inside' if -delta<=m['bias_lo']<=m['bias_hi']<=delta else ('outside' if m['bias_lo']>delta or m['bias_hi']< -delta else 'crosses')
        if layer=='grid':
            stepstats[obs]=bmean
            if obs in ('P','W','J'):
                d=float(disc[p,dt][{'P':'p_grid','W':'w_grid','J':'j_grid'}[obs]])
                m['grid_target']=d; m['grid_bias']=mean-d; m['grid_rmse']=float(np.mean((x-d)**2)**.5)
                m['grid_bias_lo'],m['grid_bias_hi']=quant(bmean-d,[.025,.975]); m['grid_minus_continuous']=d-truth
                bmse_grid=bmse+2*(truth-d)*(bmean-truth)+(truth-d)**2
                m['grid_rmse_lo'],m['grid_rmse_hi']=quant(np.sqrt(np.maximum(0,bmse_grid)),[.025,.975])
        if primary:
            lo,hi=variance_bounds(bvar,ALPHA/2); state='unresolved'
            if lo is not None:
                lo,hi=lo/vhi,hi/vlo
                if not missing and var is not None and var>0 and lo>0 and max(vt-vlo,vhi-vt)/vt<=.02:
                    state='equivalent' if .8<=lo and hi<=1.25 else ('discrepancy' if hi<.8 or lo>1.25 else 'unresolved')
            comparisons.append({**base,'quantity':obs,'test':'variance_ratio','point':m['empirical_over_theory'],
                                'lower':lo,'upper':hi,'decision':state})
        if budget:
            upper=quant(brmse/truth,[1-ALPHA])[0]
            comparisons.append({**base,'quantity':obs,'test':'budget_relative_rmse','point':rmse/truth,
                                'upper':upper,'decision':'attained' if upper<=.25 and not missing else 'unresolved'})
        out.append(m)
    return header,out,comparisons,stepstats


def main(root, out, layer):
    out.mkdir(parents=True,exist_ok=False)
    schedule=root/'configs/schedule.csv'; specs,disc=reference(root)
    cells,hashes=collect(read(schedule),root/'experiments/production',layer)
    costs=[]; metrics=[]; decisions=[]; incomplete=[]; boot_steps={}
    for cell,rows in sorted(cells.items()):
        h,m,d,st=summarize_cell(cell,rows,specs,disc,DRAWS)
        costs.append(h); metrics.extend(m); decisions.extend(d)
        incomplete.extend({'run_id':r['run_id'],'seed':r['seed'],'status':r['status'],'error':r['error']}
                          for r in rows if r['status']!='ok')
        if st: boot_steps[cell]=st
    contrasts=[]
    for (l,p,s,n,dt), fine in sorted(boot_steps.items()):
        coarse=boot_steps.get((l,p,s,n,4*dt))
        if coarse is None: continue
        for obs in fine.keys() & coarse.keys():
            diff=fine[obs]-coarse[obs]; low,high=quant(diff,[.025,.975])
            records=[r for r in metrics if r['layer']==l and r['p']==p and r['section']==s and r['n']==n and r['quantity']==obs]
            actual={r['dt']:r.get('mean') for r in records}
            point=None if actual[dt] is None or actual[4*dt] is None else actual[dt]-actual[4*dt]
            contrasts.append(dict(p=p,section=s,n=n,fine_dt=dt,coarse_dt=4*dt,quantity=obs,
                                  fine_minus_coarse=point,lower=low,upper=high))
    write(out/'cells.csv',costs); write(out/'estimators.csv',metrics); write(out/'decisions.csv',decisions)
    write(out/'grid_steps.csv',contrasts); write(out/'incomplete.csv',incomplete)
    (out/'receipt.json').write_text(json.dumps(dict(analysis_seed=99900,draws=DRAWS,layer=layer,
        schedule_sha256=digest(schedule),script_sha256=digest(Path(__file__)),blocks=hashes,
        planned=sum(r['planned'] for r in costs),completed=sum(r['complete'] for r in costs)),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); parser.add_argument('--layer',choices=['all','level','grid'],default='all')
    args=parser.parse_args(); main(args.root,args.output,args.layer)
