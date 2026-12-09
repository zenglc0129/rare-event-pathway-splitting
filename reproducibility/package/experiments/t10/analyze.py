import time
START = time.perf_counter()
from common import HERE, ROOT, SIZES, digest, peak, read_csv, stamp, verify_seal, write_csv, write_json
import argparse
import json
import math
import numpy as np
from scipy.stats import binom

def as_float(value):
    return float(value) if value not in (None,'') else math.nan

def load_ams(config):
    expected = {r['run_id']:r for r in read_csv(ROOT/'configs/schedule.csv') if r['layer']=='grid' and
                r['section']=='early' and float(r['p'])==config['p'] and float(r['dt'])==config['dt'] and
                int(r['n']) in SIZES}
    receipt = json.loads((ROOT/'analysis/T11_tables/receipt.json').read_text())
    rows = []
    for name, fingerprint in receipt['blocks'].items():
        if not name.startswith('grid/'):
            continue
        file = ROOT/'experiments/production'/name
        if digest(file)!=fingerprint:
            raise ValueError(f'changed historical block {file}')
        for r in read_csv(file):
            if r['run_id'] not in expected:
                continue
            if any(r[k]!=v for k,v in expected[r['run_id']].items()):
                raise ValueError(f'changed historical row {r["run_id"]}')
            rows.append({k:r[k] for k in ('n','rep','seed','run_id','p_hat','w_hat','j_hat','work','seconds',
                         'status','error','peak_worker_bytes')})
    assert len(expected)==len(rows)==len({r['run_id'] for r in rows})==2304
    return rows

def load_direct(dest, config):
    receipt=json.loads((dest/'run_receipt.json').read_text())
    assert receipt['rows_sha256']==digest(dest/'direct_rows.csv') and receipt['seal_sha256']==digest(HERE/'seal.json')
    rows=read_csv(dest/'direct_rows.csv')
    plan=read_csv(HERE/'schedule.csv')
    assert len(rows)==len(plan)==540
    for r, spec in zip(rows,plan,strict=True):
        assert all(r[k]==v for k,v in spec.items())
        if r['status']=='failed':
            assert r['error']
            continue
        m,k,j = int(r['launches']),int(r['upper']),int(r['upper_positive'])
        assert 0<=j<=k<=m==config['budgets'][r['n']]['launches'] and int(r['work'])>=m
        assert float(r['p_hat'])==k/m and float(r['j_hat'])==j/m
        assert (float(r['w_hat'])==j/k and r['status']=='ok') if k else (math.isnan(float(r['w_hat'])) and r['status']=='undefined_W')
        assert 0<int(r['peak_worker_bytes'])<1024**3 and float(r['seconds'])>=0
    return rows

def nanmean(a, axis):
    n=np.isfinite(a).sum(axis=axis)
    return np.divide(np.nansum(a,axis=axis),n,out=np.full(n.shape,np.nan),where=n>0)

def interval(vec):
    finite=vec[np.isfinite(vec)]
    return np.quantile(finite,[.025,.975]).tolist() if len(finite) else [None,None]

def direct_theory(m,p):
    k=np.arange(1,m+1)
    no_hit=math.exp(m*math.log1p(-p))
    return dict(P=math.sqrt(p*(1-p)/m),W=math.sqrt(.25*sum(binom.pmf(k,m,p)/k)/(1-no_hit)),
                J=math.sqrt((p/2)*(1-p/2)/m)),no_hit

def stats(rows,truth,rng,B):
    cols=['p_hat','w_hat','j_hat','work','seconds']
    values=np.array([[as_float(r[k]) for k in cols] for r in rows],float)
    values[:,:3]=(values[:,:3]-truth)**2
    point=nanmean(values,axis=0)
    point[:3]=np.sqrt(point[:3])
    boots=np.empty((B,5))
    for i in range(0,B,40):
        sample=rng.integers(0,len(rows),size=(min(40,B-i),len(rows)),dtype=np.int32)
        boots[i:i+len(sample)]=nanmean(values[sample],axis=1)
    boots[:,:3]=np.sqrt(boots[:,:3])
    return point,boots,np.isfinite(values).sum(axis=0)

def plot(dest, table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(8.05,3.05),layout='constrained')
    for ax,q,title in zip(axes,('P','W','J'),('Upper exit $P$','Positive fraction $W$','Joint probability $J$')):
        for method,color,mark,style,label in [('AMS','#933f16','o','-','Grid AMS'),('DMC','#086b8a','s','--','Direct MC')]:
            a=[v for v in table if v['quantity']==q and v['method']==method and np.isfinite(v['rmse'])]
            x=np.array([v['mean_steps'] for v in a]); y=np.array([v['rmse'] for v in a])
            lo=np.array([v['rmse_lo'] for v in a]); hi=np.array([v['rmse_hi'] for v in a])
            ax.errorbar(x,y,yerr=[np.maximum(y-lo,0),np.maximum(hi-y,0)],color=color,fmt=mark+style,lw=1.3,
                        ms=4,capsize=3,label=label)
        ax.set(xscale='log',yscale='log',title=title,xlabel='Mean Gaussian steps')
        ax.grid(True,which='major',alpha=.25)
    axes[0].set_ylabel('Absolute RMSE')
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(dest/'cost_rmse.pdf',bbox_inches='tight')
    fig.savefig(dest/'cost_rmse.png',dpi=210,bbox_inches='tight')
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='run')
    opt=parser.parse_args()
    run=(HERE/opt.run).resolve()
    if run.parent!=HERE: raise ValueError('choose a child directory in experiments/t10')
    config=verify_seal()
    datasets={'AMS':load_ams(config),'DMC':load_direct(run,config)}
    assert not ({r['seed'] for r in datasets['AMS']}&{r['seed'] for r in datasets['DMC']})
    dst=run/'analysis'
    dst.mkdir(exist_ok=False)
    write_csv(dst/'ams_rows.csv',datasets['AMS'])
    quantities=['P','W','J']
    truth=np.array([config['targets'][q] for q in quantities])
    rngs=iter(np.random.SeedSequence(config['bootstrap_seed']).spawn(6))
    cells=[]; table=[]; ratios=[]
    for n in SIZES:
        budget=config['budgets'][str(n)]
        analytic,undefined_prob=direct_theory(budget['launches'],truth[0])
        outputs={}
        for method,all_rows in datasets.items():
            rows=sorted((r for r in all_rows if int(r['n'])==n),key=lambda r:int(r['seed']))
            expect=768 if method=='AMS' else 180
            assert len(rows)==len({r['seed'] for r in rows})==expect
            allowed=('ok','extinct','failed') if method=='AMS' else ('ok','undefined_W','failed')
            assert all(r['status'] in allowed for r in rows)
            if method=='AMS':
                assert abs(sum(float(r['work']) for r in rows)/len(rows)-budget['ams_mean_steps'])<1e-9
            point,boot,counts=stats(rows,truth,np.random.default_rng(next(rngs)),config['bootstrap_replicates'])
            outputs[method]=(point,boot)
            lo,hi=interval(boot[:,3]); tl,th=interval(boot[:,4])
            cell=dict(method=method,matched_n=n,launches=budget['launches'] if method=='DMC' else '',
                      scheduled=expect,failed=sum(r['status']=='failed' for r in rows),
                      undefined_W=sum(r['status'] in ('extinct','undefined_W') for r in rows),
                      mean_steps=point[3],mean_steps_lo=lo,mean_steps_hi=hi,mean_seconds=point[4],
                      mean_seconds_lo=tl,mean_seconds_hi=th,
                      elapsed_sum=sum(float(r['seconds']) for r in rows),
                      step_sum=sum(int(r['work']) for r in rows if r['work']!=''),
                      peak_worker_bytes=max(int(r['peak_worker_bytes']) for r in rows if r['peak_worker_bytes']!=''),
                      expected_direct_steps=budget['expected_direct_steps'] if method=='DMC' else '',
                      realized_to_ams_steps=point[3]/budget['ams_mean_steps'],
                      prob_undefined_direct_W=undefined_prob if method=='DMC' else '')
            cells.append(cell)
            for j,q in enumerate(quantities):
                lo,hi=interval(boot[:,j])
                table.append(dict(method=method,matched_n=n,direct_launches=cell['launches'],quantity=q,
                                target=truth[j],defined=int(counts[j]),missing_or_undefined=expect-int(counts[j]),
                                failed=cell['failed'],rmse=point[j],rmse_lo=lo,rmse_hi=hi,
                                exact_direct_rmse=analytic[q] if method=='DMC' else '',
                                mean_steps=point[3],mean_seconds=point[4]))
        for j,q in enumerate(quantities):
            d,db=outputs['DMC']; a,ab=outputs['AMS']
            lo,hi=interval(np.divide(db[:,j],ab[:,j],out=np.full(len(db),np.nan),where=ab[:,j]>0))
            ratios.append(dict(matched_n=n,quantity=q,direct_over_ams_rmse=d[j]/a[j],lower=lo,upper=hi))
    write_csv(dst/'costs.csv',cells)
    write_csv(dst/'cost_rmse.csv',table)
    write_csv(dst/'rmse_ratios.csv',ratios)
    plot(dst,table)
    write_json(dst/'receipt.json',dict(completed_utc=stamp(),elapsed_s=time.perf_counter()-START,
               peak_rss_bytes=peak(),method='independent whole-ensemble percentile bootstrap',
               sealed_protocol_sha256=digest(HERE/'seal.json'),verified_grid_blocks=
               len([s for s in json.loads((ROOT/'analysis/T11_tables/receipt.json').read_text())['blocks'] if s.startswith('grid/')]),
               rows_ams=len(datasets['AMS']),rows_direct=len(datasets['DMC']),outputs={p.name:digest(p) for p in dst.iterdir()}))
    print(dst, f'{time.perf_counter()-START:.3f} s',peak(),flush=True)

if __name__=='__main__':
    main()
