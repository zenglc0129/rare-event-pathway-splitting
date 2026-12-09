"""Prospective whole-ensemble descriptive analysis, preserving paired marks."""
from shared import *
import numpy as np
from scipy.stats import beta
from collections import defaultdict
import math

def q95(x):
    finite=x[np.isfinite(x)]
    return np.quantile(finite,[.025,.975]).tolist() if len(finite) else [None,None]
def cp(k,n):
    return ([float(beta.ppf(.025,k,n-k+1)) if k else 0.,
              float(beta.ppf(.975,k+1,n-k)) if k<n else 1.] if n else [None,None])
def main():
    a=args(__doc__);pkg=package(a.package);d=a.output.resolve();verify_seal(d,pkg)
    receipt=json.loads((d/'simulation_receipt.json').read_text())
    assert receipt['raw_sha256']==sha(d/'raw_runs.csv')
    conf=json.loads((d/'design.json').read_text())
    plan=read(d/'seed_registry.csv')
    if conf['selected']=='fallback':plan=[r for r in plan if float(r['p'])==1e-4 and int(r['N'])==256]
    rows=read(d/'raw_runs.csv');assert len(rows)==len(plan)==len({r['seed'] for r in rows})
    cells=defaultdict(list);pred={(float(r['p']),r['section'],int(r['N']),float(r['w'])):r for r in read(d/'predictions.csv')}
    for r,p in zip(rows,plan,strict=True):
        assert all(r[k]==v for k,v in p.items()); cells[int(r['cell_index'])].append(r)
        if r['status']=='failed':assert r['error'];continue
        P=float(r['p_hat'])
        if P>0:
            assert float(r['j_sign'])==P*float(r['w_sign']) and float(r['j_rare'])==P*float(r['w_rare'])
        else:assert float(r['j_sign'])==float(r['j_rare'])==0 and math.isnan(float(r['w_rare']))
    summary=[];work=[]
    for idx,group in sorted(cells.items()):
        check_clock(d,'Q09');p=float(group[0]['p']);f=float(group[0]['f']);n=int(group[0]['N']);sec=group[0]['section']
        nominal=len(group);good=[r for r in group if r['status']!='failed'];failed=nominal-len(good)
        zero=sum(r['zero_denominator']=='1' for r in good);base=dict(p=p,f=f,section=sec,N=n)
        rng=np.random.default_rng(np.random.SeedSequence(conf['bootstrap_seed'],spawn_key=(idx,)))
        cols=['p_hat','w_sign','j_sign','w_rare','j_rare','kills','harmonic_draws','wall_s']
        truth=np.array([p,.5,p*.5,.03,p*.03])
        x=np.array([[float(r[c]) if r.get(c) else np.nan for c in cols] for r in group])
        b=np.full((conf['bootstrap_draws'],5,3),np.nan);bs=np.full((len(b),3),np.nan)
        for i in range(0,len(b),40):
            sel=rng.integers(nominal,size=(min(40,len(b)-i),nominal),dtype=np.int32)
            # Resample one shared physical-row index array across both sign and 3% labels.
            for j in range(len(cols)):
                values=x[sel,j]
                if j<5:
                    b[i:i+len(sel),j,0]=np.nanmean(values,axis=1)
                    b[i:i+len(sel),j,1]=np.nanvar(values,axis=1,ddof=1)/truth[j]**2
                    b[i:i+len(sel),j,2]=np.sqrt(np.nanmean((values-truth[j])**2,axis=1))
                else:bs[i:i+len(sel),j-5]=np.nanmean(values,axis=1)
        costs={**base,'physical_ensembles':nominal,'complete':len(good),'failed':failed,'zero_denominator':zero,
               'expected_kills':-n*math.log(p),'peak_rss_bytes':max(int(r['peak_rss_bytes']) for r in group)}
        for j,col in enumerate(cols[5:]):
            y=x[:,j+5];costs['mean_'+col]=np.nanmean(y);costs['total_'+col]=np.nansum(y)
            costs[col+'_lo'],costs[col+'_hi']=q95(bs[:,j])
        work.append(costs)
        for w,which in ((.5,(0,1,2)),(.03,(0,3,4))):
            ref=pred[p,sec,n,w]
            for quantity,j in zip(('P','W','J'),which):
                y=x[:,j]; finite=y[np.isfinite(y)];nt=len(finite);target=truth[j]
                rv=float(np.var(finite,ddof=1))/target**2 if nt>1 else np.nan
                rmse=math.sqrt(np.mean((finite-target)**2)) if nt else np.nan
                zeros=int(np.sum(finite==0))
                avg=float(np.mean(finite)) if nt else np.nan
                rvlo,rvhi=q95(b[:,j,1]);mlo,mhi=q95(b[:,j,0]);elo,ehi=q95(b[:,j,2])
                key='rv_'+quantity.lower();theory=float(ref[key])
                trlo=float(ref.get(key+'_lo',theory));trhi=float(ref.get(key+'_hi',theory))
                # The miss observable on W/J is a pathway miss; extinction counts as a miss even if W is undefined.
                misses=(sum(int(r['miss_sign' if w==.5 else 'miss_rare']) for r in good)
                        if quantity!='P' else sum(float(r['p_hat'])==0 for r in good))
                misslo,misshi=cp(misses,len(good))
                summary.append({**base,'w':w,'quantity':quantity,'target':target,'scheduled':nominal,'with_n':nt,
                    'failed':failed,'zero_denominator':zero,'zero_estimates':zeros,'mean':avg,'mean_lo':mlo,'mean_hi':mhi,
                    'bias':avg-target,'bias_lo':mlo-target if mlo is not None else '', 'bias_hi':mhi-target if mhi is not None else '',
                    'sample_variance':rv*target**2,'relative_variance':rv,'rv_lo':rvlo,'rv_hi':rvhi,'predicted_rv':theory,
                    'predicted_rv_lo':trlo,'predicted_rv_hi':trhi,'ratio':rv/theory,'ratio_lo':rvlo/trhi if rvlo is not None else '',
                    'ratio_hi':rvhi/trlo if rvhi is not None else '','rmse':rmse,'rmse_lo':elo,'rmse_hi':ehi,
                    'relative_rmse':rmse/target,'relative_rmse_lo':elo/target if elo is not None else '',
                    'relative_rmse_hi':ehi/target if ehi is not None else '','misses':misses,'miss_n':len(good),
                    'miss_rate':misses/len(good) if good else '', 'miss_lo':misslo,'miss_hi':misshi,
                    'comparison':'descriptive primary' if n==256 and quantity!='P' else 'descriptive',
                    'failed_missing_scope':'conditional on defined' if nt<nominal else 'all ensembles'})
    write(d/'summary.csv',summary);write(d/'work_ledger.csv',work)
    print('summarized',len(rows),'independent physical rows;',len(summary),'estimator rows')
if __name__=='__main__':main()
