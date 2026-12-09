"""Synthetic smoke checks for completed, extinct, failed and unavailable ensembles."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import plot_diffusion
import summarize_diffusion as s


def fixture(i, layer, n=64, dt=0., section='early'):
    p=.125; x=.125+.003*(i%5); w=.4+.01*(i%8); rare=.04+.001*(i%4)
    return dict(layer=layer,p=str(p),c=str(p**(1-s.FRACTION[section])),section=section,n=str(n),dt=str(dt),
        rep=str(i),eta='.18',seed=str(i+1800),budget_w=str(int(n==70)),budget_p=str(int(n==35)),
        run_id='mock'+str(i),status='ok',error='',p_hat=x,w_hat=w,j_hat=x*w,w_rare=rare,j_rare=rare*x,
        kills=100,work=230,tie_rounds=0,extinct=0,max_overshoot=0.,seconds=.01,peak_worker_bytes=2**20)


def test_statistics_and_graphics():
    root=Path(__file__).resolve().parents[1]; refs,disc=s.reference(root); metrics=[]; decisions=[]
    for layer in ('level','grid'):
        specs=[(64,'early',0.),(35,'early',0.),(70,'early',0.)] if layer=='level' else [(64,sec,dt) for sec in ('early','late') for dt in (.004,.001,.00025)]
        for n,sec,dt in specs:
            rows=[fixture(i,layer,n,dt,sec) for i in range(25)]; key=s.key(rows[0]); h,ms,ds,_=s.summarize_cell(key,rows,refs,disc,256)
            assert h['complete']==25 and len(ms)>=3 and all(r['mean_lo']<=r['mean_hi'] for r in ms)
            for r in ms:
                assert r['variance']>=0 and r['mse_id_lower']==r['mse_id_upper']
                assert abs(r['rmse']**2-r['mse_id_lower'])<1e-12
            metrics.extend(ms); decisions.extend(ds)
            rows[0]=dict(rows[0],status='failed',error='fixture')
            rows[1]=dict(rows[1],status='extinct',extinct=1,p_hat=0,w_hat=np.nan,w_rare=np.nan,j_hat=0,j_rare=0)
            h,ms,ds,_=s.summarize_cell(key,rows,refs,disc,256)
            assert h['failed']==h['extinct']==1 and ms[0]['defined']==24 and ms[1]['defined']==23
            assert all(d['decision']=='unresolved' for d in ds)
            h,ms,ds,_=s.summarize_cell(key,[dict(r,status='unrecorded') for r in rows],refs,disc,64)
            assert h['complete']==0 and all(q['defined']==0 for q in ms)
    with TemporaryDirectory(dir=root/'analysis') as temp:
        out=Path(temp); s.write(out/'estimators.csv',metrics); s.write(out/'decisions.csv',decisions)
        plot_diffusion.make(root,out,out/'figures')
        assert len(list((out/'figures').glob('*.pdf')))==2 and len(list((out/'figures').glob('*.png')))==2


if __name__=='__main__':
    test_statistics_and_graphics(); print('Passed synthetic two-layer statistics and PDF/PNG rendering.')
