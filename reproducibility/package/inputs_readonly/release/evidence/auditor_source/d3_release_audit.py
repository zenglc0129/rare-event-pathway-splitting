"""Independent D3 check. Reads archived output only. Writes one input-hash inventory."""
from collections import Counter
import csv
from fractions import Fraction as F
from functools import lru_cache
import hashlib
import json
from math import comb, exp, hypot, log, sqrt, factorial
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from scipy.integrate import quad
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parents[2]
REV=ROOT/'jcp_revision'
REL=REV/'release'
OUT=REL/'results'
HASH={}


def mark(path):
    k=path.relative_to(ROOT).as_posix()
    if k not in HASH:
        with path.open('rb') as f:
            HASH[k]=hashlib.file_digest(f,'sha256').hexdigest()
    return HASH[k]


def data(path):
    mark(path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    mark(path)
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def eq(x,y):
    np.testing.assert_allclose(x,y,rtol=3e-10,atol=1e-12)


@lru_cache(None)
def ci(k,n,method='exact'):
    return list(binomtest(k,n).proportion_ci(method=method))


def diff(a,b):
    p,q=a[0]/a[1],b[0]/b[1]
    pl,pu=ci(*a,'wilson'); ql,qu=ci(*b,'wilson')
    return [p-q-hypot(p-pl,qu-q),p-q+hypot(pu-p,q-ql)]


def e13():
    folder=OUT/'e1_e3'
    m=data(folder/'metadata.json'); s=data(OUT/'e1_e3_tables/arm_summary.json')
    plan=rows(REL/'configs/e1_e3_schedule.csv')
    assert [(r['method'],int(r['seed'])) for r in plan]==[(r['method'],r['seed']) for r in m['schedule']]
    assert len(plan)==len({r['seed'] for r in plan})==384 and len(list(folder.glob('*.json')))==385
    levels={(r['method'],float(r['level'])):r for r in rows(OUT/'e1_e3_tables/level_diagnostics.csv')}
    assert len(levels)==52
    # Match prospective interleaving, analysis variable iteration order and seed.
    rand=np.random.Generator(np.random.PCG64(s['bootstrap_seed']))
    def boot(arr):
        arr=np.asarray(arr)
        means=arr[rand.integers(0,len(arr),size=(2000,len(arr)))].mean(axis=1)
        return np.percentile(means,[2.5,97.5])
    brief={}
    for arm in dict.fromkeys(r['method'] for r in plan):
        arr=[data(folder/f"{arm}_{r['seed']}.json") for r in plan if r['method']==arm]
        assert [r['seed'] for r in arr]==[int(j['seed']) for j in plan if j['method']==arm]
        tab=s['arms'][arm]
        n=len(arr)
        assert n==64==tab['scheduled']==tab['completed'] and tab['failed']==tab['missing']==0
        for r in arr:
            assert r['status']=='completed' and r['phase']=='confirmatory' and r['method']==arm
            assert r['zero_total']==(r['p_hat']==0) and r['miss_plus']==(r['p_plus_hat']==0)
            assert 0<=r['p_plus_hat']<=r['p_hat']+1e-14
            if r['p_hat']>0: eq(r['w_plus_hat'],r['p_plus_hat']/r['p_hat'])
            assert not r['prd_applicable'] and r['force_evals']==r['costs']['force_evals']
            assert r['descriptive_eligible']==(r['reference']['w_plus']>=r['descriptive_threshold'])
            for v in r['panels']:
                assert v['alive']==sum(v['stratum_sizes']) and v['occupied']==len(v['stratum_sizes'])
                if v['r_strata'] is not None:
                    eq(v['r_strata'],v['weighted_between_variance']/v['weighted_total_variance'])
            if r['panels']:
                adj=sum(v['child_mass']-v['weight'] for v in r['panels'])
                eq(1+adj,r['p_hat']+r['total_absorbed_A_weight']+r['remaining_weight']+r['truncated_weight'])
        for k in ('miss_plus','zero_total','descriptive_eligible'):
            count=sum(r[k] for r in arr)
            assert (tab[k]['events'],tab[k]['denominator'])==(count,n)
            eq(tab[k]['rate'],count/n); eq(tab[k]['cp95'],ci(count,n))
        for key in ('p_hat','p_plus_hat','w_plus_hat','m_eff','m_surv','force_evals','replicate_wall_s',
                    'simulation_wall_s','remaining_weight','truncated_weight'):
            a=[r[key] for r in arr if r[key] is not None]
            assert len(a)==tab[key]['denominator']
            eq(tab[key]['mean'],mean(a)); eq(tab[key]['whole_run_bootstrap95'],boot(a))
        assert tab['rows_with_positive_residual']==sum(r['remaining_weight']>0 for r in arr)
        eq(tab['remaining_weight_max'],max(r['remaining_weight'] for r in arr))
        for k,v in tab['cost_means'].items():
            vals=[r['costs'][k] for r in arr]
            if None in vals: assert v is None
            else: eq(v,mean(vals))
        if arr[0]['physical_horizon'] is None:
            for k,ref in [('p_hat','p'),('p_plus_hat','p_plus'),('w_plus_hat','w_plus')]:
                t=tab['errors_against_801_grid'][k]
                a=np.array([r[k]-r['reference'][ref] for r in arr if r[k] is not None])
                assert len(a)==t['n_defined']
                eq(t['bias'],a.mean());eq(t['bias_boot95'],boot(a));eq(t['rmse_boot95'],np.sqrt(boot(a*a)))
                eq(t['rmse'],sqrt(np.mean(a*a)));eq(t['relative_rmse'],t['rmse']/arr[0]['reference'][ref])
            for l in m['levels'][:-1]:
                t=levels[arm,l]; panels=[v for r in arr for v in r['panels'] if v['level']==l]
                a=[v['r_strata'] for v in panels if v['r_strata'] is not None]
                assert [64,64,len(panels),len(a),sum(v['invalid_reference'] for v in panels)]==[
                    int(t[k]) for k in ('scheduled','completed','reached','defined','invalid_reference')]
                eq(mean(a),float(t['mean_r']));eq(boot(a),[float(t['lower']),float(t['upper'])])
        else:
            assert all(r['physical_horizon']=={'WE1D':15,'REVO':16}[arm] for r in arr)
            assert tab['errors_against_801_grid'] is None
        brief[arm]={'miss':tab['miss_plus']['events'],'zero':tab['zero_total']['events'],
                    'eligible':tab['descriptive_eligible']['events'],'remaining':tab['remaining_weight']['mean'],
                    'truncated':tab['truncated_weight']['mean'],'force':tab['force_evals']['mean']}
    d=s['primary']; a=(brief['tangent']['miss'],64); b=(brief['unstratified']['miss'],64)
    eq(d['risk_difference'],a[0]/64-b[0]/64);eq(d['newcombe95'],diff(a,b))
    print('E1/E3',json.dumps(brief),'primary',d)


def grid():
    f=OUT/'e2_grid'; target=data(f/'disposition.json'); indexed={}; background=None
    for fn in sorted(f.glob('grid_*.json')):
        r=data(fn)
        keys=('noise','bias','eta','gamma_bath','w_bif','alpha_asym','kappa_neck','disk_centers','disk_radii','launch','reflecting_box','dtype')
        physical=[r[k] for k in keys]
        if background is None: background=physical
        assert physical==background and physical==[.06,.2,.08,0,.18,.15,2,[[-1,0],[1,0]],[.2,.2],[-.55,0],[[-1.8,1.8],[-2,2]],'float64']
        assert min(r['q_range'])>=-1e-8 and max(r['q_range'])<=1+1e-8
        assert r['pde_residual']<=1e-7 and r['channel_sum_error']<=1e-8 and r['left_q_excess_over_dividing_section']<=1e-8
        for t in r['channel_bounds'].values():
            assert t['absolute_mass_violation']<=1e-8
            l,u=t['ratio_range_q_at_least_launch']; assert l>=-1e-6 and u<=1+1e-6
        for p in r['profiles']:
            lev=np.array(p['level']); v=np.array(p['phi']); incr=np.diff(np.log(lev)); L=-log(p['p'])
            assert len(v)==len(lev)==len(p['level_diagnostics'])==p['count']
            assert min(incr)>0 and v.min()>=-1e-5 and v.max()<=1+1e-5 and np.diff(v).min()>=-.02
            assert (lev[0],lev[-1],v[0],v[-1])==(p['p'],1,0,1)
            eq(p['w'],r['point']['w_plus']);eq(p['p'],r['point']['p'])
            assert any(d['status']=='solved' for d in p['level_diagnostics'])
            for i,d in enumerate(p['level_diagnostics']):
                if d['status']=='solved':
                    norm=d['normalizer']; e1=d['first_moment_numerator']/norm; e2=d['second_moment_numerator']/norm
                    assert abs(norm/(p['p']/lev[i])-1)<=1e-6 and abs(e1-p['w'])<=1e-5
                    assert max(d['backward_residuals_second_first_norm'])<=1e-10
                    eq(v[i],(e2-e1**2)/(e1*(1-e1)))
                else: assert d['status'] in ('launch_identity','terminal_identity','saturated_identity')
            left=incr@v[:-1]/L; right=incr@v[1:]/L; depth=(left+right)/2
            eq(p['normalized_depth'],depth);eq(p['lambda_eff'],L*depth)
            eq([left,right],[p['left_rectangle_sum_over_L'],p['right_rectangle_sum_over_L']])
            indexed[r['grid'],p['count'],r['x_bif']]=(depth,left,right,np.diff(v).min(),r['max_cell_peclet'],p['p'],p['w'],L*depth)
    ranks=[(241,24),(401,24),(601,24),(601,48)]; assert len(indexed)==8
    contrasts=[]
    for rank, t in zip(ranks,target['contrasts'],strict=True):
        early,late=[indexed[*rank,x] for x in (-.85,-.12)]
        ds=np.subtract(late,early)
        eq([ds[0],ds[5],ds[6],ds[7]],[t[k] for k in ('late_minus_early_depth','delta_p','delta_w_plus','delta_lambda')])
        contrasts.append(float(ds[0]))
    envelope=[late[1]-early[2],late[2]-early[1]]
    eq(envelope,target['conditional_rectangle_contrast'])
    assert all(v>0 for v in contrasts) and envelope[0]<0<envelope[1]
    assert target['decision']=='GRID_TREND_ONLY' and not target['issues']
    print('E2 grids',contrasts,'envelope',envelope,'finest early/late',early,late)


def fullspace():
    f=OUT/'e2_8d'; meta=data(f/'metadata.json'); tab=data(OUT/'e2_8d_summary.json'); n=meta['n']; accum={}
    assert meta['cap_steps']==1000000 and n==16384 and len(meta['jobs'])==128
    assert set(meta['arm_parameters']['early'])==set(meta['arm_parameters']['late'])
    assert [k for k in meta['arm_parameters']['early'] if meta['arm_parameters']['early'][k]!=meta['arm_parameters']['late'][k]]==['x_bif']
    assert len(meta['geometry']['u_0'])==8
    assert mark(REL/'experiments/controlled_dmc.py')==meta['runner_sha256']
    assert mark(REL/'src'/Path(meta['source_module']))==meta['kernel_sha256']
    for arm,first_seed in [('early',56000),('late',57000)]:
        jobs=[s for a,s in meta['jobs'] if a==arm]
        assert jobs==list(range(first_seed,first_seed+64))
        tally=Counter()
        for seed in jobs:
            report=data(f/f'{arm}_{seed}.json')
            fn=f/f'{arm}_{seed}.npz'; assert mark(fn)==report['path_sha256'] and fn.name==report['pathfile']
            assert report['seed']==seed and report['arm']==arm and report['scheduled']==n and report['status']=='completed'
            with np.load(fn,allow_pickle=False) as z:
                o,first,last,cross,steps=[z[k] for k in ('outcome','first','last','crossings','steps')]
            assert all(a.shape==(n,) for a in [o,first,last,cross,steps])
            assert np.isin(o,[0,1,2]).all() and np.isin(first,[-1,0,1]).all() and np.isin(last,[-1,0,1]).all()
            assert ((cross>=0)&(steps>0)&(steps<=meta['cap_steps'])).all() and np.all((o!=2)|(first!=0))
            assert np.array_equal(cross==0,first==0) and np.array_equal(cross==0,last==0)
            b=o==2
            facts=dict(hit_A=(o==1).sum(),hit_B=b.sum(),hit_B_plus=(b&(first>0)).sum(),hit_B_minus=(b&(first<0)).sum(),
                       hit_B_plus_last=(b&(last>0)).sum(),recurrent_hits_B=(b&(cross>1)).sum(),
                       censored=((o==0)&(steps==meta['cap_steps'])).sum(),incomplete=((o==0)&(steps<meta['cap_steps'])).sum(),
                       force_evals=steps.sum())
            assert all(int(v)==report[k] for k,v in facts.items())
            tally.update({k:int(v) for k,v in facts.items()})
        rec=tab['arms'][arm]; N=64*n; B=tally['hit_B']; plus=tally['hit_B_plus']
        assert rec['batches']==rec['present_batches']==64 and rec['planned_paths']==N
        assert rec['force_evals']==tally['force_evals'] and rec['A']==tally['hit_A']
        assert tally['incomplete']==tally['censored']==0 and rec['unknown_due_to_interruption']==0
        obs={'p_T':(B,N),'p_plus_T':(plus,N),'w_plus_T':(plus,B),'censor_probability':(0,N)}
        for label,(k,total) in obs.items():
            t=rec[label]; assert k==t['events'] and total==t['denominator'];eq(t['point'],k/total);eq(t['cp95'],ci(k,total))
        eq(rec['eventual_p_sensitivity95'],ci(B,N));eq(rec['eventual_p_plus_sensitivity95'],ci(plus,N))
        accum[arm]=obs
        print('E2 8D',arm,dict(tally))
    for key,t in tab['contrasts'].items():
        a=accum['late'][key]; b=accum['early'][key]
        eq(t['newcombe95'],diff(a,b));eq(t['late_minus_early'],a[0]/a[1]-b[0]/b[1])
    print('E2 8D contrasts',tab['contrasts'])


def e4():
    f=OUT/'e4'; table=rows(f/'conditional_atoms.csv'); report=data(f/'summary.json')
    assert report['csv_sha256']==mark(f/'conditional_atoms.csv') and len(table)==189
    seen=set(); aggregates={}
    for r in table:
        tag=r['model']; z,h,b=[int(r[k]) for k in ('zero_roots','half_mass_roots','full_mass_roots')]
        assert (tag,z,h,b) not in seen;seen.add((tag,z,h,b))
        n=z+h+b
        if tag=='neutral':
            w=F(3,100); assert h==0 and n==160
            mass=comb(n,b)*F(3,4)**b*F(1,4)**z; miss=(1-w)**b; eff=F(b)
        else:
            assert tag=='scalar_trace' and n==6
            w=F(1,2); mass=F(factorial(n),factorial(z)*factorial(h)*factorial(b))*F(23,32)**z*F(2,32)**h*F(7,32)**b
            miss=F(3,7)**b; eff=F((h+2*b)**2,h+4*b) if h+b else F(0)
        bound=(1-w)**(h+b); eligible=bool(eff*w>=log(20))
        assert int(r['surviving_roots'])==h+b and (r['threshold_eligible']=='True')==eligible
        assert [F(r[k]) for k in ('atom_probability','miss_given_atom','kish_roots','neutral_root_count_bound')]==[mass,miss,eff,bound]
        t=aggregates.setdefault(tag,Counter())
        t.update(dict(count=1,mass=mass,zero=(mass if not b+h else 0),violation=int(miss>bound),
                      eligible=(mass if eligible else 0),joint=(mass*miss if eligible else 0)))
    for k,t in aggregates.items():
        s=report['results'][k]; assert t['mass']==1 and s['grouped_mass_vectors']==t['count']
        assert s['mass_vectors_exceeding_neutral_root_count_bound']==t['violation']
        assert [F(s[a]) for a in ('zero_success_probability','eligible_probability','eligible_joint_miss_probability','miss_given_eligible')]==[t['zero'],t['eligible'],t['joint'],t['joint']/t['eligible']]
        print('E4',k,'groups',t['count'],'violations',t['violation'],'P(eligible)',float(t['eligible']),'P(miss|eligible)',float(t['joint']/t['eligible']))


def appendix():
    path=REV/'work/A1/d3_joint_appendix.tex';mark(path)
    w,n,L=.3,3,1.7; r=1-1/n
    pairs=[]
    for func,points in [(lambda s:0,[]),(lambda s:float(s>=.51),[.51]),(lambda s:1-exp(-.83*s),[])]:
        def scaled(z):
            return (1-w)/w*(1/n+r*z*quad(lambda s:exp(-z*(L-s))*func(s),0,L,points=points)[0])
        pair=(scaled(2/(n-1)),exp(L/n)*(1+scaled(r*r*2/(n-1)))-1)
        assert all(f'{v:.8f}' in path.read_text(encoding='utf8') for v in pair)
        pairs.append(pair)
    print('joint appendix',pairs)


if __name__=='__main__':
    checks=REV/'gates/G2-SHA256SUMS.txt'
    if not checks.exists(): checks=REV/'gates/G2-SHA256SUMS'
    mark(checks)
    for line in checks.read_text(encoding='utf-8-sig').splitlines():
        digest,filename=line.split(maxsplit=1)
        assert mark(REL/filename)==digest.lower()
    for fn in [e13,grid,fullspace,e4,appendix]: fn()
    out=REV/'audit/D3_A5_INPUT_SHA256SUMS.txt'
    out.write_text(''.join(f'{v}  {k}\n' for k,v in sorted(HASH.items())),encoding='utf8')
    print('input files hashed',len(HASH),'inventory SHA256',hashlib.sha256(out.read_bytes()).hexdigest())
