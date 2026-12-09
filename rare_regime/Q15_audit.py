"""Independent physical-coordinate strip, finite-population and work audit of frozen tables."""
from pathlib import Path
import argparse,csv,hashlib,json,math
from functools import lru_cache
from statistics import fmean,variance
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import exprel

BASE=Path(__file__).resolve().parent
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def save(f,rows):
    with f.open('x',encoding='utf-8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(f):
    with f.open('rb') as z:return hashlib.file_digest(z,'sha256').hexdigest()
@lru_cache(None)
def rule(order):
    x,w=leggauss(order);return (x+1)/2,w/2
def composite(edges,order):
    values=np.array(sorted(set(edges)))
    widths=np.diff(values)[:,None]; x,w=rule(order)
    return (values[:-1,None]+widths*x).ravel(),(widths*w).ravel()
def clipped_edges(points):
    return [0.,80.,*[x for x in points if 0<x<80]]
def density(z,r,delta):
    t=np.exp(-z)
    return math.sin(math.pi*min(r,delta))/(math.pi*r)*t/((-np.expm1(-z))**2+4*t*math.sin(math.pi*delta/2)**2)
def upper_tail_over_z(z,ratio,delta):
    t=np.exp(-np.abs(z))
    angle=np.arctan2(math.sin(math.pi*min(ratio,delta))*t,
                     -np.expm1(-np.abs(z))+2*math.sin(math.pi*delta/2)**2*t)
    right=angle/(math.pi*ratio)
    return np.where(z>=0.,right,1-right)
def thresholds(p,c,w):
    # Invert a direct physical-density quadrature. Here z=pi*y/c is dimensionless.
    r=p/c
    def marginal(q):
        z,v=composite([q,*[a for a in (.5,1.,2.,4.,8.,16.,32.,80.) if a>q]],48)
        return float(v@density(z,r,1-r))
    h=0 if w==.5 else brentq(lambda q:marginal(q)-w,0,13,xtol=6e-15)*c/math.pi
    return h,marginal(math.pi*h/c)
def profile(s,p,c,h,w,order):
    sc=math.log(c/p)
    if s<=0:return 0.,1.
    if s>=sc-2e-15:return 1.,1.
    a=p*math.exp(s); r0=math.exp(-s);d0=-math.expm1(-s);r1=math.exp(s-sc);d1=-math.expm1(s-sc)
    center=math.pi*h/a;transition=math.pi*d1/r1;peak=math.pi*d0
    points=[.1,.4,1,2,4,8,16,32,64,center]
    for i in (-5,-3,-1,0,1,3,5,7,9,11,13):
        factor=math.exp(i)
        points.extend([peak*factor,center-transition*factor,center+transition*factor])
    z,dz=composite(clipped_edges(points),order)
    weight=dz*density(z,r0,d0);hp=upper_tail_over_z(math.pi*h/c-r1*z,r1,d1)
    hm=upper_tail_over_z(math.pi*h/c+r1*z,r1,d1)
    return float(weight@((hp-w)**2+(hm-w)**2)/(w*(1-w))),float(2*np.sum(weight))

class PhysicalProfile:
    def __init__(self,pars,prows,order):
        self.p,self.f,self.w=pars; self.L=-math.log(self.p);self.c=self.p**(1-self.f);self.sc=math.log(self.c/self.p)
        self.h,self.tail=thresholds(self.p,self.c,self.w)
        # Composite Gauss integration in physical log-depth, independent of global clustered quantile nodes.
        s,weights=composite([x*self.sc for x in (0,.015,.1,.35,.65,.85,.96,.99,.998,1)],order)
        phi=[profile(a,self.p,self.c,self.h,self.w,order)[0] for a in s]
        self.u=s;self.values=weights*np.array(phi)
        edges=[r for r in prows if float(r['s'])<=self.sc+1e-14]
        self.edges=np.array([float(r['s']) for r in edges])
        self.plo=np.array([float(r['phi_lo']) for r in edges]);self.phi=np.array([float(r['phi_hi']) for r in edges])
    def integrals(self,z):
        remaining=self.L-self.sc
        tail=remaining*exprel(-z*remaining)
        dx=np.diff(self.edges);mids=(self.edges[1:]+self.edges[:-1])/2
        v=dx*np.exp(-z*(self.L-mids))*np.sinh(z*dx/2)/(z*dx/2) if z else dx
        return (tail+v@self.plo[:-1],tail+np.sum(self.values*np.exp(-z*(self.L-self.u))),tail+v@self.phi[1:])
    def moments(self,n):
        if n<2:raise ValueError('single-kill requires at least two particles')
        a=(1-self.w)/self.w;q=(n-1)/n;z=2/(n-1);zt=2*(n-1)/n**2
        cond=tuple(a*(1+(n-1)*z*v)/n for v in self.integrals(z))
        tilted=tuple((1+(n-1)*zt*v)/n for v in self.integrals(zt))
        joint=tuple(math.expm1(self.L/n)+math.exp(self.L/n)*a*v for v in tilted)
        return cond,joint
def sufficient(wlo,plo,dplus,eps,common_axis=True):
    if not (0<wlo<=1 and 0<plo<=1 and 0<eps and common_axis and 0<=dplus<=-math.log(plo)+1e-14):
        raise ValueError('Require positive bounds, an aligned depth interval, and an admissible integrated upper bound.')
    return max(2,math.ceil((1-wlo)/wlo*(1+2*dplus)/eps**2))
def solve_integer(fn,target):
    # Monotonicity of the moments gives an upper solution, then bisect with a sentinel at one.
    n=2
    while fn(n)>target:n*=2
    hi=n;lo=1
    while lo+1<hi:
        m=(lo+hi)//2
        if fn(m)>target:lo=m
        else:hi=m
    assert fn(hi)<=target and (hi==2 or fn(hi-1)>target)
    return hi
def same(a,b,tol=2e-10):return math.isclose(a,b,rel_tol=tol,abs_tol=tol*1e-3)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True)
    dest=ap.parse_args().output; frozen=json.loads((BASE/'Q09_frozen.json').read_text())
    for name,h in frozen['science_files'].items():assert sha(BASE/name)==h
    prof=read(BASE/'reference_profiles.csv');budget=read(BASE/'budget_table.csv');pred=read(BASE/'predictions.csv')
    def key(row):return float(row['p']),float(row['f']),float(row['w'])
    brows=[];prefs=[];moments=[]
    for pars in sorted({key(r) for r in budget},reverse=True):
        p,f,w=pars; subset=[r for r in prof if key(r)==pars]
        fine=PhysicalProfile(pars,subset,32);coarse=PhysicalProfile(pars,subset,20)
        D=fine.integrals(0);g=[];norm=[];res=[]
        for row in subset:
            value,mass=profile(float(row['s']),p,fine.c,fine.h,w,32)
            g.append(value);norm.append(abs(1-mass));res.append(abs(value-float(row['phi'])))
            assert float(row['phi_lo'])-2e-9<=value<=float(row['phi_hi'])+2e-9,(pars,row['s'],value)
        assert max(norm)<1e-9 and max(res)<2e-6 and min(np.diff(g))>=-2e-9
        assert abs(fine.tail-w)<3e-13 and abs(fine.h-float(subset[0]['h']))<2e-13*fine.c
        assert abs(D[1]-coarse.integrals(0)[1])<2e-7
        for pr in [r for r in pred if key(r)==pars]:
            N=int(pr['N']);W,J=fine.moments(N)
            for name,vals in [('w',W),('j',J)]:
                central=float(pr['rv_'+name])
                assert float(pr['rv_'+name+'_lo'])<=vals[1]<=float(pr['rv_'+name+'_hi'])
                assert same(vals[0],float(pr['rv_'+name+'_lo'])) and same(vals[2],float(pr['rv_'+name+'_hi']))
                assert abs(vals[1]-central)<1e-6*central
                moments.append(dict(p=p,f=f,w=w,N=N,q=name,physical_rv=vals[1],registered_rv=central,
                                    relative_shift=vals[1]/central-1))
        asym=(1-w)/w*(1+2*D[1]);N=100_000_000;lim=N*fine.moments(N)[0][1]
        assert abs(lim/asym-1)<2e-7
        # Terminal-only and fully revealed profiles have analytic B, including the diagonal contribution.
        for n in (2,64,256):
            q=(n-1)/n;z=2/(n-1);L=fine.L
            bmax=1-q*math.exp(-z*L); val=fine.moments(n)[0][1]*w/(1-w)
            assert 1/n<=val<=bmax+1e-10 and same(bmax,1/n+q*(-math.expm1(-z*L)))
        prefs.append(dict(p=p,f=f,w=w,ordinates=len(g),max_physical_mass_error=max(norm),
             max_registered_profile_difference=max(res),max_downward_increment=max(0.,-min(np.diff(g))),
             h_absolute_error=abs(fine.h-float(subset[0]['h'])),w_absolute_error=abs(fine.tail-w),
             Lambda_physical=D[1],Lambda_order_change=abs(D[1]-coarse.integrals(0)[1]),
             N_times_relative_variance_limit=asym,fixed_profile_large_N_check=lim))
        for br in [r for r in budget if key(r)==pars]:
            eps=float(br['epsilon']);threshold=eps**2
            lo,n,hi=[solve_integer(lambda nn,j=j:fine.moments(nn)[0][j],threshold) for j in range(3)]
            assert [lo,n,hi]==[int(br[k]) for k in ('N_w_lower','N_w_central','N_w_upper')]
            # Compute total-success inversion directly by inequality test rather than ceiling of an analytic expression.
            np_min=solve_integer(lambda nn:math.expm1(fine.L/nn),threshold)
            assert np_min==int(br['N_p'])
            bound=sufficient(w,p,D[2],eps)
            conservative=sufficient(.9*w,p,min(fine.L,1.1*D[2]),eps)
            assert (bound,conservative)==(int(br['N_w_sufficient']),int(br['N_sufficient_scenario']))
            assert math.ceil(asym/eps**2)==int(br['N_w_asymptotic'])
            assert lo<=n<=hi<=bound<=conservative
            at=fine.moments(n)[0];prior=fine.moments(n-1)[0]
            assert at[1]<=threshold<prior[1]
            brows.append(dict(p=p,f=f,w=w,epsilon=eps,Np=np_min,Nw_lower=lo,Nw_physical_central=n,Nw_upper=hi,
                    adjacent_lower_enclosure=fine.moments(lo-1)[0][0],at_lower_enclosure=fine.moments(lo)[0][0],
                    at_central=at[1],adjacent_central=prior[1],adjacent_upper_enclosure=fine.moments(hi-1)[0][2],
                    at_upper_enclosure=fine.moments(hi)[0][2],central_N_unique=lo==hi,
                    Nw_sufficient=bound,scenario_Nw_sufficient=conservative))
    assert sufficient(1,.5,0.,1.)==2 and solve_integer(lambda n:1/n,.75)==2
    rejected=0
    for vals in [(0,.1,0.,.25,True),(.5,0,0.,.25,True),(.5,.1,0.,0,True),(.5,.1,0.,.25,False),(.5,.1,4.,.25,True)]:
        try:sufficient(*vals)
        except ValueError:rejected+=1
    assert rejected==5
    wr=read(BASE/'work_ledger.csv');raw=read(BASE/'raw_runs.csv');sr=read(BASE/'summary.csv')
    selected=read(BASE/'seed_registry.csv');assert len(raw)==len(selected)==len({r['seed'] for r in raw})==6144
    assert all(all(x[k]==v for k,v in plan.items()) for x,plan in zip(raw,selected,strict=True))
    for wk in wr:
        group=[r for r in raw if all(r[k]==wk[k] for k in ('p','f','N'))]
        assert len(group)==int(wk['physical_ensembles'])==768 and all(r['status']=='ok' for r in group)
        for col in ('kills','harmonic_draws','wall_s'):
            v=[float(r[col]) for r in group]
            assert same(math.fsum(v),float(wk['total_'+col])) and same(fmean(v),float(wk['mean_'+col]))
        assert same(-float(wk['N'])*math.log(float(wk['p'])),float(wk['expected_kills']))
        for row in sr:
            if any(row[k]!=wk[k] for k in ('p','f','N')):continue
            q=row['quantity'];w=float(row['w']);col='p_hat' if q=='P' else q.lower()+('_sign' if w==.5 else '_rare')
            values=[float(r[col]) for r in group]; target=float(row['target'])
            assert same(float(row['relative_variance']),variance(values)/target**2)
            assert same(float(row['rmse']),math.sqrt(fmean((v-target)**2 for v in values)))
            assert sum(v==0 for v in values)==int(row['misses'])
    for name,rows in [('budget_checks',brows),('moment_checks',moments),('profile_checks',prefs)]:
        save(dest/(name+'.csv'),rows)
    summary=dict(budget_rows=len(brows),single_integer_rows=sum(r['central_N_unique'] for r in brows),
           profile_values=sum(r['ordinates'] for r in prefs),max_profile_error=max(r['max_registered_profile_difference'] for r in prefs),
           max_norm_error=max(r['max_physical_mass_error'] for r in prefs),max_Lambda_order_shift=max(r['Lambda_order_change'] for r in prefs),
           max_relative_variance_difference=max(abs(r['relative_shift']) for r in moments),moment_rows=len(moments),
           invalid_budget_inputs_rejected=rejected,minimum_particle_floor=2,cost_cells=len(wr),summaries=len(sr),
           physical_rows=len(raw),frozen_fingerprint=sha(BASE/'Q09_frozen.json'))
    (dest/'checks.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))
if __name__=='__main__':main()
