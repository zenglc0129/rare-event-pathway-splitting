"""Independent central-stencil and harmonic-measure audit of the archived gradient diffusion."""
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from scipy import sparse
from scipy.sparse.linalg import spsolve

D, DELTA = .06, .20
START = (-.55,-.20)


def generator(x,y):
    h,k=x[1]-x[0],y[1]-y[0]
    X,Y=np.meshgrid(x,y,indexing='ij'); ids=np.arange(X.size).reshape(X.shape)
    bx=-2*X*(2*X*X+Y*Y-2); by=-Y*(Y*Y+2*X*X-1)-DELTA
    xp,xm=D/h**2+bx/(2*h),D/h**2-bx/(2*h)
    yp,ym=D/k**2+by/(2*k),D/k**2-by/(2*k)
    xp[0]=2*D/h**2; xm[0]=0; xm[-1]=2*D/h**2; xp[-1]=0
    yp[:,0]=2*D/k**2; ym[:,0]=0; ym[:,-1]=2*D/k**2; yp[:,-1]=0
    rows=np.concatenate([a.ravel() for a in (ids,ids[:-1],ids[1:],ids[:,:-1],ids[:,1:])]);
    cols=np.concatenate([a.ravel() for a in (ids,ids[1:],ids[:-1],ids[:,1:],ids[:,:-1])]);
    weights=np.concatenate([a.ravel() for a in (-(xp+xm+yp+ym),xp[:-1],xm[1:],yp[:,:-1],ym[:,1:])]);
    return sparse.csr_matrix((weights,(rows,cols)),shape=(X.size,X.size))


def disk(x,y,right=False):
    xc=math.sqrt(1-DELTA**2/2)*(1 if right else -1)
    return (x[:,None]-xc)**2+(y[None,:]+DELTA)**2<=.2**2


def weights(x,y):
    source=np.zeros((len(x),len(y)))
    i=np.searchsorted(x,START[0],side='right')-1; j=np.searchsorted(y,START[1],side='right')-1
    u=(START[0]-x[i])/(x[i+1]-x[i]); v=(START[1]-y[j])/(y[j+1]-y[j])
    source[i:i+2,j:j+2]=np.outer([1-u,u],[1-v,v]); return source


def seam(y):
    return np.where(y>1e-12,1.,np.where(y< -1e-12,0.,.5))


def coarse():
    x=np.linspace(-1.8,1.8,301)[:151]; y=np.linspace(-2,2,301)
    mask=disk(x,y); mask[-1]=True
    boundary=np.zeros((*mask.shape,2)); boundary[-1,:,0]=.5; boundary[-1,:,1]=.5*seam(y)
    arr=boundary.reshape(-1,2); d=mask.ravel(); A=generator(x,y)
    arr[~d]=spsolve(A[~d][:,~d].tocsc(),-(A[~d][:,d]@arr[d]))
    return x,y,boundary[:,:,0],boundary[:,:,1]


def lagrangian_profile(x,y,q,pp,levels,seed_p):
    # Independent forward solve for the first two marked hitting moments at each surface.
    # The archived implementation propagated a point-source adjoint/flux instead.
    stride=(len(x)-1)//200; xl=x[:len(x)//2+1:stride]; yl=y[::stride]
    Q=q[:len(x)//2+1:stride,::stride]; PP=pp[::stride,::stride]
    chi=np.divide(PP,Q,out=np.full_like(PP,.5),where=Q>1e-15).clip(0,1); chi[-1]=seam(yl)
    A=generator(xl,yl); m=disk(xl,yl); src=weights(xl,yl); profile=[]
    w=seed_p[1]/seed_p[0]
    for k,level in enumerate(levels):
        if k==0: profile.append(0.); continue
        if level>=.5-1e-12: profile.append(1.); continue
        inside=(~m&(Q<level)).ravel(); edge=(~m&(Q>=level)).ravel()
        chi_at=chi.ravel()[edge]; b=np.column_stack([np.ones_like(chi_at),chi_at,chi_at**2]);
        Aii=A[inside][:,inside].tocsc(); Aib=A[inside][:,edge]
        moments=src.ravel()[inside]@spsolve(Aii,-(Aib@b)); prob,one,two=moments
        profile.append((two/prob-(one/prob)**2)/(w*(1-w)))
    return np.array(profile)


def calc(root):
    data=root/'inputs_readonly/release/data/processed'
    rec=json.loads((data/'model2_convergence.json').read_text())['param_grid_records']['D0p060_d0p200']
    prefix='D0p060_d0p200_'; out={}
    x,y,q,pp=coarse(); wt=weights(x,y); p0=float(np.sum(wt*q)); pj0=float(np.sum(wt*pp))
    out['301']=dict(p=p0,p_plus=pj0,w_plus=pj0/p0,method='independent left-domain solve using reflection symmetry')
    with np.load(data/'model2_reference_pde.npz',allow_pickle=False) as z:
        for n in (601,801):
            x,y=z[f'x_{n}'],z[f'y_{n}']; mid=n//2; xc=x[:mid+1]; tag=f'{prefix}{n}_'
            q,pp,pm=[z[tag+c] for c in ('q_star','p_plus','p_minus')]; wt=weights(xc,y)
            p,pj=[float(np.sum(wt*v)) for v in (q[:mid+1],pp)]
            a,b=disk(x,y),disk(x,y,True); al=a[:mid+1]; left=al.copy(); left[-1]=True
            A=generator(x,y); rq=(A@q.ravel()).reshape(q.shape); del A
            G=generator(xc,y); rp=(G@pp.ravel()).reshape(pp.shape); rm=(G@pm.ravel()).reshape(pm.shape); del G
            levels=rec[f'commitment_profile_{n}'].get('levels'); profile_start=None
            if levels is None:
                stride=(n-1)//200; sub=q[:mid+1:stride,::stride]; source=weights(x[:mid+1:stride],y[::stride])
                profile_start=min(.45,max(1.08*p,float(np.max(sub[source>0]))+1e-6))
                levels=np.r_[p,np.geomspace(profile_start,.495,28),.5,.75,1.]
            levels=np.array(levels); raw=lagrangian_profile(x,y,q,pp,levels,(p,pj))
            L=float(np.sum(.5*(raw[1:]+raw[:-1])*np.diff(np.log(levels))))
            m=dict(p=p,p_plus=pj,w_plus=pj/p,log_length=-math.log(p),lambda_forward=L,
                generator_residual_q=float(max(abs(rq[~(a|b)]))),generator_residual_p_plus=float(max(abs(rp[~left]))),
                generator_residual_p_minus=float(max(abs(rm[~left]))),boundary_A=float(np.max(abs(q[a]))),
                boundary_B=float(np.max(abs(q[b]-1))),channel_disk=float(max(np.max(abs(pp[al])),np.max(abs(pm[al])))),
                channel_seam=float(np.max(abs(pp[-1]-q[mid]*seam(y)))),seam_q_half=float(np.max(abs(q[mid]-.5))),
                field_conservation=float(np.max(abs(pp+pm-q[:mid+1]))),profile_levels=len(levels),
                stored_lambda=rec[f'commitment_profile_{n}']['lambda_plus_eff'],profile_start=profile_start)
            if n==601:
                stored=z[tag+'phi_plus']; m['stored_profile_integral']=float(np.trapezoid(stored,np.log(z[tag+'levels'])))
                m['max_abs_ordinate_difference']=float(max(abs(raw-stored)))
            out[str(n)]=m
    for n in (301,601,801):
        r=out[str(n)]; g=rec['grids'][str(n)]
        for f in ('p','p_plus','w_plus'): assert math.isclose(r[f],g[f],rel_tol=2e-8,abs_tol=1e-14),(n,f,r[f],g[f])
        if n>301:
            assert abs(r['lambda_forward']-r['stored_lambda'])<1e-8
            assert max(r[k] for k in ('boundary_A','boundary_B','channel_disk','channel_seam'))<1e-12
            assert max(r[k] for k in ('generator_residual_q','generator_residual_p_plus','generator_residual_p_minus'))<1e-9
    assert out['601']['max_abs_ordinate_difference']<1e-8
    return out


if __name__=='__main__':
    start=perf_counter(); out=calc(Path(__file__).resolve().parents[1]); out['seconds']=perf_counter()-start
    out['peak_bytes']=psutil.Process().memory_info().peak_wset; assert out['peak_bytes']<2**30
    print(json.dumps(out,indent=2))
