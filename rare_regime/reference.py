"""Strip moment reference and parameter-only checks independent of stochastic output."""
from shared import *
import math
import numpy as np
from scipy.special import roots_legendre
from scipy.integrate import quad
from functools import lru_cache

@lru_cache(None)
def nodes(order):
    x,w=roots_legendre(order)
    return (1+x)/2,w/2

def displacement(a,b,u,v):
    # Keep both u and its complementary interval, including extreme split quadrature nodes.
    r=np.asarray(a)/b
    def log_sinc(x,d):
        # Reflect sin(pi*x) about 1 when x is close to 1, preserving its small argument.
        return np.log(np.where(x<.5,np.sinc(x),np.sinc(d)*d/np.maximum(x,1e-300)))
    return b/np.pi*(np.log(u)-np.log(v)+log_sinc(r*u,(1-r)+r*v)-log_sinc(r*v,(1-r)+r*u))

def tail(y,a,b):
    r=np.asarray(a)/b;z=np.pi*np.abs(y)/b;u=np.exp(-z)
    ratio=np.arctan2(np.pi*r*np.sinc(r)*u,-np.expm1(-z)+2*np.cos(np.pi*r/2)**2*u)/(np.pi*r)
    return np.where(y>=0,ratio,1-ratio)

def phi_quantile(p,c,h,w,ss,order):
    s=np.atleast_1d(ss); out=np.zeros_like(s,dtype=float);sc=math.log(c/p)
    interior=(s>0)&(s<sc)
    out[s>=sc]=1.
    a=p*np.exp(s[interior,None])
    if not len(a):return out
    x,weights=nodes(order)
    t=np.sin(np.pi*x/2)**2;v=np.cos(np.pi*x/2)**2
    jac=weights*(np.pi/2)*np.sin(np.pi*x)
    split_tail=tail(h,p,a)
    left=1-split_tail
    u=left*t;uc=split_tail+left*v
    h1=tail(h-displacement(p,a,u,uc),a,c)
    val=left[:,0]*(((h1-w)**2)@jac)
    # A probability interval below 1e-250 contributes at most its length.
    mask=split_tail[:,0]>1e-250
    if np.any(mask):
        right=split_tail[mask];u=left[mask]+right*t;uc=right*v
        h2=tail(h-displacement(p,a[mask],u,uc),a[mask],c)
        val[mask]+=right[:,0]*(((h2-w)**2)@jac)
    out[interior]=val/(w*(1-w));return out

def physical_density(z,r):
    e=math.exp(-z);den=(-math.expm1(-z))**2+4*e*math.cos(math.pi*r/2)**2
    return float(np.sinc(r))*e/den

def physical_check(p,c,h,w,a=None):
    # Integrate the conditional upper-strip Poisson density directly over |pi*Y/a|.
    width=c if a is None else a
    r=p/width
    density=lambda z:physical_density(z,r)
    mass=2*quad(density,0,np.inf,epsabs=3e-13,epsrel=1e-12)[0]
    if a is None:
        return mass,quad(density,np.pi*h/c,np.inf,epsabs=3e-13,epsrel=1e-12)[0]
    def val(z):
        y=width*z/np.pi
        return density(z)*float((tail(h-y,a,c)-w)**2+(tail(h+y,a,c)-w)**2)/(w*(1-w))
    # The density beyond z=80 is negligible at the interior test locations.
    points=[v for v in (np.pi*h/a,) if 0<v<80]
    return mass,quad(val,0,80,points=points,epsabs=2e-12,epsrel=1e-10,limit=200)[0]

class Profile:
    def __init__(self,p,f,w,panels=512,m=8192):
        self.p,self.f,self.w=p,f,w
        self.c=p**(1-f);self.L=-math.log(p);self.sc=math.log(self.c/p)
        self.h=0. if w==.5 else float(displacement(p,self.c,1-w,w))
        self.edges=np.linspace(0,self.sc,panels+1)
        self.phi=phi_quantile(p,self.c,self.h,w,self.edges,192)
        self.lo=np.zeros(panels+1);self.hi=np.ones(panels+1);self.lo[-1]=1.;self.hi[0]=0.
        u=np.arange(1,m)/m;v=1-u
        for i in range(1,panels,20):
            k=slice(i,min(i+20,panels));a=p*np.exp(self.edges[k,None])
            h2=tail(self.h-displacement(p,a,u,v),a,self.c)**2
            centered=(h2.sum(axis=1)/m-w*w)/(w*(1-w))
            self.lo[k]=np.maximum(0,centered-1e-10);self.hi[k]=np.minimum(1,centered+1/(m*w*(1-w))+1e-10)
        x,weights=nodes(192);self.s=self.sc*np.sin(np.pi*x/2)**2
        self.weights=weights*self.sc*np.pi/2*np.sin(np.pi*x)
        self.g=phi_quantile(p,self.c,self.h,w,self.s,192)
        coarse=phi_quantile(p,self.c,self.h,w,self.edges,96)
        mass,wcheck=physical_check(p,self.c,self.h,w)
        physical=[]
        for frac in (.125,.5,.875):
            a=p*math.exp(frac*self.sc); mtest,ptest=physical_check(p,self.c,self.h,w,a)
            q=phi_quantile(p,self.c,self.h,w,[frac*self.sc],192)[0]
            physical.append((abs(1-mtest),abs(ptest-q)))
        self.check=dict(mass_error=max(abs(mass-1),*[v[0] for v in physical]),weight_error=abs(wcheck-w),
             phi_order_shift=float(np.max(abs(self.phi-coarse))),physical_phi_shift=max(v[1] for v in physical),
             min_phi=float(self.phi.min()),max_phi=float(self.phi.max()),min_forward_delta=float(np.min(np.diff(self.phi))))
        assert self.check['weight_error']<2e-10 and self.check['mass_error']<2e-9,self.check
        assert self.check['phi_order_shift']<3e-6 and self.check['physical_phi_shift']<3e-6,self.check
        assert self.phi.min()>=0 and self.phi.max()<=1+2e-10 and np.min(np.diff(self.phi))>=-1e-9,self.check
        assert np.all(self.lo<=self.phi+1e-10) and np.all(self.hi>=self.phi-1e-10)
    def integ(self,z):
        end=self.L-self.sc
        after=end if z==0 else -np.expm1(-z*end)/z
        widths=np.diff(self.edges)
        if z:widths=np.exp(-z*(self.L-self.edges[1:]))*(-np.expm1(-z*widths))/z
        cen=np.dot(self.g,self.weights*np.exp(-z*(self.L-self.s)))
        return np.array([self.lo[:-1]@widths,cen,self.hi[1:]@widths])+after
    def moments(self,n):
        r=1-1/n;lam=2/(n-1);z=r*r*lam; a=(1-self.w)/self.w
        B=1/n+r*lam*self.integ(lam);Bt=1/n+r*z*self.integ(z)
        P=np.expm1(self.L/n)
        return P,a*B,P+(1+P)*a*Bt,B,Bt
    def first(self,j,eps):
        hi=2
        while self.moments(hi)[1][j]>eps**2:hi*=2
        lo=1
        while hi-lo>1:
            mid=(hi+lo)//2
            if self.moments(mid)[1][j]<=eps**2:hi=mid
            else:lo=mid
        assert self.moments(hi)[1][j]<=eps**2 and (hi==2 or self.moments(hi-1)[1][j]>eps**2)
        return hi

def construct(out):
    profiles=[];pred=[];budgets=[];checks=[]
    for p in (1e-4,1e-6):
      for f,sec in ((.25,'early'),(.75,'late')):
       for w in (.5,.03):
        m=Profile(p,f,w);base=dict(p=p,f=f,section=sec,w=w,c=m.c,h=m.h)
        checks.append({**base,**m.check})
        for s,y,lo,hi in zip(m.edges,m.phi,m.lo,m.hi):
            profiles.append({**base,'s':s,'s_over_L':s/m.L,'phi':y,'phi_lo':lo,'phi_hi':hi})
        for s in np.linspace(m.sc,m.L,33)[1:]:
            profiles.append({**base,'s':s,'s_over_L':s/m.L,'phi':1.,'phi_lo':1.,'phi_hi':1.})
        for n in (64,256):
            P,W,J,B,Bt=m.moments(n)
            pred.append({**base,'N':n,'rv_p':P,'rv_w':W[1],'rv_j':J[1],'rv_w_lo':W[0],'rv_w_hi':W[2],
                    'rv_j_lo':J[0],'rv_j_hi':J[2],'B_lambda':B[1],'B_tilt':Bt[1],'mean_kills':n*m.L})
        D=m.integ(0);a=(1-w)/w
        for eps in (.25,.10):
            bounds=[m.first(i,eps) for i in range(3)]
            at=m.moments(bounds[1])[1];previous=m.moments(bounds[1]-1)[1]
            wlo=.9*w;Dup=min(m.L,1.1*D[2])
            budgets.append({**base,'epsilon':eps,'N_p':max(2,math.ceil(m.L/math.log1p(eps*eps))),
                'N_w_central':bounds[1],'N_w_lower':bounds[0],'N_w_upper':bounds[2],
                'N_w_asymptotic':max(2,math.ceil(a*(1+2*D[1])/eps**2)),
                'N_w_sufficient':max(2,math.ceil(a*(1+2*D[2])/eps**2)),
                'Lambda':D[1],'Lambda_lo':D[0],'Lambda_hi':D[2],'threshold_relvar':eps**2,
                'at_candidate_lo':at[0],'at_candidate':at[1],'at_candidate_hi':at[2],
                'at_prior_lo':previous[0],'at_prior':previous[1],'at_prior_hi':previous[2],
                'w_lower_scenario':wlo,'Lambda_upper_scenario':Dup,
                'N_sufficient_scenario':math.ceil((1-wlo)/wlo*(1+2*Dup)/eps**2)})
    for name,rows in [('reference_profiles',profiles),('predictions',pred),('budget_table',budgets),('reference_checks',checks)]:
        write(out/(name+'.csv'),rows)
