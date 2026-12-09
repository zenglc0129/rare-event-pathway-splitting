"""T05 deterministic strip reference. Does not import sampler or read production data."""

import argparse
import csv
import hashlib
import json
from math import ceil, exp, expm1, log, log1p, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre


def gauss01(order):
    x, w = roots_legendre(order)
    return (x+1)/2, w/2


def upper_tail(y, a, b):
    """P(displacement > y | successful upper hit). Stable even for rare channels."""
    theta = pi*np.asarray(a)/b
    t = np.exp(-pi*np.abs(y)/b)
    tail = np.arctan2(np.sin(theta)*t, 1+np.cos(theta)*t)/theta
    return np.where(y >= 0, tail, 1-tail)


def signed_displacements(u, p, a):
    # u lies in the right half of (0,1). a is a column array.
    theta = pi*p/a
    return a/pi*(np.log(np.sin(theta*u))-np.log(np.sin(theta*(1-u))))


def phi_high(p, c, eta, s, order):
    """Centered-square integral using transverse symmetry and endpoint-clustered nodes."""
    w = float(upper_tail(eta,p,c))
    sc = log(c/p)
    out = np.empty_like(s)
    early = (s > 0) & (s < sc)
    out[s <= 0] = 0.
    out[s >= sc] = 1.
    a = (p*np.exp(s[early]))[:,None]
    v, weights = gauss01(order)
    if eta:
        # At the section the commit function approaches a jump where Y=eta.
        # Resolve that physical location before taking the outer integral.
        tail_threshold = upper_tail(eta,p,a)
        split = 1-tail_threshold
        q = np.sin(pi*v/2)**2
        dq = pi*np.sin(pi*v)/2*weights
        def centered(u, complement):
            y = a/pi*(np.log(np.sin((pi*p/a)*u))-np.log(np.sin((pi*p/a)*complement)))
            return (upper_tail(eta-y,a,c)-w)**2/(w*(1-w))
        left = centered(split*q, tail_threshold+split*(1-q))
        right = centered(split+tail_threshold*q, tail_threshold*(1-q))
        out[early] = (left@dq)*split[:,0]+(right@dq)*tail_threshold[:,0]
        return out
    # Half-quantile, complement computed first to avoid rounding the last node to one.
    tail = (1-v)**3/2
    y = a/pi*(np.log(np.sin((pi*p/a)*(1-tail)))-np.log(np.sin((pi*p/a)*tail)))
    h_right = upper_tail(eta-y,a,c)
    h_left = upper_tail(eta+y,a,c)
    values = ((h_right-w)**2+(h_left-w)**2)/(2*w*(1-w))
    out[early] = values @ (3*(1-v)**2*weights)
    return out


def phi_rectangle(p, c, eta, s, panels):
    """Monotone raw-second-moment integral in u. Bounds are exact in real arithmetic."""
    w = float(upper_tail(eta,p,c))
    u_right = (np.arange(1,panels//2)/panels+.5)[None,:]
    a = (p*np.exp(s))[:,None]
    y = signed_displacements(u_right,p,a)
    mid = upper_tail(eta,a,c)**2
    interior = mid[:,0]+(upper_tail(eta-y,a,c)**2+upper_tail(eta+y,a,c)**2).sum(axis=1)
    lower = (interior/panels - w*w)/(w*(1-w))
    upper = ((interior+1)/panels - w*w)/(w*(1-w))
    return np.maximum(0.,lower-1e-10), np.minimum(1.,upper+1e-10)


class Profile:
    def __init__(self,p,f,eta,order,panels_s=2048,panels_u=8192):
        self.p, self.f, self.eta = p,f,eta
        self.c=p**(1-f)
        self.w=float(upper_tail(eta,p,self.c))
        self.L=-log(p)
        self.sc=log(self.c/p)
        v,weights=gauss01(order)
        self.s=self.sc*(1-np.cos(pi*v))/2
        self.weights=weights*self.sc*pi*np.sin(pi*v)/2
        self.phi=phi_high(p,self.c,eta,self.s,order)
        self.edges=np.linspace(0,self.sc,panels_s+1)
        self.lower=np.zeros(panels_s+1)
        self.upper=np.ones(panels_s+1)
        self.lower[-1], self.upper[0]=1.,0.
        for i in range(1,panels_s,64):
            idx=slice(i,min(i+64,panels_s))
            self.lower[idx],self.upper[idx]=phi_rectangle(p,self.c,eta,self.edges[idx],panels_u)

    def integrals(self,z):
        tail=self.L-self.sc if z==0 else -expm1(-z*(self.L-self.sc))/z
        ws=self.weights*np.exp(-z*(self.L-self.s))
        widths=np.diff(self.edges)
        if z:
            widths=np.exp(-z*(self.L-self.edges[1:]))*(-np.expm1(-z*widths))/z
        return np.array([self.lower[:-1]@widths, self.phi@ws, self.upper[1:]@widths])+tail

    def stats(self,n):
        r=1-1/n
        lam=2/(n-1)
        a=(1-self.w)/self.w
        bp=1/n+r*lam*self.integrals(lam)
        joint=expm1(self.L/n)+exp(self.L/n)*a*(1/n+r*(r*r*lam)*self.integrals(r*r*lam))
        return a*bp, joint


def rows_for(profile, ns, epsilon, order):
    n_p=max(2,ceil(profile.L/log1p(epsilon**2)))
    # Strictly decreasing exact B_N: the two adjacent deterministic intervals
    # must separately put the threshold on the correct side.
    n=2
    while profile.stats(n)[0][1]>epsilon**2:
        n+=1
    at=profile.stats(n)[0]
    before=profile.stats(n-1)[0] if n>2 else None
    certified=at[2]<=epsilon**2 and (before is None or before[0]>epsilon**2)
    budgets=dict(p=profile.p,f=profile.f,c=profile.c,eta=profile.eta,w=profile.w,
                 epsilon=epsilon,Np=n_p,Nw=n,Nw_bracket_certified=bool(certified),
                 RVw_at_Nw_lower=at[0],RVw_at_Nw_upper=at[2],
                 RVw_prior_lower=before[0] if before is not None else None,
                 RVw_prior_upper=before[2] if before is not None else None)
    variance=[]
    for n in ns:
        rv,joint=profile.stats(n)
        assert rv[0]<=rv[1]<=rv[2] and joint[0]<=joint[1]<=joint[2]
        variance.append(dict(p=profile.p,f=profile.f,c=profile.c,eta=profile.eta,w=profile.w,
            N=n,p_channel=profile.p*profile.w,mean_K=n*profile.L,lambda_depth=profile.integrals(0)[1],
            var_w=profile.w**2*rv[1],rv_w=rv[1],rv_w_lo=rv[0],rv_w_hi=rv[2],
            rv_p=expm1(profile.L/n),rv_joint=joint[1],rv_joint_lo=joint[0],rv_joint_hi=joint[2],
            var_p=profile.p**2*expm1(profile.L/n),
            var_joint=(profile.p*profile.w)**2*joint[1],rmse_p=profile.p*sqrt(expm1(profile.L/n)),
            rmse_joint=profile.p*profile.w*sqrt(joint[1])))
    s=np.unique(np.r_[np.linspace(0,profile.sc,101),np.linspace(profile.sc,profile.L,51)])
    phi=phi_high(profile.p,profile.c,profile.eta,s,order)
    x=profile.p*np.exp(s)
    curve=[dict(p=profile.p,f=profile.f,c=profile.c,eta=profile.eta,w=profile.w,
                s=t,x=xx,phi=y) for t,xx,y in zip(s,x,phi)]
    return budgets,variance,curve


def dump_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    budgets,variance,curve,accuracy=[],[],[],[]
    for p in (.125,.03125):
        for f in (.25,.5,.75):
            for eta in ([0.,.18] if p==.125 and f in (.25,.75) else [0.]):
                ns=(16,64,256) if eta else (16,32,64,128,256,512)
                fine=Profile(p,f,eta,192)
                budget,rows,points=rows_for(fine,ns,.25,192)
                if not budget["Nw_bracket_certified"] and eta==0:
                    fine=Profile(p,f,eta,192,8192,16384)
                    budget,rows,points=rows_for(fine,ns,.25,192)
                coarse=Profile(p,f,eta,96,32,64)
                change=max(abs(fine.stats(n)[k][1]-coarse.stats(n)[k][1]) for n in ns for k in (0,1))
                assert change<1e-6
                # Every central reference is checked against a separate rectangle enclosure.
                assert max(row["rv_w_hi"]-row["rv_w_lo"] for row in rows) < .007
                budgets.append(budget); variance.extend(rows); curve.extend(points)
                accuracy.append(dict(p=p,f=f,eta=eta,order_shift=change,
                    lambda_lower=fine.integrals(0)[0],lambda_upper=fine.integrals(0)[2],
                    max_rv_w_bracket_width=max(r['rv_w_hi']-r['rv_w_lo'] for r in rows)))
                print(p,f,eta,"w",fine.w,"Np,Nw",budget["Np"],budget["Nw"],
                      "strict bounds",budget["Nw_bracket_certified"],"order_shift",change,flush=True)
    for name,rows in (("predictions",variance),("budgets",budgets),("profiles",curve),("accuracy",accuracy)):
        dump_csv(args.output/(name+".csv"),rows)
    meta=dict(method="Harmonic measure quadrature, analytic downstream, separate monotone bounds",
        primary_eta=0,secondary_eta=.18,relative_RMSE_target=.25,seeds=[],
        probability_grid=[.125,.03125],depth_fractions=[.25,.5,.75],levels="s=log(x/p)",
        bound_caveat="Real-arithmetic Riemann enclosures plus 1e-10 ordinate roundoff margin; not directed rounding.",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.glob("*.csv"))})
    (args.output/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
