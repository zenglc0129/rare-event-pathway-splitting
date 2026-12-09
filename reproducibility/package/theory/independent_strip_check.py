"""Check the saved reference by direct integration in physical transverse position."""

import csv
from math import atan, exp, expm1, log, pi
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre

from strip_reference_probe import phi_fourier

HERE=Path(__file__).resolve().parent


def nodes(n):
    v,w=roots_legendre(n)
    return (1+v)/2,w/2


def pdf(y,p,a):
    ang=pi*p/a
    v=pi*np.abs(y)/a
    t=np.exp(-v)
    den=(-np.expm1(-v))**2+4*t*np.cos(ang/2)**2
    return np.sin(ang)/p*t/den


def risk(p,c,a,eta,w,inner):
    # Integrate over y>=0 using symmetry, in the tan-coordinate with scale a-p
    # so the sharply peaked past density is resolved even just after launch.
    if a<=p:return 0.
    if a>=c:return 1.
    scale=a-p
    v,mass=inner
    mid=2/pi*atan(eta/scale)
    out=0.
    for lo,hi in ((0,mid),(mid,1)):
        if hi==lo:continue
        t=lo+(hi-lo)*np.sin(pi*v/2)**2
        y=scale*np.tan(pi*t/2)
        jac=scale*pi/2/np.cos(pi*t/2)**2*(hi-lo)*pi*np.sin(pi*v)/2
        angle=pi*a/c
        H=lambda Y:.5+np.arctan2(np.tanh(pi*(Y-eta)/(2*c))*np.sin(angle/2),np.cos(angle/2))/angle
        out+=mass@(jac*pdf(y,p,a)*((H(y)-w)**2+(H(-y)-w)**2))
    return out/(w*(1-w))


def main():
    rows=list(csv.DictReader((HERE/"T05_verified_reference/predictions.csv").open()))
    rows+=list(csv.DictReader((HERE/"budget_predictions.csv").open()))
    cases=sorted({(float(r["p"]),float(r["f"]),float(r["eta"])) for r in rows})
    errors=[]
    for p,f,eta in cases:
        c=p**(1-f); L=-log(p); sc=log(c/p)
        w,err=quad(lambda y:pdf(y,p,c),eta,np.inf,epsabs=1e-13,epsrel=1e-13)
        ns=[r for r in rows if (float(r["p"]),float(r["f"]),float(r["eta"]))==(p,f,eta)]
        inner=nodes(160)
        u,weights=nodes(144)
        s=.5*sc*(1-np.cos(pi*u))
        prob=np.array([risk(p,c,p*exp(t),eta,w,inner) for t in s])
        ds=weights*sc*pi*np.sin(pi*u)/2
        def B(n,z):
            kernel=ds*np.exp(-z*(L-s))
            post=-expm1(-z*(L-sc))/z
            return 1/n+(1-1/n)*z*(kernel@prob+post)
        mx=0.
        for row in ns:
            n=int(row["N"]); z=2/(n-1); r=1-1/n
            var=(1-w)/w*B(n,z)
            joint=exp(L/n)*(1+(1-w)/w*B(n,r*r*z))-1
            assert float(row["rv_w_lo"])<=var<=float(row["rv_w_hi"])
            assert float(row["rv_joint_lo"])<=joint<=float(row["rv_joint_hi"])
            mx=max(mx,abs(var-float(row["rv_w"])),abs(joint-float(row["rv_joint"])))
        assert mx<2e-8 and abs(w-float(ns[0]["w"]))<2e-13
        ferr=None
        if eta==0:
            a=(p*c)**.5
            fourier,trunc=phi_fourier(p,a,c,256,28/(c-a))
            ferr=abs(fourier-risk(p,c,a,eta,w,inner))
            assert ferr<2e-8
        errors.append((p,f,eta,mx,ferr))
        print("p, f, eta, max RV discrepancy, interior Fourier discrepancy:",errors[-1])
    print("all 42 standard and two budget rows fall inside their saved bounds")


if __name__=="__main__":
    main()
