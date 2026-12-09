"""Finite-state population CTMC and exact neutral-forest controls. No project imports."""

from fractions import Fraction as F
from itertools import product
from math import comb, exp
import json
import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm


def population(n):
    return [(j, k) for j in range(n+1) for k in range(n-j+1)]


def generator(states, n, w, reveal, clock_scale):
    # State (yes, no); remaining replicas have an unrevealed mark.
    indices = {s: k for k,s in enumerate(states)}
    q = np.zeros((len(states),len(states)))
    for k,(j,b) in enumerate(states):
        counts = [j,b,n-j-b]
        for old in range(3):
            for parent in range(3):
                if old==parent or counts[old]*counts[parent]==0:
                    continue
                new = counts.copy()
                new[old]-=1
                new[parent]+=1
                q[k,indices[tuple(new[:2])]] += clock_scale*counts[old]*counts[parent]/(n-1)
        for kind,prob in enumerate((w,1-w)):
            if counts[2] and reveal:
                new = list((j,b))
                new[kind]+=1
                q[k,indices[tuple(new)]] += counts[2]*reveal*prob
        q[k,k]=-q[k].sum()
    return q


def variance(n,w,L,h,scale,profile):
    states=population(n)
    law=np.zeros(len(states))
    law[0]=1
    if profile=='sharp':
        start=.4*L
        # Before the common reveal all particles have the same unmarked state.
        # Independent marks at the reveal point are inherited by later copies.
        law[:]=0
        for j in range(n+1):
            law[states.index((j,n-j))]=comb(n,j)*w**j*(1-w)**(n-j)
        law=law@expm((L-start)*generator(states,n,w,0,scale))
        phi=lambda s: float(s>=start)
        knots=[start]
    else:
        reveal=h if profile=='smooth' else 0
        law=law@expm(L*generator(states,n,w,reveal,scale))
        phi=lambda s: 1-exp(-reveal*s)
        knots=[]
    # Integrate out final independent assignments for still-undecided walkers.
    observed=sum(pr*((j+(n-j-b)*w-n*w)**2+(n-j-b)*w*(1-w))/n**2
                 for (j,b),pr in zip(states,law))
    a=2*scale/(n-1)
    theory=w*(1-w)/n*(1+(n-1)*a*quad(lambda s: exp(-a*(L-s))*phi(s),0,L,points=knots)[0])
    assert min(law)>-1.e-13 and abs(sum(law)-1)<1.e-12
    assert abs(observed-theory)<2.e-13
    return observed, theory


def forest_check():
    # Three roots, two successive neutral Moran arrows. Enumerate both arrows and
    # all iid founder terminal marks in the early-reveal model. Group by endpoint W.
    arrows=list((i,j) for i in range(3) for j in range(3) if i!=j)
    totals={}
    for events in product(arrows,repeat=2):
        roots=list(range(3))
        for killed,parent in events:
            roots[killed]=roots[parent]
        occ=tuple(roots.count(i) for i in range(3))
        for bits in product((0,1), repeat=3):
            target_count=sum(bits)
            p=F(1,36)*F(1,3)**target_count*F(2,3)**(3-target_count)
            data=totals.setdefault(occ,[F(0),F(0)])
            data[0]+=p
            if not any(bits[i] for i in roots):
                data[1]+=p
    for occ,(p,miss) in totals.items():
        assert miss/p==F(2,3)**sum(k>0 for k in occ)
    assert sum(t[0] for t in totals.values())==1
    return len(totals)


if __name__=='__main__':
    L,w,h=2.6,.31,.7
    results=[]
    for n in (2,3,5):
        for profile in ('sharp','smooth','terminal'):
            normal,exact=variance(n,w,L,h,1,profile)
            tilted,tilted_exact=variance(n,w,L,h,(1-1/n)**2,profile)
            assert tilted<=normal+2.e-13
            results.append({'n':n,'profile':profile,'population_variance':normal,
                            'unweighted_error':abs(normal-exact),'tilted_error':abs(tilted-tilted_exact)})
    print(json.dumps({'cpu_fp':'float64','variance_controls':results,
                      'exact_forest_weight_vectors':forest_check()},indent=2))
