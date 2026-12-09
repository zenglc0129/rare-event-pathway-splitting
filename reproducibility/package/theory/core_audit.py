"""Independent small finite-state and analytic checks. No baseline program imports."""

import csv
from fractions import Fraction
from itertools import product
from math import comb, exp, expm1, factorial, log, log1p, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_bvp
from scipy.linalg import expm
from scipy.special import log_ndtr


HERE=Path(__file__).resolve().parent


def finite_state(n,w,L,h,reveal,theta):
    """Propagate the weighted distribution of (undecided, positive, negative) counts."""
    states=[(u,v,n-u-v) for u in range(n+1) for v in range(n-u+1)]
    idx={x:i for i,x in enumerate(states)}
    A=np.zeros((len(states),len(states)))
    for i,state in enumerate(states):
        # Each of the N slots is selected as victim at unit rate. Counting all
        # copy events matters because theta multiplies even silent replacements.
        for victim,parent in product(range(3),repeat=2):
            multiplicity=state[victim]*(state[parent]-int(victim==parent))
            if not multiplicity:
                continue
            new=list(state); new[victim]-=1; new[parent]+=1
            rate=multiplicity/(n-1)
            A[i,idx[tuple(new)]]+=theta*rate
            A[i,i]-=rate
        if reveal=="gradual" and state[0]:
            for target,chance in ((1,w),(2,1-w)):
                new=list(state); new[0]-=1; new[target]+=1
                rate=h*state[0]*chance
                A[i,idx[tuple(new)]]+=rate
                A[i,i]-=rate
    initial=np.zeros(len(states))
    if reveal=="step":
        # Before the deterministic reveal the counts never change. The number
        # of earlier copies has its full generating mass, including silent ones.
        for k in range(n+1):
            initial[idx[(0,k,n-k)]]=comb(n,k)*w**k*(1-w)**(n-k)*exp(.51*n*(theta-1))
        dist=initial@expm((L-.51)*A)
    else:
        initial[idx[(n,0,0)]]=1.
        dist=initial@expm(L*A)
    # Remaining undecided slots reveal independent Bernoulli terminal labels.
    k1=[(v+u*w)/n for u,v,_ in states]
    k2=[((v+u*w)**2+u*w*(1-w))/n**2 for u,v,_ in states]
    return float(dist.sum()),float(dist@k1),float(dist@k2)


def table():
    L,w,h=1.7,.3,.83
    rows=[]
    for n,reveal in product((2,3,4,7),("terminal","step","gradual")):
        p=exp(-L); r=1-1/n; z=2/(n-1)
        def B(rate):
            if reveal=="terminal":
                return 1/n
            if reveal=="step":
                weighted= -expm1(-rate*(L-.51))/rate
            else:
                weighted=quad(lambda s:exp(-rate*(L-s))*(-expm1(-h*s)),0,L)[0]
            return 1/n+r*rate*weighted
        one,mean_w,second_w=finite_state(n,w,L,h,reveal,1.)
        p_from_grid,joint_mean,_=finite_state(n,w,L,h,reveal,r)
        p2_from_grid,_,joint_second=finite_state(n,w,L,h,reveal,r*r)
        obs=second_w/w**2-1
        joint=joint_second/(p*w)**2-1
        exact=(1-w)/w*B(z)
        exact_joint=exp(L/n)*(1+(1-w)/w*B(r*r*z))-1
        assert max(abs(one-1),abs(mean_w-w),abs(p-p_from_grid),abs(joint_mean-p*w),
                   abs(p2_from_grid/p**2-exp(L/n)),abs(obs-exact),abs(joint-exact_joint))<8e-13
        rows.append(dict(N=n,profile=reveal,rv_w_state=obs,rv_w_formula=exact,
                         rv_joint_state=joint,rv_joint_formula=exact_joint,
                         joint_mean=joint_mean))
    with (HERE/"T03_table_s1.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print("Table S1 independently reconstructed:",[(r["profile"],r["rv_w_state"],r["rv_joint_state"])
                                                    for r in rows if r["N"]==3])
    print("maximum state vs theorem discrepancies",max(abs(r["rv_w_state"]-r["rv_w_formula"]) for r in rows),
          max(abs(r["rv_joint_state"]-r["rv_joint_formula"]) for r in rows))


def endpoints_and_precision():
    for n,L in product((2,3,10),(.1,1.7,10)):
        r=1-1/n; b=2/(n*(n-1)); s0=L/3
        d=lambda k:1-r*(1-b*(L-s0)/L)**k
        mean=n*L
        mass=exp(-mean); avg=0.
        for k in range(400):
            avg+=mass*d(k)
            mass*=mean/(k+1)
        assert abs(avg-(1-r*exp(-2*(L-s0)/(n-1))))<4e-14
        assert abs(d(0)-1/n)<2e-16 and d(1)>d(0)
        assert 1-r*exp(-2*(L-s0)/(n-1)) <= (1+2*(L-s0))/n
    eps=.5; L=4001
    step=lambda n:1-(1-1/n)*exp(-2*(L-1)/(n-1))
    assert step(27812)>eps**2>=step(27813)
    assert expm1(L/17930)>eps**2>=expm1(L/17931)
    print("step and zero-depth boundaries; N=2; Poisson mixing; rounded 17931 / 27813 verified")
    n=2; L=.1; d=L/2; w=.5; r=.5; z=2/(n-1)
    def B(tilt):return 1-r*exp(-z*tilt*d)
    negative=exp(-2*L+L/n)*w*(1-w)*(B(r*r)-B(1))
    centered=negative-2*exp(-2*L)*w*(1-w)*(B(r)-B(1))
    assert centered>0>negative
    print("raw squared-probability covariance",negative,"centered squared-error covariance",centered)


def six_roots():
    F=Fraction
    # Generate each terminal status by two exact hitting probabilities and
    # a Bernoulli split. Exchangeability compresses later roots to a count pair.
    per={}
    def add(key,prob): per[key]=per.get(key,F(0))+prob
    reach=F(1,4)/F(3,4)
    add((0,0),1-reach)
    for j,copies in ((1,1),(0,2)):
        for n in range(copies+1):
            add((2*n//copies,int(j and n)),reach/2*comb(copies,n)*F(3,4)**n*F(1,4)**(copies-n))
    groups={(0,0,False):F(1)}
    for _ in range(6):
        nxt={}
        for (half,full,hit),mass in groups.items():
            for (units,j),single in per.items():
                key=(half+int(units==1),full+int(units==2),hit or bool(j))
                nxt[key]=nxt.get(key,F(0))+mass*single
        groups=nxt
    assert sum(groups.values())==1 and groups[(6,0,False)]==F(1,16**6)
    assert groups.get((6,0,True),0)==0
    eligible=miss=F(0)
    for (half,full,hit),mass in groups.items():
        denom=half+4*full
        if denom and F((half+2*full)**2,denom)/2 >= log(20):
            eligible+=mass
            if not hit:miss+=mass
    assert eligible==F(117713,1073741824) and miss/eligible==F(793,117713)
    print("six roots: all-half mass",groups[(6,0,False)],"conditional miss 1; eligible",eligible,
          "joint",miss,"miss|eligible",miss/eligible)


def local_boundary():
    # Finite-interval numerical BVP as a check on the integral representation.
    z_b=.8; gamma=.7; big=13.
    def g(v,z): return quad(lambda t:t**v*exp(-z*t-t*t/2),0,np.inf,epsabs=2e-13)[0]
    def bfun(z):return z-2*np.exp(-z*z/2-.5*log(2*pi)-log_ndtr(-z))
    mesh=np.linspace(z_b,big,121)
    u=solve_bvp(lambda z,y:np.vstack((y[1],gamma*y[0]-bfun(z)*y[1])),
                lambda left,right:np.array([left[0]-1,right[1]+(gamma/big)*right[0]]),
                mesh,np.vstack((np.ones_like(mesh),np.zeros_like(mesh))),tol=1e-8,max_nodes=3000)
    assert u.success
    analytic=(g(gamma,3)/g(0,3))/(g(gamma,z_b)/g(0,z_b))
    from math import gamma as gamma_function
    enhancement=(gamma_function(1+gamma)/(z_b**gamma*g(gamma,z_b)/g(0,z_b)))**2
    assert enhancement>1 and abs(float(u.sol(3)[0])-analytic)<2e-8
    print("local finite-start transform at z=3:",analytic,"BVP",float(u.sol(3)[0]),
          "relative large-z prefactor",enhancement)


if __name__=="__main__":
    table()
    endpoints_and_precision()
    six_roots()
    local_boundary()
