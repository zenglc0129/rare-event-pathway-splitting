"""CPU binary64 checks for the revised implementation. D1_CHECK_PROTOCOL.md fixes tolerances."""
from datetime import datetime, timezone
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from erebus.algorithms import proposed_iows as iows
from erebus.algorithms.base import Model2Adapter
from erebus.algorithms.channel_stratified_oracle import systematic_stratified_counts
from erebus.algorithms.weighted_ensemble import _huber_kim_resample_bin


def close(actual, expected):
    tol = 128 * np.finfo(np.float64).eps * np.maximum(1., np.abs(expected))
    assert np.all(np.abs(np.asarray(actual) - expected) <= tol), (actual, expected)


class Offsets:
    def __init__(self, *values):
        self.it = iter(values)

    def random(self):
        return next(self.it)


def count_cells(lengths):
    """Each interval between cumulative-length residues has a constant count vector."""
    lengths = list(map(Fraction, lengths))
    edges = {Fraction(0), Fraction(1)}
    total = Fraction(0)
    for length in lengths:
        total += length
        edges.add(total % 1)
    cuts = sorted(edges)
    kappa = np.array(lengths, dtype=float)
    for low, high in zip(cuts, cuts[1:]):
        mid = float((low + high) / 2)
        yield float(high-low), systematic_stratified_counts(kappa, Offsets(mid)), mid


class Stage:
    """A deterministic adapter with supplied pre-branch panel, then terminal absorption."""
    n_channels = 2
    fc_to_channel = staticmethod(Model2Adapter.fc_to_channel)

    def __init__(self, weights, y, roots, first=None, mode="hit"):
        n = len(weights)
        first = np.array(first if first is not None else [1] * n, dtype=int)
        self.panel = dict(weights=np.array(weights), coords=np.column_stack([np.zeros(n), y]),
                          root_ids=np.array(roots), fc=first, lc=-first, scores=np.full(n,.5))
        self.mode = mode

    def init_walkers(self, n):
        return dict(root_ids=np.arange(n), weights=np.full(n,1/n), scores=np.full(n,.25))

    def eval_score_grads(self, coords):
        return np.tile([1.,0.], (len(coords),1))

    def advance_walkers(self, walkers, rng, l_target):
        panel = self.panel
        empty = {k:v[:0] for k,v in panel.items()}
        if self.mode == "lose":
            return empty, empty, 0, 0
        if self.mode == "bank":
            return empty, panel, 0, 0
        if l_target < 1:
            return panel, empty, 0, 0
        return empty, walkers, 0, 0


def run(stage, m, offsets, **kwargs):
    captured = []
    def observe(kappa, rng):
        captured.append(kappa.copy())
        return systematic_stratified_counts(kappa, rng)
    with patch.object(iows, "systematic_stratified_counts", observe):
        res = iows.run_iows(stage, [.5,1.], m_init=m, rng=Offsets(*offsets), **kwargs)
    return res, captured


def systematic():
    assert systematic_stratified_counts([],Offsets()).size == 0
    for lengths in [["1"],["1","2"],["1/5"],["1/2","1/2"],["2/5","3/5","2/5"]]:
        k = np.array(list(map(Fraction,lengths)),float)
        cells = list(count_cells(lengths))
        close(sum(p*n for p,n,_ in cells), k)
        for _, n, _ in cells:
            assert np.all((n==np.floor(k)) | (n==np.ceil(k)))
    cells = list(count_cells(["2/5","3/5","2/5"]))
    covariance = sum(p*(n[0]-.4)*(n[2]-.4) for p,n,_ in cells)
    close(covariance,.24)
    print("positive pair covariance", covariance)


def full_branches():
    stage = Stage([.25,.25,.25], [-1,1,1], [0,1,2], [1,-1,-1])
    group1, group2 = [Fraction(107,60)], [Fraction(133,120)]*2
    totals, masses = set(), []
    mean_mass = mean_channel = mean_ratio = 0.
    for first,second in product(count_cells(group1),count_cells(group2)):
        p,_,u = first
        q,_,v = second
        res, k = run(stage, 4, [u,v])
        close(k[0],np.array(group1,float))
        close(k[1],np.array(group2,float))
        totals.add(res.n_reactive_paths)
        masses.append(res.p_hat)
        mean_mass += p*q*res.p_hat
        mean_channel += p*q*res.p_channels_hat[1]
        mean_ratio += p*q*res.w_channels_hat[1]
        close(res.p_channels_last_hat,res.p_channels_hat[::-1])
        close(res.root_weights.sum()/4,res.p_hat)
        assert res.root_weights[3] == 0
    assert totals == {3,4,5}
    close(mean_mass,.75); close(mean_channel,.25)
    assert min(masses)<.75<max(masses) and abs(mean_ratio-1/3)>1e-5
    print("default allocation", sorted(totals), "mass range",min(masses),max(masses),
          "means mass/channel/ratio",mean_mass,mean_channel,mean_ratio)
    for mode in ["lose","bank"]:
        res, k = run(Stage([.5,.5], [0,0], [0,1], [1,-1], mode), 2, [])
        assert not k
        if mode == "lose":
            assert res.p_hat==res.m_eff==res.n_reactive_paths==0
            assert np.isnan(res.w_channels_hat).all()
        else:
            close(res.p_channels_hat,np.array([.5,.5]))
    _, k = run(Stage([.99,.01],[0,0],[0,1]),2,[.7],target_n=100)
    close(k[0],np.array([8.,1.]))
    _, k = run(Stage([.999,.001],[0,0],[0,1]),2,[.7])
    close(k[0],np.array([1.998,.2]))
    stage = Stage([.25,.25,.25],[0,0,0],[0,0,2],[1,1,-1])
    _, k = run(stage,3,[.1], beta_clade=1.)
    close(k[0],np.array([.75,.75,1.5]))
    _, k = run(stage,3,[.1], beta_clade=0.)
    close(k[0],np.ones(3))
    _, k = run(Stage([1.],[0],[0]),1,[.1],kappa_min=.2,kappa_max=.4)
    close(k[0],np.ones(1))
    res,_=run(Stage([.5,.5],[-1,1],[0,1]),2,[.2,.4],target_n=1)
    assert res.n_reactive_paths==2
    for offset,keep in [(.1,0),(.9,1)]:
        # WE's merge supplies a complete parent index. IOWS itself does not merge.
        idx,weights=_huber_kim_resample_bin(np.array([0,1]),np.array([.25,.75]),1,Offsets(offset))
        assert idx.tolist()==[keep]
        close(weights,np.ones(1))
        assert np.array([1,-1])[idx][0]==[1,-1][keep]
    print("clade, upper/lower clipping, post-clip inflation, infeasible target, absorption, clone/merge labels: pass")


class NormalArray:
    """Deterministic driver for one-step adapter tests."""
    def __init__(self,value):
        self.value=value
        self.draws=0
    def standard_normal(self,shape):
        self.draws+=1
        return np.full(shape,self.value,dtype=float)


def truncation_and_replay():
    def fresh():
        return Model2Adapter(max_steps=1, score_type="geometric")
    def step(ad, rng, cap):
        return ad.advance_walkers(ad.init_walkers(1),rng,1.,max_steps_run=cap)
    ad=fresh()
    zero,one=NormalArray(0),NormalArray(1)
    first, hit, st, _=step(ad,zero,1)
    assert st==1 and hit["weights"].size==0
    carry,_,_,_=step(ad,one,1)
    assert one.draws==1
    direct,_,_,_=step(fresh(),one,1)
    assert not np.allclose(carry["coords"],first["coords"])
    close(direct["coords"],carry["coords"])
    dropped,hit,st,_=step(fresh(),zero,None)
    assert st==1 and dropped["weights"].size==hit["weights"].size==0
    print("one-step fresh-minus-reused coordinates",(direct["coords"]-carry["coords"]).tolist(),
          "default-cap returned active/hit",dropped["weights"].size,hit["weights"].size)


if __name__ == "__main__":
    print("start",datetime.now(timezone.utc).isoformat(), "numpy", np.__version__,flush=True)
    systematic()
    full_branches()
    truncation_and_replay()
    print("end",datetime.now(timezone.utc).isoformat(),flush=True)
