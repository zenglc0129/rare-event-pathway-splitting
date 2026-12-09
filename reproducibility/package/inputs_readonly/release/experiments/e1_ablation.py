"""Model 2 projection ablation and finite-horizon cost audit with a fresh adapter per row.

Run from the EREBUS engineering root. Supply a CSV with method,seed columns.
All methods use identical frozen PDE data. No raw data is ever overwritten.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
import traceback

import numpy as np
from scipy.interpolate import RegularGridInterpolator

def project_root():
    if "EREBUS_PROJECT_ROOT" in os.environ:
        return Path(os.environ["EREBUS_PROJECT_ROOT"]).resolve()
    return next(p for p in Path(__file__).resolve().parents
                if (p / "data/processed/model2_reference_pde.npz").is_file())


ROOT = project_root()
SOURCE = Path(os.environ.get("EREBUS_SOURCE_DIR",ROOT/"jcp_revision/release/src")).resolve()
if not SOURCE.exists():
    SOURCE = ROOT / "src"
sys.path.insert(0, str(SOURCE))
from erebus.algorithms import base as imported_base
from erebus.algorithms.base import Model2Adapter, build_sampling_result
from erebus.algorithms.channel_stratified_oracle import systematic_stratified_counts
from erebus.algorithms.fixed_level_splitting import _clone_walkers
from erebus.algorithms.proposed_iows import _spatial_transverse_strata, _transverse_coordinate
from erebus.algorithms.revo_diversity import run_revo_we
from erebus.algorithms.weighted_ensemble import run_weighted_ensemble
from erebus.diagnostics.prd import classify_prd, exponential_threshold
from erebus.utils.logging_manifest import make_rng

PDE = ROOT / "data/processed/model2_reference_pde.npz"
CALIBRATION = ROOT / "data/raw/day3_model2/S1_D0p060_d0p200_calibration.json"
D, DELTA, DT = .060, .20, .0005
X0 = (-.55, -.20)
ARMS = ("unstratified", "random", "ambient", "tangent")
BASELINES = ("WE1D", "REVO")


class GridReference:
    """Shared 801-grid arrays from the archived precomputation, with linear interpolation."""
    def __init__(self, path):
        with np.load(path,allow_pickle=False) as data:
            self.x = data["x_801"]
            self.y = data["y_801"]
            self.q_star = data["D0p060_d0p200_801_q_star"]
            plus = data["D0p060_d0p200_801_p_plus"]
        self.ix_zero = int(np.argmin(np.abs(self.x)))
        self._q = RegularGridInterpolator((self.x,self.y),self.q_star,bounds_error=True)
        self._plus = RegularGridInterpolator((self.x[:self.ix_zero+1],self.y),plus,bounds_error=True)
    def eval_q_star(self, xy):
        return self._q(xy)
    def eval_p_plus(self, xy):
        return self._plus(xy)
    def eval_point(self,x,y):
        q = float(self._q([[x,y]])[0]); plus = float(self._plus([[x,y]])[0])
        return dict(p=q,p_plus=plus,w_plus=plus/q)


def utc():
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class MeteredModel2(Model2Adapter):
    """Count physical work in the real Model2 kernel, including capped live paths."""

    def __init__(self, pde, max_steps=1_000_000):
        super().__init__(x0=X0, D=D, delta=DELTA, dt=DT, score_type="exact_committor",
                         pde_sol=pde, max_steps=max_steps)
        self.cost = dict(force_evals=0, score_evals=0, gradient_evals=0, advances=0,
                         propagation_s=0., gradient_s=0., pca_svd_calls=0,
                         projection_s=0., allocation_s=0., reference_diagnostic_s=0.,
                         systematic_groups=0)
        self.a_weight = 0.
        self.truncated_weight = 0.
        self.truncated_paths = 0

    def init_walkers(self, m_init):
        self.cost["score_evals"] += 1   # the launch score is computed once then broadcast
        return super().init_walkers(m_init)

    def eval_score_grads(self, coords):
        t = perf_counter()
        result = super().eval_score_grads(coords)
        self.cost["gradient_s"] += perf_counter()-t
        self.cost["gradient_evals"] += len(coords)
        return result

    def advance_walkers(self, walkers, rng, l_target=1., max_steps_run=None):
        t = perf_counter()
        xy = walkers["coords"]
        at_a = (xy[:, 0]-self.ax)**2 + (xy[:, 1]-self.ay)**2 <= self.r_A2
        at_b = (xy[:, 0]-self.bx)**2 + (xy[:, 1]-self.by)**2 <= self.r_B2
        limit = self.max_steps if max_steps_run is None else max_steps_run
        target, hit, steps, force = super().advance_walkers(walkers, rng, l_target, limit)
        # With an explicit limit all unabsorbed rows appear in target, including censored rows.
        new_a = len(xy)-len(target["weights"])-len(hit["weights"])-int(at_a.sum())
        new_b = len(hit["weights"])-int((at_b & ~at_a).sum())
        if new_a < 0 or new_b < 0 or new_a+new_b > steps:
            raise ArithmeticError("Inconsistent terminal counts in score accounting")
        self.cost["score_evals"] += steps-new_a-new_b
        self.cost["advances"] += 1
        self.cost["force_evals"] += force
        self.a_weight += float(walkers["weights"].sum()-target["weights"].sum()-hit["weights"].sum())
        if max_steps_run is None:
            reached = target["scores"] >= l_target if l_target < 1 else np.zeros(len(target["weights"]),bool)
            self.truncated_paths += int((~reached).sum())
            self.truncated_weight += float(target["weights"][~reached].sum())
            target = {key: value[reached] for key,value in target.items()}
        self.cost["propagation_s"] += perf_counter()-t
        return target,hit,steps,force


def get_strata(arm, ad, coords, rng):
    if arm == "unstratified":
        return np.zeros(len(coords), dtype=int)
    grads = ad.eval_score_grads(coords) if arm == "tangent" else None
    start = perf_counter()
    if arm == "tangent":
        z = _transverse_coordinate(coords,grads)
        if len(coords)>1 and np.linalg.norm(grads.mean(axis=0))<=1e-12:
            ad.cost["pca_svd_calls"] += 1
    else:
        centered = coords-coords.mean(axis=0)
        if arm == "ambient":
            _,_,vt = np.linalg.svd(centered,full_matrices=False)
            direction = vt[0]
            ad.cost["pca_svd_calls"] += 1
        elif arm == "random":
            angle = rng.uniform(0,2*np.pi)
            direction = np.array([np.cos(angle),np.sin(angle)])
        else:
            raise ValueError(arm)
        z = centered @ direction
    strata = _spatial_transverse_strata(z,6)
    ad.cost["projection_s"] += perf_counter()-start
    return strata


def allocate(targ, strata, n, rng):
    """Use the frozen order of FP64 operations and each stratum's own random offset."""
    w = targ["weights"]
    groups = np.unique(strata)
    G = groups.size
    masses = np.array([float(w[strata==g].sum()) for g in groups])
    if w.sum() <= 0:
        raise ArithmeticError("Nonpositive survivor mass")
    blended = (1-.35)*(masses/float(w.sum()))+.35*np.full(G,1/G)
    quotas = np.ones(G) if n<=G else 1.+float(n-G)*blended
    ids = targ["root_ids"]
    occupancy = np.maximum(1,np.bincount(ids,minlength=n)[ids]).astype(float)
    kappa = np.empty(len(w)); counts = np.zeros(len(w),dtype=int)
    for g,quota in zip(groups,quotas):
        ix = np.flatnonzero(strata==g)
        priority = w[ix]/(occupancy[ix]**.25)
        k = quota*(priority/float(priority.sum()))
        k = np.clip(k,.2,8.)
        if k.sum()<1:
            k = k*(1./float(k.sum()))
        kappa[ix] = k
        counts[ix] = systematic_stratified_counts(k,rng)
    return _clone_walkers(targ,counts,np.repeat(w/kappa,counts))


def diagnose_panel(panel, strata, pde):
    """Evaluate the reference after strata are chosen, without affecting the sampler."""
    weights = panel["weights"]
    xy,marks = panel["coords"],panel["fc"]
    pre = marks==0
    outside = (xy[:,0]<pde.x[0]) | (xy[:,0]>pde.x[-1]) | (xy[:,1]<pde.y[0]) | (xy[:,1]>pde.y[-1])
    invalid = outside | (pre & (xy[:,0]>pde.x[pde.ix_zero]))
    select = pre & ~invalid
    chi = (marks>0).astype(float)
    if select.any():
        q = pde.eval_q_star(xy[select]); pj = pde.eval_p_plus(xy[select])
        chi[select] = np.divide(pj,q,out=np.full(len(q),np.nan),where=q>0)
    invalid |= ~np.isfinite(chi) | (chi < -1e-12) | (chi > 1+1e-12)
    groups = np.unique(strata)
    sizes = [int(np.sum(strata==g)) for g in groups]
    result = dict(alive=len(weights),occupied=len(groups),stratum_sizes=sizes,
                  weight=float(weights.sum()),out_of_grid=int(outside.sum()),
                  invalid_reference=int(invalid.sum()),n_inherited=int((~pre).sum()),
                  weighted_total_variance=None,weighted_between_variance=None,r_strata=None)
    if invalid.any():
        return result
    normalized = weights/weights.sum()
    grand = float(normalized@chi)
    var = float(normalized@((chi-grand)**2))
    between = 0.
    for g in groups:
        mask = strata==g
        mass = float(normalized[mask].sum())
        mu = float(normalized[mask]@chi[mask])/mass
        between += mass*(mu-grand)**2
    result.update(weighted_total_variance=var,weighted_between_variance=between)
    if np.ptp(chi)>0 and var>0:
        result["r_strata"] = between/var
        if not -1e-12 <= result["r_strata"] <= 1+1e-12:
            raise ArithmeticError("Between-stratum variance exceeds total")
    return result


def iows_arm(ad, pde, calibration, arm, seed, tier):
    levels = calibration["lvls_q"]
    n = calibration["params"]["IOWS_q"]["m_init"]
    rng = make_rng(seed,tier=tier)
    axes = np.random.default_rng(np.random.SeedSequence([seed,0xA415]))
    start = perf_counter()
    walkers = ad.init_walkers(n)
    banks = []
    panels = []
    for level in levels:
        if not len(walkers["weights"]):
            break
        targ,bank,_,_ = ad.advance_walkers(walkers,rng,level)
        banks.append(bank)
        if level >= 1 or not len(targ["weights"]):
            break
        strata = get_strata(arm,ad,targ["coords"],axes)
        t = perf_counter()
        panel = diagnose_panel(targ,strata,pde)
        ad.cost["reference_diagnostic_s"] += perf_counter()-t
        panel["level"] = level
        t = perf_counter()
        walkers = allocate(targ,strata,n,rng)
        ad.cost["systematic_groups"] += panel["occupied"]
        ad.cost["allocation_s"] += perf_counter()-t
        panel.update(child_mass=float(walkers["weights"].sum()),child_count=len(walkers["weights"]))
        panels.append(panel)
    def concat(field):
        return np.concatenate([b[field] for b in banks])
    force = ad.cost["force_evals"]
    result = build_sampling_result("IOWS_"+arm,False,n,2,concat("weights"),
                                   ad.fc_to_channel(concat("fc")),ad.fc_to_channel(concat("lc")),
                                   concat("root_ids"),force,force,perf_counter()-start)
    return result,panels


def run_row(pde, cfg, method, seed, tier):
    stamp = utc()
    start = perf_counter()
    adapter = MeteredModel2(pde)
    setup_s = perf_counter()-start
    if method in ARMS:
        result,panels = iows_arm(adapter,pde,cfg,method,seed,tier)
        residual = adapter.truncated_weight
        horizon = None
    else:
        params = cfg["params"]["WE1D_q" if method=="WE1D" else "REVO_WE"]
        common = dict(m_init=params["m_init"], tau_steps=params["tau_steps"], seed=seed,
                      seed_tier=tier,w_min=1e-15)
        if method=="WE1D":
            horizon = 500*common["tau_steps"]*DT
            result = run_weighted_ensemble(adapter,**common,n_per_bin=params["n_per_bin"],
                                           bin_edges=np.array(cfg["we_edges"]),max_iters=500)
        elif method=="REVO":
            horizon = 400*common["tau_steps"]*DT
            result = run_revo_we(adapter,**common,target_n=params["m_init"],w_max=params["w_max"],
                                 max_iters=400,max_swaps=2)
        else:
            raise ValueError(method)
        panels=[]
        residual = result.extra["remaining_unabsorbed_weight"]
        # Per-step group/timing statistics are not exposed by the frozen WE/REVO algorithms.
        adapter.cost["systematic_groups"] = None
        adapter.cost["allocation_s"] = None
        adapter.cost["baseline_nonpropagation_s"] = result.wall_time_s-adapter.cost["propagation_s"]
    p = result.p_hat
    plus = result.p_channels_hat[1]
    truth = pde.eval_point(*X0)
    untrimmed = exponential_threshold(result.m_eff) if result.m_eff>0 else None
    mask = untrimmed is not None and untrimmed<=truth["w_plus"]
    return dict(status="completed",started_utc=stamp,finished_utc=utc(),method=method,seed=seed,
                phase=tier,replicate_wall_s=perf_counter()-start,adapter_setup_s=setup_s,
                simulation_wall_s=result.wall_time_s,force_evals=result.total_force_evals,
                costs=adapter.cost,reference=truth,p_hat=p,p_plus_hat=float(plus),
                w_plus_hat=float(plus/p) if p>0 else None,zero_total=p==0,miss_plus=bool(plus==0),
                m_eff=result.m_eff,m_surv=result.m_surv,starting_walkers=result.m_init,
                final_reactive_paths=result.n_reactive_paths,
                total_absorbed_A_weight=adapter.a_weight,remaining_weight=float(residual),
                truncated_weight=adapter.truncated_weight,truncated_paths=adapter.truncated_paths,
                physical_horizon=horizon,estimated_quantity="first passage by horizon" if horizon else
                "eventual first passage with recorded stage censoring",prd_applicable=False,
                prd_status=classify_prd(result.m_eff,truth["w_plus"],neutral_genealogy=False),
                descriptive_threshold=untrimmed,descriptive_eligible=bool(mask),panels=panels)


def publish(path,record):
    # x-mode reserves the destination; the directory is unique to this schedule execution.
    with path.open("x",encoding="utf-8") as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--schedule",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--phase",choices=["exploratory","confirmatory"],required=True)
    ap.add_argument("--max-seconds",type=float,required=True)
    args = ap.parse_args()
    if not 0<args.max_seconds<=7*3600:
        ap.error("max-seconds must be positive and within 7 h")
    start = perf_counter()
    with args.schedule.open(encoding="utf-8-sig",newline="") as f:
        jobs=[(r["method"],int(r["seed"])) for r in csv.DictReader(f)]
    if not jobs or len({s for _,s in jobs})!=len(jobs):
        ap.error("schedule requires distinct per-arm, per-replicate seeds")
    for name,seed in jobs:
        if name not in ARMS+BASELINES: ap.error(f"unknown arm {name}")
        if args.phase=="confirmatory" and not 50000<=seed<=99999: ap.error("seed outside unallocated pool")
        make_rng(seed,tier=args.phase)
    args.output.mkdir(parents=True,exist_ok=False)
    t=perf_counter()
    pde = GridReference(PDE)
    cfg = json.loads(CALIBRATION.read_text(encoding="utf8"))
    preprocessing=perf_counter()-t
    module_file = Path(imported_base.__file__).resolve()
    if not module_file.is_relative_to(SOURCE):
        raise RuntimeError(f"Unexpected imported Model 2 implementation {module_file}")
    hashes = {k:file_hash(v) for k,v in dict(pde=PDE,calibration=CALIBRATION,
              schedule=args.schedule,runner=Path(__file__),adapter_module=module_file).items()}
    publish(args.output/"metadata.json",dict(phase=args.phase,started_utc=utc(),
            parameter_D=D,parameter_delta=DELTA,dt=DT,x0=X0,levels=cfg["lvls_q"],
            estimated_shared_pde_load_and_object_setup_s=preprocessing,hashes=hashes,
            python=sys.version,platform=platform.platform(),numpy=np.__version__,
            loaded_base_module=str(module_file.relative_to(SOURCE)),
            omp_threads=os.environ.get("OMP_NUM_THREADS"),schedule=[dict(method=m,seed=s) for m,s in jobs],
            per_row_deadline_control="Also use an external process timeout; checks between rows.",
            max_seconds=args.max_seconds))
    failed=0
    for method,seed in jobs:
        if perf_counter()-start>=args.max_seconds:
            publish(args.output/"stop.json",dict(reason="wall limit",next_seed=seed,utc=utc()))
            return 124
        path=args.output/f"{method}_{seed}.json"
        try:
            result=run_row(pde,cfg,method,seed,args.phase)
        except Exception as exc:
            result=dict(status="failed",method=method,seed=seed,error=str(exc),trace=traceback.format_exc())
            failed+=1
        publish(path,result)
        print(method,seed,result["status"],flush=True)
    return int(bool(failed))


if __name__=="__main__":
    raise SystemExit(main())
