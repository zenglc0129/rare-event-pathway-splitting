"""Q03: check archived seeds, preselect independent ensembles, compute references and time a bounded pilot."""
from shared import *
import itertools
import time
import shutil
from importlib.metadata import version

def integers(obj,key=''):
    if isinstance(obj,dict):
        for k,v in obj.items():yield from integers(v,k)
    elif isinstance(obj,list):
        for v in obj:yield from integers(v,key)
    elif isinstance(obj,int) and 'seed' in key.lower():yield obj

def main():
    a=args(__doc__); pkg=package(a.package); dst=a.output.resolve();dst.mkdir(parents=True,exist_ok=True);cache(dst)
    if not (dst/'stage_ledger.csv').exists():event(dst,'Q03','start','preparation')
    start=time.perf_counter()
    core=read(pkg/'configs/schedule.csv');direct=read(pkg/'experiments/t10/schedule.csv')
    forbidden=set(range(10000,50000))|set(range(58000,100000))
    legacy=pkg/'inputs_readonly/release'
    reg=json.loads((legacy/'configs/jcp_seed_registry.json').read_text())
    for i,j in reg['optional_8d_reserved_blocks']:forbidden.update(range(i,j+1))
    forbidden.add(reg['bootstrap_seed'])
    forbidden.update(int(r['seed']) for r in core+direct+read(legacy/'configs/e1_e3_schedule.csv'))
    counts={}
    for nm,folder in [('older',pkg/'historical_original/data/raw'),('release',legacy/'data/raw')]:
        ss=set()
        for file in sorted(folder.rglob('*.json')):ss.update(integers(json.loads(file.read_text(encoding='utf-8-sig'))))
        counts[nm]=len(ss);forbidden.update(ss)
    assert len(core)==40448 and len(direct)==540 and all(v==3697 for v in counts.values())
    free=[i for i in range(50000,58000) if i not in forbidden]
    assert len(free)>=6145
    bootstrap=free[-1];params=list(itertools.product((1e-4,1e-6),(.25,.75),(64,256)))
    cells=[dict(p=p,f=f,section='early' if f==.25 else 'late',N=n,c=p**(1-f)) for p,f,n in params]
    plan=[]
    for rep in range(768):
        for idx,row in enumerate(cells):
            seed=free[idx*768+rep]
            plan.append(dict(run_id=f'rare-{seed}',rep=rep,cell_index=idx,seed=seed,**row))
    seeds={r['seed'] for r in plan}
    assert len(seeds)==6144 and not seeds&forbidden and bootstrap not in seeds
    write(dst/'seed_registry.csv',plan)
    env=dict(utc=now(),python=sys.executable,versions={x:version(x) for x in ('numpy','scipy','psutil','numba','llvmlite')},
             cpu=proc.cpu_affinity(),ram=psutil.virtual_memory().total,available=psutil.virtual_memory().available,
             free_disk=shutil.disk_usage(dst).free,available_candidates=len(free),historical_distinct=counts,
             prior_core_sha=sha(pkg/'configs/schedule.csv'),prior_direct_sha=sha(pkg/'experiments/t10/schedule.csv'),
             bootstrap_seed=bootstrap,seed_min=min(seeds),seed_max=max(seeds),no_overlap=True)
    assert env['available']>=2*1024**3 and env['free_disk']>=1024**3
    save(dst/'resources_and_seeds.json',env)
    from reference import construct
    construct(dst)
    sim=unpack_sampler(pkg,dst)
    pr={(float(r['p']),float(r['f'])):float(r['h']) for r in read(dst/'predictions.csv') if float(r['w'])==.03}
    pilot=[]
    # One cold path and three timed independent preliminary replicates per cell. No scientific estimates kept.
    for i,row in enumerate(cells):
        for rep in range(4):
            seed=1600+i*4+rep;p=row['p'];f=row['f'];t=time.perf_counter()
            out=sim('level',row['N'],p,row['c'],pr[p,f],0.,seed)
            pilot.append({**row,'exploratory_seed':seed,'rep':rep,'seconds':time.perf_counter()-t,'kills':out[2],
                          'draws':out[3],'rss_peak':proc.memory_info().peak_wset})
    write(dst/'pilot.csv',pilot)
    import statistics as st
    estimate=sum(768*st.median(r['seconds'] for r in pilot if r['p']==p and r['f']==f and r['N']==n and r['rep']>0)
                 for p,f,n in params)
    design=dict(nominal_physical_runs=6144,expected_seconds=estimate,full_pilot_gate=estimate<3600,
                selected='full' if estimate<3600 else 'fallback',bootstrap_seed=bootstrap,bootstrap_draws=20000,
                peak_rss=proc.memory_info().peak_wset,elapsed_s=time.perf_counter()-start,created=now())
    save(dst/'design.json',design)
    print(json.dumps(design),flush=True)
if __name__=='__main__':main()
