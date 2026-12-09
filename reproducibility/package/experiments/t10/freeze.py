from common import HERE, ROOT, SIZES, digest, peak, read_csv, stamp, write_csv, write_json
import math
import time
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve
from scipy.special import ndtr

def fredholm(p, dt, panels):
    tick = time.perf_counter()
    z, a = leggauss(8)
    x = ((np.arange(panels)[:, None] + (z+1)/2)/panels).ravel()
    w = np.tile(a/(2*panels), panels)
    def kernel(u):
        d = (np.atleast_1d(u)[:, None] - x)/math.sqrt(dt)
        return w*np.exp(-0.5*d*d)/math.sqrt(2*math.pi*dt)
    k = kernel(x)
    rhs = np.column_stack([np.ones_like(x), ndtr((x-1)/math.sqrt(dt))])
    v = solve(np.eye(len(x))-k, rhs)
    t, h = np.array([1., ndtr((p-1)/math.sqrt(dt))]) + (kernel(p)@v)[0]
    residuals = np.abs(v-k@v-rhs).max(axis=0)
    return dict(panels=panels, nodes=len(x), expected_steps=t, p_grid=h,
                steps_residual=residuals[0], probability_residual=residuals[1],
                seconds=time.perf_counter()-tick)

def main():
    if (HERE/'seal.json').exists():
        raise FileExistsError('frozen configuration exists')
    p, dt = .125, .001
    refs = [fredholm(p, dt, m) for m in (8,16,32,64)]
    ref = refs[-1]
    if abs(ref['expected_steps']-refs[-2]['expected_steps']) > 1e-7 or abs(ref['p_grid']-refs[-2]['p_grid']) > 1e-11:
        raise RuntimeError('reference mesh convergence')
    core_prob = next(float(r['p_grid']) for r in read_csv(ROOT/'analysis/discrete_reference.csv')
                     if float(r['dt'])==dt and float(r['p'])==p and int(r['nodes'])==512)
    if abs(core_prob-ref['p_grid']) > 1e-10:
        raise RuntimeError('reference disagreement')
    cells = {int(r['n']):r for r in read_csv(ROOT/'analysis/T11_tables/cells.csv')
             if r['layer']=='grid' and float(r['dt'])==dt and float(r['p'])==p and r['section']=='early'}
    assert set(cells)==set(SIZES)
    budgets = {}
    schedule = []
    for i,n in enumerate(SIZES):
        mean = float(cells[n]['work_mean'])
        count = math.floor(mean/ref['expected_steps']+0.5)
        budgets[n] = dict(ams_ensembles=int(cells[n]['planned']), ams_mean_steps=mean, launches=count,
                          expected_direct_steps=count*ref['expected_steps'])
        for j in range(180):
            schedule.append(dict(n=n, rep=j, seed=98448+180*i+j, launches=count))
    prior_seeds = {int(r['seed']) for r in read_csv(ROOT/'configs/schedule.csv')}
    seeds = {r['seed'] for r in schedule}
    assert len(seeds)==540 and min(seeds)>=98448 and max(seeds)<=98999 and not prior_seeds.intersection(seeds)
    write_csv(HERE/'fredholm.csv', refs)
    write_csv(HERE/'schedule.csv', schedule)
    write_json(HERE/'design.json',dict(p=p,dt=dt,c=p**.75,targets=dict(P=ref['p_grid'],W=.5,J=ref['p_grid']/2),
               expected_steps=ref['expected_steps'],core_probability_512=core_prob,budgets=budgets,
               ensembles_per_direct_cell=180,direct_seed_range=[min(seeds),max(seeds)],bootstrap_replicates=20000,
               bootstrap_seed=98999,bootstrap_stream_order=['AMS16','DMC16','AMS64','DMC64','AMS256','DMC256']))
    artifacts = ('common.py','freeze.py','simulate.py','analyze.py','protocol.md','design.json','schedule.csv','fredholm.csv')
    dependencies = ('configs/schedule.csv','analysis/T11_tables/cells.csv','analysis/T11_tables/receipt.json',
                    'analysis/discrete_reference.csv')
    write_json(HERE/'seal.json',dict(frozen_utc=stamp(),local_sha256={k:digest(HERE/k) for k in artifacts},
                        core_sha256={k:digest(ROOT/k) for k in dependencies},peak_rss_bytes=peak()))
    print(budgets, 'expected steps', ref['expected_steps'])

if __name__=='__main__':
    main()
