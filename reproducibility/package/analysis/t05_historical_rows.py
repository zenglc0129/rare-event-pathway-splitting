"""Replay the real, historical noise-buffer entry point and reaggregate its saved ensembles."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    release = root/'inputs_readonly/release'
    original = root / 'historical_original'
    variant = sys.argv[1]
    source = (original if variant == 'original' else release) / 'src'
    sys.path.insert(0, str(source))
    from erebus.algorithms import Model2Adapter
    from erebus.algorithms import base
    assert Path(base.__file__).resolve().is_relative_to(source.resolve())
    driver = original/'experiments/day3_model2_comparison.py'
    func = runpy.run_path(str(driver))['_load_pde_proxy']
    data = release/'data'
    with np.load(data/'processed/model2_reference_pde.npz', allow_pickle=False) as z:
        pde = func(z,.06,.20)

    def new():
        return Model2Adapter(x0=(-.55,-.20),D=.06,delta=.20,dt=.0005,
                             score_type='exact_committor',pde_sol=pde)

    def step(adapter, seed):
        state, _, count, force = adapter.advance_walkers(adapter.init_walkers(1),
                    np.random.default_rng(seed),1.,1)
        assert count == force == 1
        return state['coords'][0].tolist()

    shared = new()
    a = step(shared,1861); b = step(shared,1862)
    single = step(new(),1862); single2 = step(new(),1862)
    assert single == single2
    assert (single != b) == (variant == 'original')
    out = dict(variant=variant,source=str(base.__file__),source_sha256=sha(Path(base.__file__)),
               driver_sha256=sha(driver),jit_disabled=os.environ.get('NUMBA_DISABLE_JIT'),
               seed_ids=[1861,1862],predecessor=a,after_predecessor=b,fresh=single,
               fresh_duplicate=single2,force_evaluations=4,rows={})
    for method in ['AMS_q','IOWS_q','AMS_qtilde','IOWS_qtilde']:
        path = data/f'raw/day3_model2/S1_D0p060_d0p200_{method}.json'
        rows = json.loads(path.read_text()); assert len(rows) == 80
        assert len({r['seed'] for r in rows}) == 80
        p,w,j,work = (np.array([r[c] for r in rows]) for c in
                            ('p_hat','w_plus_hat','p_plus_hat','total_force_evals'))
        assert np.allclose(j,p*w,rtol=1e-13,atol=1e-16)
        out['rows'][method] = dict(file_sha256=sha(path),n=len(rows),miss=int((j==0).sum()),
                     mean_p=float(p.mean()),mean_w=float(w.mean()),mean_j=float(j.mean()),
                     mean_force=float(work.mean()),var_w=float(w.var(ddof=1)))
    assert [v['miss'] for v in out['rows'].values()] == [25,4,19,3]
    print(json.dumps(out,indent=2))


if __name__ == '__main__':
    main()
