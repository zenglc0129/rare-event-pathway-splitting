import time
START = time.perf_counter()
from common import HERE, SELF, digest, peak, read_csv, stamp, verify_seal, write_json
import argparse
import csv
import math
import os
import platform
import sys
import traceback
from importlib.metadata import version
import numpy as np
from numba import njit, types, typeof

@njit(fastmath=False)
def direct_ensemble(launches, launch_x, section, sigma, rng_x, rng_y):
    upper = positive = steps = 0
    for _ in range(launches):
        x, y = launch_x, 0.
        labelled = False
        plus = False
        while 0. < x < 1.:
            x += sigma*rng_x.standard_normal()
            y += sigma*rng_y.standard_normal()
            steps += 1
            if not labelled and x >= section:
                labelled = True
                plus = y > 0.
        if x >= 1.:
            if not labelled:
                raise RuntimeError('upper absorption without crossing the interior section')
            upper += 1
            positive += int(plus)
    return upper, positive, steps

def main():
    args = argparse.ArgumentParser()
    args.add_argument('--output', default='run')
    dest = (HERE/args.parse_args().output).resolve()
    if dest.parent != HERE:
        raise ValueError('choose a fresh child directory in experiments/t10')
    config = verify_seal()
    schedule = read_csv(HERE/'schedule.csv')
    dest.mkdir(exist_ok=False)
    utc = stamp()
    rngtype = typeof(np.random.Generator(np.random.PCG64(1909)))
    compile_start = time.perf_counter()
    direct_ensemble.compile((types.int64, types.float64, types.float64, types.float64, rngtype, rngtype))
    compile_seconds = time.perf_counter()-compile_start
    sigma = math.sqrt(config['dt'])
    entries = ['n','rep','seed','launches','upper','upper_positive','work','seconds','p_hat','w_hat',
               'j_hat','status','error','peak_worker_bytes']
    partial = dest/'direct_rows.partial'
    status_counts = {'ok':0, 'undefined_W':0, 'failed':0}
    work_start = time.perf_counter()
    with partial.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=entries)
        w.writeheader()
        for case in schedule:
            row = dict(case)
            m = int(row['launches'])
            tick = time.perf_counter()
            try:
                rng_x, rng_y = [np.random.Generator(np.random.PCG64(s)) for s in
                                np.random.SeedSequence(int(case['seed'])).spawn(2)]
                hits, pos, steps = direct_ensemble(m, config['p'], config['c'], sigma, rng_x, rng_y)
                row.update(upper=hits,upper_positive=pos,work=steps,p_hat=hits/m,
                           w_hat=pos/hits if hits else math.nan,j_hat=pos/m,
                           status='ok' if hits else 'undefined_W',error='')
            except Exception:
                row.update(status='failed',error=traceback.format_exc())
            row.update(seconds=time.perf_counter()-tick, peak_worker_bytes=peak())
            w.writerow(row)
            status_counts[row['status']] += 1
        f.flush()
        os.fsync(f.fileno())
    partial.rename(dest/'direct_rows.csv')
    write_json(dest/'run_receipt.json',dict(start_utc=utc,end_utc=stamp(),python=sys.executable,
               platform=platform.platform(),versions={k:version(k) for k in ('numpy','numba','psutil')},
               affinity=SELF.cpu_affinity(),peak_rss_bytes=peak(),windows_commit_limit_bytes=900*1024**2,
               precompile_preparation_s=compile_start-START,compile_s=compile_seconds,
               loop_and_persistence_s=time.perf_counter()-work_start,script_elapsed_s=time.perf_counter()-START,
               counts=status_counts,rows=sum(status_counts.values()),seal_sha256=digest(HERE/'seal.json'),
               rows_sha256=digest(dest/'direct_rows.csv')))
    print(status_counts, f'{time.perf_counter()-START:.3f} s', peak(), flush=True)

if __name__=='__main__':
    main()
