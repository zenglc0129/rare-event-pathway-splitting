from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
for k in ('OMP_NUM_THREADS','NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import psutil
proc=psutil.Process()
proc.cpu_affinity([proc.cpu_affinity()[0]])

def now():return datetime.now(timezone.utc).isoformat()
def package(arg=None):
    p=Path(arg).resolve() if arg else HERE.parent/'reproducibility/package'
    if not p.is_dir(): raise ValueError('Supply --package pointing to the distributed frozen study.')
    return p
def write(path,rows):
    with path.open('x',encoding='utf-8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def save(path,obj):
    with path.open('x',encoding='utf-8') as fp:json.dump(obj,fp,indent=2,allow_nan=False)
def sha(path):
    with path.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def event(dst,task,action,status,stamp=None):
    p=dst/'stage_ledger.csv'
    with p.open('a',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        if f.tell()==0:w.writerow(('task','event','utc','status'))
        w.writerow((task,action,stamp or now(),status))
def cache(dst):
    for k,name in [('NUMBA_CACHE_DIR','numba'),('MPLCONFIGDIR','mpl'),('TEMP','tmp'),('TMP','tmp')]:
        p=dst/'.cache'/name;p.mkdir(parents=True,exist_ok=True);os.environ[k]=str(p)
def unpack_sampler(pkg,dst):
    import shutil
    source=pkg/'work/diffusion.py'; copy=dst/'.cache/sampler/diffusion.py'
    copy.parent.mkdir(parents=True,exist_ok=True)
    if not copy.exists():shutil.copyfile(source,copy)
    assert sha(source)==sha(copy)
    sys.path.insert(0,str(copy.parent))
    from diffusion import simulate
    return simulate
def args(doc):
    p=argparse.ArgumentParser(description=doc)
    p.add_argument('--package',type=Path)
    p.add_argument('--output',type=Path,default=HERE)
    return p.parse_args()
def check_clock(dst,task):
    start=next(r['utc'] for r in read(dst/'stage_ledger.csv') if r['task']==task and r['event']=='start')
    seconds=(datetime.now(timezone.utc)-datetime.fromisoformat(start)).total_seconds()
    if seconds>=12*3600 or psutil.virtual_memory().available<1024**3 or proc.memory_info().rss>1.5*1024**3:
        raise RuntimeError('Resource or twelve-hour task gate')
def verify_seal(dst,pkg):
    d=json.loads((dst/'preregistration_sha256.json').read_text())
    for name,h in d['inputs'].items():assert sha(dst/name)==h,name
    for name,h in d['sources'].items():assert sha(HERE/name)==h,name
    assert sha(pkg/'work/diffusion.py')==d['sampler_sha256']
