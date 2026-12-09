"""Relocate the exact frozen physical replay and reproduce it without an external package override."""
import argparse,csv,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
BASE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);output=ap.parse_args().output
    root=output/'relocated';code=root/'rare_regime';d=root/'separate writable results';pkg=root/'reproducibility/package'
    code.mkdir(parents=True,exist_ok=False);d.mkdir();(pkg/'work').mkdir(parents=True)
    sealed=json.loads((BASE/'preregistration_sha256.json').read_text())
    for name,h in sealed['sources'].items():
        assert sha(BASE/name)==h;shutil.copyfile(BASE/name,code/name)
    shutil.copyfile(BASE/'freeze_results.py',code/'freeze_results.py')
    for name,h in sealed['inputs'].items():
        assert sha(BASE/name)==h;shutil.copyfile(BASE/name,d/name)
    shutil.copyfile(BASE/'preregistration_sha256.json',d/'preregistration_sha256.json')
    bundle=BASE.parent/'reproducibility/package'
    for source in ('requirements.txt','work/diffusion.py'):shutil.copyfile(bundle/source,pkg/source)
    assert sha(pkg/'work/diffusion.py')==sealed['sampler_sha256']
    times=[]
    for stage,name in [('Q04','run_formal'),('Q09','analyze'),('Q09','freeze_results')]:
        args=[sys.executable,'-B',str(code/'bounded.py'),str(d),stage,str(code/(name+'.py')),'--output',str(d)]
        # All artifact paths use the relocated layout even with an unrelated cwd and a space in the output path.
        t=time.perf_counter();s=subprocess.run(args,cwd=root,capture_output=True,text=True,timeout=500,check=False)
        times.append(dict(stage=stage,script=name,seconds=time.perf_counter()-t,returncode=s.returncode,stdout=s.stdout,stderr=s.stderr))
        if s.returncode:raise RuntimeError(times[-1])
    a=read(BASE/'raw_runs.csv');b=read(d/'raw_runs.csv');assert len(a)==len(b)==6144
    hardware={'wall_s','peak_rss_bytes'}
    for aa,bb in zip(a,b,strict=True):
        assert aa.keys()==bb.keys()
        assert all(aa[k]==bb[k] for k in aa if k not in hardware),aa['run_id']
    tables={}
    for n in ('summary.csv','figure_variance.csv','figure_budget.csv'):
        assert sha(BASE/n)==sha(d/n),n
        tables[n]=sha(d/n)
    aw=read(BASE/'work_ledger.csv');bw=read(d/'work_ledger.csv')
    for aa,bb in zip(aw,bw,strict=True):
        assert all(aa[k]==bb[k] for k in aa if 'wall_s' not in k and k!='peak_rss_bytes')
    print(json.dumps(dict(frozen_runs_replayed=6144,new_statistical_replicates=0,nonhardware_fields=len(a[0])-len(hardware),
                     all_scientific_rows_identical=True,work_rows=len(aw),scientific_table_sha256=tables)))
    (output/'portable.json').write_text(json.dumps(dict(source=BASE.name,relocated_root=str(root),
        archived_and_replayed_ensembles=len(a),new_statistical_replicates=0,nonhardware_fields=len(a[0])-len(hardware),
        compared_work_rows=len(aw),scientific_table_sha256=tables,default_relative_package_used=True,
        new_empty_compiler_cache=True,shared_pinned_python=sys.executable,executions=times),indent=2))
if __name__=='__main__':main()
