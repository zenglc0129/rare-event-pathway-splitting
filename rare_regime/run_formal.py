from shared import *
import math
import time
import traceback

def main():
    a=args(__doc__);pkg=package(a.package);d=a.output.resolve();cache(d);verify_seal(d,pkg)
    sim=unpack_sampler(pkg,d);conf=json.loads((d/'design.json').read_text())
    pr={(float(r['p']),r['section']):float(r['h']) for r in read(d/'predictions.csv') if float(r['w'])==.03}
    plan=read(d/'seed_registry.csv')
    if conf['selected']=='fallback':plan=[r for r in plan if float(r['p'])==1e-4 and int(r['N'])==256]
    path=d/'raw_runs.csv'
    if path.exists():raise FileExistsError(path)
    cols=list(plan[0])+['h_rare','p_hat','w_sign','j_sign','w_rare','j_rare','kills','harmonic_draws',
            'zero_denominator','miss_sign','miss_rare','wall_s','peak_rss_bytes','status','error']
    tmp=d/'raw_runs.partial.csv'
    prev=read(tmp) if tmp.exists() else []
    assert all(all(old[c]==new[c] for c in new) for old,new in zip(prev,plan))
    started=now();tick=time.perf_counter()
    with tmp.open('a',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=cols)
        if not prev:writer.writeheader()
        for i,row in enumerate(plan[len(prev):],len(prev)):
            if i%64==0:check_clock(d,'Q04');f.flush()
            out=dict(row);t=time.perf_counter();p=float(row['p']);c=float(row['c']);n=int(row['N']);h=pr[p,row['section']]
            try:
                P,ws,k,draws,_,ext,wr,_=sim('level',n,p,c,h,0.,int(row['seed']))
                zero=bool(ext or P==0)
                assert zero or (0<=wr<=ws<=1)
                out.update(h_rare=h,p_hat=P,w_sign=math.nan if zero else ws,w_rare=math.nan if zero else wr,
                    j_sign=0 if zero else P*ws,j_rare=0 if zero else P*wr,kills=k,harmonic_draws=draws,
                    zero_denominator=int(zero),miss_sign=int(zero or ws==0),miss_rare=int(zero or wr==0),
                    status='zero_mass' if zero else 'ok',error='')
            except Exception:out.update(status='failed',error=traceback.format_exc())
            out.update(wall_s=time.perf_counter()-t,peak_rss_bytes=proc.memory_info().peak_wset);writer.writerow(out)
        f.flush();os.fsync(f.fileno())
    tmp.rename(path)
    got=read(path);assert len(got)==len(plan)
    save(d/'simulation_receipt.json',dict(started=started,finished=now(),rows=len(got),resumed=len(prev),
         failed=sum(v['status']=='failed' for v in got),raw_sha256=sha(path),run_elapsed_s=time.perf_counter()-tick,
         peak_rss_bytes=proc.memory_info().peak_wset,seal_sha256=sha(d/'preregistration_sha256.json')))
    event(d,'Q04','end','registered raw samples committed, failures retained')
    print(len(got),sha(path))
if __name__=='__main__':main()
