"""Run a single stage operation with an absolute wall-clock deadline and RSS monitoring."""
import subprocess
import time
from shared import *
def main():
    if len(sys.argv)<5:raise SystemExit('bounded.py OUTPUT TASK PROGRAM [ARGS]')
    dst=Path(sys.argv[1]).resolve();task=sys.argv[2];script=Path(sys.argv[3]).resolve();cmd=[sys.executable,'-B',str(script),*sys.argv[4:]]
    dst.mkdir(parents=True,exist_ok=True);(dst/'logs').mkdir(exist_ok=True)
    name=script.stem
    log=dst/'logs'/(name+'.log');receipt=dst/'logs'/(name+'.json')
    if log.exists():log=dst/'logs'/(name+'_retry.log');receipt=dst/'logs'/(name+'_retry.json')
    times=[r for r in read(dst/'stage_ledger.csv') if r['task']==task and r['event']=='start'] if (dst/'stage_ledger.csv').exists() else []
    if not times:event(dst,task,'start','bounded process entry');times=[{'utc':now()}]
    ts=datetime.fromisoformat(times[0]['utc']).timestamp();start=now();peak=0;min_free=psutil.virtual_memory().available;why=''
    with log.open('x') as f:
        child=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=HERE,env=os.environ.copy())
        p=psutil.Process(child.pid)
        while child.poll() is None:
            try:use=sum(c.memory_info().rss for c in [p,*p.children(recursive=True)])
            except psutil.NoSuchProcess:use=0
            peak=max(peak,use);min_free=min(min_free,psutil.virtual_memory().available)
            if time.time()-ts>=12*3600 or use>1.5*1024**3 or min_free<1024**3:
                why='time or memory stop'
                for c in p.children(recursive=True):c.kill()
                child.kill();break
            time.sleep(.12)
        rc=child.wait()
    save(receipt,dict(task=task,start=start,end=now(),returncode=rc,command=cmd,cwd=str(HERE),peak_tree_rss=peak,
                     minimum_host_available=min_free,reason=why,log=log.name))
    print(task,name,rc,peak,flush=True);sys.exit(rc)
if __name__=='__main__':main()
