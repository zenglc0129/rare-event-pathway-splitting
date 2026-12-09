"""Close the Q15 stage when checks, immutable hashes and the clean replay all pass."""
import csv,hashlib,json
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
D=ROOT/'Q15_checks'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    frozen=json.loads((ROOT/'Q09_frozen.json').read_text())
    assert all(sha(ROOT/f)==v for f,v in frozen['science_files'].items())
    q=json.loads((D/'checks.json').read_text());portable=json.loads((D/'portable.json').read_text())
    assert q['budget_rows']==16 and q['single_integer_rows']==2 and q['physical_rows']==6144
    assert portable['archived_and_replayed_ensembles']==6144 and portable['new_statistical_replicates']==0
    steps={k:json.loads((D/'logs'/(k+'.json')).read_text()) for k in ('Q15_audit','Q15_portable')}
    assert all(x['returncode']==0 for x in steps.values())
    now=datetime.now(timezone.utc)
    with (D/'stage_ledger.csv').open(encoding='utf-8') as handle:
        events=list(csv.DictReader(handle))
    assert len(events)==1 and events[0]['event']=='start'
    with (D/'stage_ledger.csv').open('a',newline='',encoding='utf-8') as handle:
        csv.writer(handle).writerow(('Q15','end',now.isoformat(),'PASS independent reference, bounds, costs, same-seed portable replay'))
    files=[ROOT/'Q15_audit.py',ROOT/'Q15_portable.py',ROOT/'Q15_finish.py',ROOT/'Q15_report.md',
           *D.glob('*.csv'),D/'checks.json',D/'portable.json',*sorted((D/'logs').glob('*'))]
    record=dict(task='Q15',status='PASS',start=events[0]['utc'],end=now.isoformat(),
       wall_seconds=(now-datetime.fromisoformat(events[0]['utc'])).total_seconds(),
       corrections=0,previous_frozen_sha256=sha(ROOT/'Q09_frozen.json'),unchanged_Q09_inputs=len(frozen['science_files']),
       independent_budget_rows=16,integer_singletons=2,integer_brackets=14,portable_runs=6144,new_samples=0,
       hashes={f.relative_to(ROOT).as_posix():sha(f) for f in files})
    with (D/'final_receipt.json').open('x',encoding='utf-8') as out:json.dump(record,out,indent=2)
    print(record['end'],record['wall_seconds'],sha(D/'final_receipt.json'))
if __name__=='__main__':main()
