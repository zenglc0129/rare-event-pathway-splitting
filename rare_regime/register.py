from shared import *
def main():
    a=args(__doc__);d=a.output.resolve();p=package(a.package)
    sources=('shared.py','bounded.py','prepare.py','reference.py','register.py','run_formal.py','analyze.py','rare_regime_protocol.md')
    inputs=('seed_registry.csv','resources_and_seeds.json','design.json','reference_profiles.csv',
            'reference_checks.csv','budget_table.csv','predictions.csv','pilot.csv')
    save(d/'preregistration_sha256.json',dict(frozen_utc=now(),inputs={n:sha(d/n) for n in inputs},
        sources={n:sha(HERE/n) for n in sources},sampler_sha256=sha(p/'work/diffusion.py')))
    verify_seal(d,p);event(d,'Q03','end','PASS registration and independent reference')
    print(sha(d/'preregistration_sha256.json'))
if __name__=='__main__':main()
