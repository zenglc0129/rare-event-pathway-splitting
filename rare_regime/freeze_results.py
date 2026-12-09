from shared import *
import math
def main():
    a=args(__doc__);pkg=package(a.package);d=a.output.resolve();verify_seal(d,pkg)
    r=read(d/'raw_runs.csv');su=read(d/'summary.csv');bl=read(d/'budget_table.csv');wo=read(d/'work_ledger.csv')
    sim=json.loads((d/'simulation_receipt.json').read_text())
    assert sim['raw_sha256']==sha(d/'raw_runs.csv') and len(wo)*768==len(r)
    assert len(su)==len(wo)*6
    ratios=[]
    for x in su:
        if x['quantity']=='P':continue
        ratios.append({k:x[k] for k in ('p','f','section','w','N','quantity','relative_variance','rv_lo','rv_hi',
                             'predicted_rv','predicted_rv_lo','predicted_rv_hi','ratio','ratio_lo','ratio_hi','miss_rate')})
    write(d/'figure_variance.csv',ratios)
    budgets=[]
    for x in bl:
        n=int(x['N_p'])
        budgets.append({**{k:x[k] for k in ('p','f','section','w','epsilon','N_p','N_w_central','N_w_lower','N_w_upper')},
                        **{'ratio_'+k:float(x[col])/n for k,col in [('central','N_w_central'),('lo','N_w_lower'),('hi','N_w_upper')]}})
    write(d/'figure_budget.csv',budgets)
    figs=('reference_profiles.csv','predictions.csv','budget_table.csv','summary.csv','work_ledger.csv','figure_variance.csv','figure_budget.csv')
    names=(*figs,'raw_runs.csv','seed_registry.csv','simulation_receipt.json','reference_checks.csv','preregistration_sha256.json')
    save(d/'Q09_frozen.json',dict(time=now(),physical_ensembles=len(r),labelled_cell_count=len(wo)*2,
         missing_fraction=sum(not x['w_rare'] or not math.isfinite(float(x['w_rare'])) for x in r),
         failed=sim['failed'],science_files={n:sha(d/n) for n in names},figure_tables=figs))
    event(d,'Q09','end','PASS fixed sample, summary and plot arrays frozen')
    print('registered files frozen:',len(names))
if __name__=='__main__':main()
