"""Small paper-ready CSV summaries, keeping each model/task separate."""
from pathlib import Path
import json,csv

def write(path,rows):
    if not rows:return
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summarize(out):
    out=Path(out);pol=[];marg=[];met=[]
    for p in sorted(out.glob('*.json')):
        d=json.loads(p.read_text())
        if not isinstance(d,dict) or 'policy_comparisons' not in d:continue
        model=d['meta']['model'];task=d['meta']['task'];langs=d['languages']
        for r in d['marginals']:marg.append(dict(model=model,task=task,**r))
        for b in d['policy_comparisons']:
            for policy,r in b['policies'].items():
                t=r['test'];pol.append(dict(model=model,task=task,fraction=b['fraction'],budget_per_group=b['b'],policy=policy,worst=t['worst'],mean=t['mean'],worst_languages=';'.join(langs[j] for j in t['worst_indices']),delta_worst=r['delta_worst'],delta_mean=r['delta_mean'],heldout_harmed_groups=r['heldout_harmed_groups'],reserved=t['reserved'],expected_spend=t['weighted_total_expected_spend'],calibration_price_of_fairness=r['calibration_price_of_fairness']))
        for meter,r in d['meters']['meters'].items():
            for pred in ('correct','valid_correct_nontruncated'):
                x=r[pred]
                for i,lang in enumerate(langs):
                    for j,b in enumerate(d['meters']['budgets_credits']):met.append(dict(model=model,task=task,meter=meter,predicate=pred,language=lang,budget=b,utility=x['utility'][i][j],zero_success_risk=x['zero_success_risk'][i][j],expected_spend=x['expected_spend'][i][j],coverage=x['coverage'][i][j]))
    write(out/'policy_summary.csv',pol);write(out/'marginal_summary.csv',marg);write(out/'meter_curves.csv',met)
    print('Summary rows',len(pol),len(marg),len(met))
