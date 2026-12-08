"""Exploratory Arabic instruction localization; not a real translation pipeline."""
from pathlib import Path
import csv,json,numpy as np
from full_audit import orders,replay,budget_from,dump,FRACTIONS

def read(path):
    with path.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def analyze(root,arabic_root,out,repeats=500):
    root=Path(root);arabic_root=Path(arabic_root);res=[]
    for p in sorted(arabic_root.glob('*/meta.json')):
        q=root/p.parent.name/'meta.json';a=json.loads(p.read_text())
        if not q.exists() or not a['complete'] or a['n']<200:continue
        b=json.loads(q.read_text())
        if not b['complete']:continue
        for k in ('model','revision','task','n','seed','hashes','dtype','template_date','max_new_tokens','template_sha256'):
            if a.get(k)!=b.get(k):raise ValueError('Native comparison protocol mismatch: '+k)
        source=read(q.parent/'raw.csv');native=read(p.parent/'raw.csv');rows={}
        variants=[('arabic_content_english_wrapper',[r for r in source if r['language']=='ar']),('arabic_content_arabic_wrapper',native)]
        # XNLI only: aligned English input + invariant ABC label, translation unavailable and not costed.
        if a['task']=='xnli':variants.append(('aligned_english_input_oracle_no_translation_cost',[r for r in source if r['language']=='en']))
        for name,v in variants:
            rows[name]={}
            for split in ('calibration','test'):
                z=sorted([r for r in v if r['split']==split],key=lambda r:r['item_id']);ids=[r['item_id'] for r in z];x=np.array([[int(r['input_tokens'])+4*int(r['output_tokens']),int(r['correct']),int(r['correct'])*int(r['valid'])*(1-int(r['truncated']))] for r in z]);rows[name][split]=(ids,x)
        first=variants[0][0];b0=rows[first]['calibration'][1][:,0];budgets=np.unique([budget_from(b0[None,:],f) for f in FRACTIONS]);n=a['n'];o=orders(n,repeats,42);report={}
        for name,_ in variants:
            if any(rows[name][s][0]!=rows[first][s][0] for s in ('calibration','test')):raise ValueError('Unaligned native comparison')
            x=rows[name]['test'][1];report[name]={'accuracy':float(x[:,1].mean()),'mean_cost':float(x[:,0].mean()),'curves':{k:{j:v.tolist() for j,v in replay(x[:,0][None,:],x[:,i][None,:],budgets,o).items()} for k,i in [('correct',1),('delivery_proxy',2)]}}
        res.append(dict(model=a['model'],task=a['task'],budgets=budgets.tolist(),variants=report,warning='Arabic localization is exploratory; aligned English input is an oracle counterfactual, not actual machine translation; no claims about behavior.'))
    dump(Path(out),res);return res
