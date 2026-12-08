"""Post-process original Kaggle outputs, without model calls. All meters are hypothetical."""
import argparse,csv,json,unicodedata
from pathlib import Path
import numpy as np
from runner import data_for, XNLI, XQUAD


def units(text, meter):
    text=unicodedata.normalize('NFC',text)
    return len(text) if meter=='codepoints' else len(text.encode('utf-8'))


def low_budget(c,y,b):
    c=np.asarray(c);y=np.asarray(y);n=len(c)
    if n<2 or b>=np.sort(c)[:2].sum(): raise ValueError('requires at most one affordable task')
    p=float(np.sum(y*(c<=b))/n)
    return p/n,1-p


def replay(c,y,budgets,orders):
    """c,y: aligned languages x items. Same order in every language and meter."""
    u=np.zeros((len(c),len(budgets)));z=u.copy();spent=u.copy();coverage=u.copy()
    for l in range(len(c)):
        for order in orders:
            costs=np.r_[0,np.cumsum(c[l,order])]; ys=np.r_[0,np.cumsum(y[l,order])]
            k=np.searchsorted(costs,budgets,side='right')-1
            u[l]+=ys[k];z[l]+=(ys[k]==0);spent[l]+=costs[k];coverage[l]+=k
    r=len(orders);n=c.shape[1]
    return {'utility':(u/(r*n)).tolist(),'expected_successes':(u/r).tolist(),'zero_success_risk':(z/r).tolist(),'expected_spend':(spent/r).tolist(),'coverage':(coverage/(r*n)).tolist(),'worst_utility':(u/(r*n)).min(0).tolist(),'mean_utility':(u/(r*n)).mean(0).tolist()}


def build(rows,prompts,langs):
    by={}
    for r in rows:
        k=(r['split'],r['language'],r['item_id'])
        if k in by: raise ValueError(f'duplicate raw row {k}')
        if k not in prompts: raise ValueError(f'unknown task key {k}')
        by[k]=r
    if set(by)!=set(prompts): raise ValueError('incomplete or inconsistent raw ledger')
    out={}
    for split in ('calibration','test'):
        ids=sorted({i for s,l,i in prompts if s==split}); data=[]
        for l in langs:
            items=[]
            for i in ids:
                k=(split,l,i);r=by[k];p=prompts[k]; a=r['answer']
                ni,no=int(r['input_tokens']),int(r['output_tokens']); ok,v,t=[int(r[x]) for x in ('correct','valid','truncated')]
                if min(ni,no)<0 or any(x not in (0,1) for x in (ok,v,t)): raise ValueError(f'invalid values {k}')
                items.append([ni+4*no,units(p,'codepoints')+4*units(a,'codepoints'),units(p,'bytes')+4*units(a,'bytes'),1,ok,ok*v*(1-t)])
            data.append(items)
        out[split]=np.array(data,dtype=np.int64)
    return out


def analyze(data,langs,repeats=1000,seed=42):
    ca,te=data['calibration'],data['test'];n=te.shape[1]
    if ca.shape[1]!=n: raise ValueError('protocol requires equal split sizes')
    base=ca[:,:,0].mean(); common_full=base*n
    budgets=np.unique(np.maximum(1,np.rint(common_full*np.array([.005,.01,.025,.05,.1,.25,.5,1.0])).astype(int)))
    rng=np.random.default_rng(seed);orders=np.array([rng.permutation(n) for _ in range(repeats)])
    results={}
    for j,name in enumerate(('token','codepoints','bytes','constant_task')):
        scale=base/ca[:,:,j].mean();c=np.maximum(1,np.rint(te[:,:,j]*scale)).astype(int);cc=np.maximum(1,np.rint(ca[:,:,j]*scale)).astype(int)
        m={'calibration_scale':float(scale),'calibration_mean_credits':float(cc.mean()),'calibration_relative_mean_mismatch':float(cc.mean()/base-1),'test_mean_cost_by_language':c.mean(1).tolist()}
        for k,predicate in [(4,'correct'),(5,'valid_correct_nontruncated')]:
            y=te[:,:,k];r=replay(c,y,budgets,orders);r['full_workload_success_rate']=y.mean(1).tolist();r['cost_per_success']=[float(x/s) if s else None for x,s in zip(c.sum(1),y.sum(1))];m[predicate]=r
        results[name]=m
    return {'status':'offline replay, not invoices','languages':langs,'test_items_per_language':n,'repeats':repeats,'seed':seed,'budgets_credits':budgets.tolist(),'reference_calibration_mean_task_cost':float(base),'meters':results}


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path,help='extracted Kaggle results directory (contains source/ and run directories)');p.add_argument('--repeats',type=int,default=1000);p.add_argument('--out',type=Path,default=Path('meter_results'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    for path in sorted(a.root.glob('*/meta.json')):
        m=json.loads(path.read_text());task=m['task']
        if not m['complete'] or m['rows']!=m['expected'] or m['n']<200:
            print('Skipping partial or pilot:',path.parent.name);continue
        tasks,hashes=data_for(task,a.root,m['n'],m['seed'])
        if hashes!=m['hashes']:raise ValueError(f'Source hash mismatch: {path}')
        prompts={(r['split'],r['language'],r['item_id']):r['prompt'] for r in tasks}
        with (path.parent/'raw.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
        langs=XNLI if task=='xnli' else XQUAD
        result=analyze(build(rows,prompts,langs),langs,a.repeats);result['run_metadata']=m
        dest=a.out/(path.parent.name+'.json');dest.write_text(json.dumps(result,indent=2,allow_nan=False));print(dest)
if __name__=='__main__':main()
