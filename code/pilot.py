"""Independent budget-access prototype. No model inference or real data included.
CSV columns: split,language,item_id,cost,correct. Cost must be positive integer
in a common fixed billing unit (e.g. microdollars); correct is binary.
Run separately per model/task and preserve the same item IDs across languages.
"""
import argparse, csv, itertools, json
from pathlib import Path
import numpy as np


def access_curves(cost, correct, budgets, orders):
    """Expected correct tasks completed / number requested; stop at first unaffordable task.
    Replay knows realized costs retrospectively, so this is an offline metric, not a live controller.
    """
    cost, correct = np.asarray(cost), np.asarray(correct)
    out = np.zeros(len(budgets), dtype=float)
    for order in orders:
        cumulative_cost = np.cumsum(cost[order])
        cumulative_success = np.r_[0, np.cumsum(correct[order])]
        k = np.searchsorted(cumulative_cost, budgets, side='right')
        out += cumulative_success[k] / len(cost)
    return out / len(orders)


def allocate(curves, total):
    """Exact discrete max-min allocation for equal-size groups on integer budget grid 0..total.
    Finds minimum expenditure needed for the optimal worst-group utility. Unused funds are retained.
    Does not optimize mean utility as a secondary objective.
    """
    curves = np.asarray(curves)
    if curves.shape[1] != total+1 or np.any(np.diff(curves,axis=1)<-1e-12):
        raise ValueError('Need monotone curves on the full budget grid.')
    targets = np.unique(curves)
    lo, hi = 0, len(targets)-1
    while lo < hi:
        mid = (lo+hi+1)//2
        spend = sum(int(np.searchsorted(c, targets[mid])) for c in curves)
        if spend <= total: lo = mid
        else: hi = mid-1
    a = np.array([np.searchsorted(c, targets[lo]) for c in curves], dtype=int)
    assert a.sum() <= total
    return a, float(targets[lo])


def evaluate(curves, allocation):
    u = np.asarray(curves)[np.arange(len(allocation)), allocation]
    return {'allocation':allocation.tolist(), 'spent_or_reserved':int(sum(allocation)),
            'utility':u.tolist(), 'worst':float(min(u)), 'mean':float(np.mean(u))}


def demo():
    # Both populations have identical mean cost, accuracy and aggregate cost/correct.
    orders = np.array(list(itertools.permutations(range(2))))
    b = np.arange(5)
    curves = np.array([access_curves([1,3],y,b,orders) for y in ([1,0],[0,1])])
    assert np.allclose(curves, [[0,.25,.25,.25,.5],[0,0,0,.25,.5]])
    a, target=allocate(curves,4)
    brute=max(min(curves[0,i],curves[1,j]) for i in range(5) for j in range(5-i))
    assert np.isclose(target,brute)
    # Independent randomized validation of allocator against exhaustive search.
    rng=np.random.default_rng(42)
    for _ in range(100):
        c=np.cumsum(rng.integers(0,3,size=(3,9)),axis=1).astype(float); c-=c[:,[0]]
        aa,t=allocate(c,8)
        v=max(min(c[0,i],c[1,j],c[2,k]) for i in range(9) for j in range(9-i) for k in range(9-i-j))
        assert t==v and sum(aa)<=8
    return {'kind':'synthetic_only','budgets':b.tolist(),'curves':curves.tolist(),
            'equal':evaluate(curves,np.array([2,2])), 'max_min':evaluate(curves,a),
            'brute_force_checks_passed':101}


def load(path):
    rows={}
    with open(path,encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            s,l,i=r['split'],r['language'],r['item_id']; c,y=int(r['cost']),int(r['correct'])
            if s not in ('calibration','test') or c<=0 or y not in (0,1): raise ValueError(r)
            d=rows.setdefault(s,{}).setdefault(l,{})
            if i in d: raise ValueError('Duplicate item: '+i)
            d[i]=(c,y)
    if set(rows)!= {'calibration','test'}: raise ValueError('Need calibration and test')
    langs=sorted(rows['calibration'])
    if len(langs)<2 or sorted(rows['test'])!=langs: raise ValueError('Need matching language sets')
    ids={s:sorted(rows[s][langs[0]]) for s in rows}
    if set(ids['calibration']) & set(ids['test']): raise ValueError('Split leakage')
    if len(ids['calibration'])!=len(ids['test']): raise ValueError('Equal workload sizes required')
    for s in rows:
        for l in langs:
            if sorted(rows[s][l])!=ids[s]: raise ValueError('Unaligned items')
    return rows,langs,ids


def empirical(path, budget, repeats, seed):
    rows,langs,ids=load(path); total=budget*len(langs)
    if total>200000: raise ValueError('Grid too large; use a coarser common cost unit.')
    rng=np.random.default_rng(seed); grid=np.arange(total+1); curves={}
    for s in ('calibration','test'):
        orders=np.array([rng.permutation(len(ids[s])) for _ in range(repeats)])
        curves[s]=np.array([access_curves(*np.asarray([rows[s][l][i] for i in ids[s]]).T,grid,orders) for l in langs])
    a,t=allocate(curves['calibration'],total)
    eq=np.full(len(langs),budget,dtype=int)
    return {'kind':'offline_replay','languages':langs,'total_budget':total,'repeats':repeats,'seed':seed,
            'calibration':{'equal':evaluate(curves['calibration'],eq),'max_min':evaluate(curves['calibration'],a)},
            'held_out_test':{'equal':evaluate(curves['test'],eq),'max_min':evaluate(curves['test'],a)}}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--csv'); p.add_argument('--budget',type=int,default=2); p.add_argument('--repeats',type=int,default=500); p.add_argument('--seed',type=int,default=42); p.add_argument('--out')
    args=p.parse_args()
    if args.budget<0 or args.repeats<1: p.error('Invalid budget/repeats')
    result=empirical(args.csv,args.budget,args.repeats,args.seed) if args.csv else demo()
    data=json.dumps(result,indent=2); print(data)
    if args.out: Path(args.out).write_text(data+'\n',encoding='utf-8')
