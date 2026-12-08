"""Budget-constrained access audit. Offline replay; no claims about actual billing or behavior."""
import argparse, json, itertools
from pathlib import Path
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from pilot import load


def curves(data, grid, orders, mode='stop'):
    # data: L x N x 2. A shared order is used across all languages.
    out=np.zeros((len(data),len(grid)))
    for l,(c,y) in enumerate(data.transpose(0,2,1)):
        for order in orders:
            if mode=='stop':
                k=np.searchsorted(np.cumsum(c[order]),grid,side='right')
                out[l]+=np.r_[0,np.cumsum(y[order])][k]
            elif mode=='skip':
                remain=grid.copy(); success=np.zeros(len(grid))
                for i in order:
                    take=remain>=c[i]; remain-=take*c[i]; success+=take*y[i]
                out[l]+=success
            else: raise ValueError(mode)
    return out/(len(orders)*data.shape[1])


def auc_identity(c,y):
    # Exact normalized full-workload AUC for a uniformly random permutation.
    return np.sum(y*(1-c/np.sum(c)))/(2*len(c))


def solve(u, grid, total, objective='maxmin', floor=None, individual=None, weights=None, population=None):
    """Grid-exact lexicographic optimization by discrete utility thresholds.
    Feasibility at a threshold is monotone even if curves are nonmonotone.
    With a welfare floor, test feasibility by maximizing welfare at that threshold.
    """
    u=np.asarray(u,dtype=float); grid=np.asarray(grid,dtype=np.int64)
    L,K=u.shape; n=L*K
    if not np.isfinite(u).all() or np.any(u<0) or np.any(u>1+1e-10): raise ValueError('invalid utility')
    w=np.ones(L)/L if weights is None else np.asarray(weights,dtype=float)/sum(weights)
    pop=np.ones(L,dtype=int) if population is None else np.asarray(population,dtype=int)
    if pop.shape!=(L,) or np.any(pop<=0): raise ValueError('invalid population')
    if objective not in ('mean','maxmin'): raise ValueError(objective)
    allowed=np.ones((L,K),dtype=bool)
    if individual is not None: allowed &= u>=np.asarray(individual)[:,None]-1e-12
    costs=pop[:,None]*np.broadcast_to(grid,(L,K))
    mat=np.zeros((L+1,n));
    for l in range(L): mat[l,l*K:(l+1)*K]=1
    mat[-1]=costs.ravel()
    cons=LinearConstraint(csr_matrix(mat),np.r_[np.ones(L),-np.inf],np.r_[np.ones(L),total]); obj=-(u*w[:,None]).ravel()*1000
    def cheapest(mask):
        if not np.all(mask.any(1)): return None
        idx=np.where(mask,costs,np.inf).argmin(1)
        return idx if int(costs[np.arange(L),idx].sum())<=total else None
    def maximize(mask):
        if cheapest(mask) is None:return None
        # Remove dominated alternatives only within the allowed set, then solve binary allocation.
        res=milp(obj,integrality=np.ones(n),bounds=Bounds(np.zeros(n),mask.ravel().astype(float)),constraints=cons,options={'mip_rel_gap':0.0})
        if res.status!=0:raise RuntimeError(f'MILP status {res.status} on feasible discrete mask: {res.message}')
        idx=res.x.reshape(L,K).argmax(1)
        if not np.all(mask[np.arange(L),idx]) or int(costs[np.arange(L),idx].sum())>total:raise RuntimeError('MILP solution violates discrete feasibility')
        return idx
    def meets_floor(idx):return idx is not None and (floor is None or float(w@u[np.arange(L),idx])>=floor-1e-10)
    if objective=='mean':
        idx=maximize(allowed)
        if not meets_floor(idx):raise RuntimeError('infeasible welfare floor')
        return grid[idx]
    vals=np.unique(u[allowed]); low=0; high=len(vals)-1; best=None
    while low<=high:
        mid=(low+high)//2; mask=allowed&(u>=vals[mid]-1e-12)
        idx=cheapest(mask) if floor is None else maximize(mask)
        if meets_floor(idx):best=mid;low=mid+1
        else:high=mid-1
    if best is None:raise RuntimeError('infeasible constraints')
    mask=allowed&(u>=vals[best]-1e-12); idx=maximize(mask)
    if not meets_floor(idx):raise RuntimeError('welfare floor not satisfied')
    return grid[idx]


def assess(u,grid,a):
    idx=np.searchsorted(grid,a); assert np.array_equal(grid[idx],a)
    v=u[np.arange(len(a)),idx]; return {'credits':a.tolist(),'reserved':int(a.sum()),'utility':v.tolist(),'mean':float(v.mean()),'worst':float(v.min()),'gap':float(np.ptp(v))}


def heuristic(weights,grid,total):
    target=total*np.asarray(weights)/sum(weights); a=grid[np.searchsorted(grid,target,side='right')-1]
    # allocate leftover only if a grid step fits, closest to original target first
    while True:
        ix=np.searchsorted(grid,a); next_ix=np.minimum(ix+1,len(grid)-1); delta=grid[next_ix]-a
        feasible=np.flatnonzero((delta>0)&(delta<=total-a.sum()))
        if not len(feasible): return a
        l=feasible[np.argmax((target-a)[feasible])]; a[l]+=delta[l]


def policies(u,grid,b,cal):
    L=len(u); total=b*L; eq=np.full(L,b); base=np.asarray(assess(u,grid,eq)['utility'])
    c=cal[:,:,0].mean(1); p=cal[:,:,1].mean(1)
    return {'equal':eq,'cost_proportional':heuristic(c,grid,total),'cost_per_success':heuristic(c/np.maximum(p,.01),grid,total),
            'utilitarian':solve(u,grid,total,'mean'),'maxmin':solve(u,grid,total),
            'maxmin_99pct_mean':solve(u,grid,total,floor=.99*base.mean()),
            'no_harm_calibration':solve(u,grid,total,individual=base)}


def topup(u,grid,b):
    # No group loses allocated credits; target is best baseline group's utility.
    base=u[:,np.searchsorted(grid,b)]; target=max(base); a=[]; feasible=True
    for row in u:
        j=np.searchsorted(row,target-1e-12)
        if j==len(grid): feasible=False; break
        a.append(max(b,int(grid[j])))
    return {'target':float(target),'reachable_on_grid':feasible,'additional_credits':int(sum(a)-len(u)*b) if feasible else None,'credits':a if feasible else None}


def audit(cal,test,budgets,repeats=250,seed=42,mode='stop',steps=60):
    rng=np.random.default_rng(seed); L,N,_=cal.shape
    oc=np.array([rng.permutation(N) for _ in range(repeats)]); ot=np.array([rng.permutation(test.shape[1]) for _ in range(repeats)])
    results=[]
    for b in budgets:
        total=b*L
        grid=np.unique(np.r_[np.linspace(0,total,steps+1,dtype=int),b,total])
        u=curves(cal,grid,oc,mode); v=curves(test,grid,ot,mode)
        alloc=policies(u,grid,b,cal)
        base=assess(v,grid,alloc['equal']); opt=assess(v,grid,alloc['utilitarian'])
        r={}
        for name,a in alloc.items():
            x=assess(v,grid,a); x['calibration']=assess(u,grid,a)
            x['delta_worst_vs_equal']=x['worst']-base['worst']; x['delta_mean_vs_equal']=x['mean']-base['mean']
            x['heldout_harmed_groups']=int(np.sum(np.array(x['utility'])<np.array(base['utility'])-1e-10))
            x['heldout_welfare_gap_vs_calibrated_utilitarian']=(opt['mean']-x['mean'])/opt['mean'] if opt['mean'] else None
            r[name]=x
        # Top-up evaluated on a larger grid including total possible observed cost.
        ext=np.unique(np.r_[grid,np.linspace(0,max(total,int(cal[:,:,0].sum(1).max())),steps*2+1,dtype=int)])
        ue=curves(cal,ext,oc,mode) if mode=='stop' else curves(cal,ext,oc,mode)
        # skip curves need not be monotone, hence inversion is valid only for stop.
        if mode=='stop':
            t=topup(ue,ext,b)
            if t['reachable_on_grid']:
                t['heldout']=assess(curves(test,ext,ot,mode),ext,np.array(t['credits']))
        else: t={'not_applicable':'skip can be nonmonotone'}
        results.append({'equal_credits_per_group':b,'grid':grid.tolist(),'policies':r,'topup':t})
    return results


def coupling(data,budgets,repeats=250,seed=33,nnull=100):
    # Permute correctness within language, retaining identical costs and accuracy.
    rng=np.random.default_rng(seed); N=data.shape[1]; orders=np.array([rng.permutation(N) for _ in range(repeats)])
    obs=curves(data,budgets,orders); null=[]
    for _ in range(nnull):
        d=data.copy()
        for l in range(len(d)): d[l,:,1]=rng.permutation(d[l,:,1])
        null.append(curves(d,budgets,orders))
    null=np.array(null); return {'observed':obs.tolist(),'null_mean':null.mean(0).tolist(),'null_q025':np.quantile(null,.025,axis=0).tolist(),'null_q975':np.quantile(null,.975,axis=0).tolist(),'delta':(obs-null.mean(0)).tolist(),'nnull':nnull}


def paired_bootstrap_fixed(test,grid,allocations,repeats=50,nboot=200,seed=123,mode='stop'):
    # Conditional on fitted policies. Re-sample aligned items, not individual language rows.
    rng=np.random.default_rng(seed); N=test.shape[1]; out={k:[] for k in allocations if k!='equal'}
    for _ in range(nboot):
        d=test[:,rng.integers(0,N,N),:]; orders=np.array([rng.permutation(N) for _ in range(repeats)])
        v=curves(d,grid,orders,mode); base=assess(v,grid,allocations['equal'])
        for k in out:
            x=assess(v,grid,allocations[k]); out[k].append([x['worst']-base['worst'],x['mean']-base['mean']])
    return {k:{'delta_worst_ci':np.quantile(v,[.025,.975],axis=0)[:,0].tolist(),'delta_mean_ci':np.quantile(v,[.025,.975],axis=0)[:,1].tolist()} for k,v in out.items()}


def synthetic(seed=42,N=120,L=6):
    rng=np.random.default_rng(seed); data=[]
    for _ in range(2):
        difficulty=rng.normal(size=N); d=[]
        for l in range(L):
            cost=np.maximum(1,np.rint((4+l*2)*np.exp(.35*difficulty+rng.normal(0,.3,N)))).astype(int)
            p=1/(1+np.exp(-((1.8-.35*l)-.8*difficulty)))
            d.append(np.c_[cost,rng.random(N)<p])
        data.append(np.array(d,dtype=int))
    return data


def main():
    p=argparse.ArgumentParser();p.add_argument('--csv');p.add_argument('--budgets',nargs='+',type=int,default=[150,400,750]);p.add_argument('--repeats',type=int,default=250);p.add_argument('--steps',type=int,default=60);p.add_argument('--seed',type=int,default=42);p.add_argument('--bootstrap',type=int,default=200);p.add_argument('--null',type=int,default=100);p.add_argument('--mode',choices=['stop','skip'],default='stop');p.add_argument('--out',default='results.json');a=p.parse_args()
    if min(a.budgets)<=0 or a.repeats<1 or a.steps<2: p.error('positive budgets, repeats and steps required')
    if a.csv:
        rows,langs,ids=load(a.csv); cal,test=[np.array([[rows[s][l][i] for i in ids[s]] for l in langs]) for s in ('calibration','test')]
    else: cal,test=synthetic(a.seed); langs=[f'synthetic_{l}' for l in range(len(cal))]
    r=audit(cal,test,a.budgets,a.repeats,a.seed,a.mode,a.steps)
    for rr in r:
        alloc={k:np.array(x['credits']) for k,x in rr['policies'].items()}
        if a.bootstrap: rr['conditional_paired_bootstrap']=paired_bootstrap_fixed(test,np.array(rr['grid']),alloc,nboot=a.bootstrap,seed=a.seed,mode=a.mode)
    output={'kind':'independent_predictions_offline' if a.csv else 'synthetic_only','languages':langs,'mode':a.mode,'seed':a.seed,'budgets':r,'full_auc_identity_stop':[float(auc_identity(*x.T)) for x in test]}
    if a.null and a.mode=='stop': output['coupling']=coupling(test,np.array(a.budgets),a.repeats,a.seed,a.null)
    Path(a.out).write_text(json.dumps(output,indent=2)+'\n'); print('Saved',a.out)
if __name__=='__main__': main()
