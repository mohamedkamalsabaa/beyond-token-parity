"""Independent exact checks of v1.2/v1.3 mathematical claims, no model inference.
Requires the original archived code/ directory next to this script.
"""
import itertools as it, sys
from pathlib import Path
from math import comb
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).parent/'code'))
from analysis import approximation, curve, ordered
from evaluate import auc_identity, solve
from full_audit import replay
rng=np.random.default_rng(1313)
counts=Counter()
# Every cost vector in {1,2,3}^n, every binary outcome, every permutation and integer budget, n=1..4.
for n in range(1,5):
    o=np.array(list(it.permutations(range(n))))
    for c0 in it.product(range(1,4),repeat=n):
        c=np.array(c0); C=int(c.sum()); g=np.arange(C+1); sc=np.cumsum(c[o],axis=1)
        k=(sc[:,:,None]<=g).sum(axis=1)
        for y0 in it.product((0,1),repeat=n):
            y=np.array(y0); s=int(y.sum()); sy=np.c_[np.zeros(len(o),int),np.cumsum(y[o],axis=1)]
            successes=np.take_along_axis(sy,k,axis=1); U=successes.mean(0)/n; Z=(successes==0).mean(0)
            assert np.isclose(U[:-1].sum()/C,auc_identity(c,y))
            cov=np.mean((c-c.mean())*(y-y.mean()))
            assert np.isclose(U[:-1].sum()/C,(n-1)/(2*n)*y.mean()-cov/(2*n*c.mean()))
            assert U[0]==0 and Z[0]==1 and np.isclose(U[-1],y.mean()) and Z[-1]==(s==0)
            assert (np.diff(U)>=-1e-12).all() and (np.diff(Z)<=1e-12).all()
            assert (U<=1-Z+1e-12).all() and (1-Z<=n*U+1e-12).all()
            rows=np.c_[c,y,np.arange(n),c].astype(object)
            a=approximation([rows],g)
            assert (U>=a['utility_lower'][0]-1e-12).all() and (U<=a['utility_upper'][0]+1e-12).all()
            assert (Z>=a['zero_lower'][0]-1e-12).all() and (Z<=a['zero_upper'][0]+1e-12).all()
            if n>=2:
                b=g[g<sum(sorted(c)[:2])]; pred=(y[:,None]*(c[:,None]<=b)).sum(0)/n**2
                assert np.allclose(U[b],pred) and np.allclose(Z[b],1-n*pred)
            if np.all(c==c[0]):
                h=lambda j: (comb(n-s,j) if j<=n-s else 0)/comb(n,j)
                assert np.allclose(Z,[h(min(n,int(b//c[0]))) for b in g])
            # Conditional pooled accuracy identity, including zero-coverage convention.
            K=k.mean(0); A=np.divide(successes.mean(0),K,out=np.zeros_like(K),where=K>0)
            assert np.allclose(U,K/n*A)
            counts['exhaustive_workloads']+=1
        # Exchangeable reference: average over all success placements with fixed success count.
        for s in range(n+1):
            uu=[];zz=[]
            for inds in it.combinations(range(n),s):
                y=np.zeros(n,int);y[list(inds)]=1;sy=np.c_[np.zeros(len(o),int),np.cumsum(y[o],axis=1)];v=np.take_along_axis(sy,k,axis=1)
                uu.append(v.mean(0)/n);zz.append((v==0).mean(0))
            h=np.array([(comb(n-s,j) if j<=n-s else 0)/comb(n,j) for j in range(n+1)])
            assert np.allclose(np.mean(uu,axis=0),s/n*k.mean(0)/n)
            assert np.allclose(np.mean(zz,axis=0),h[k].mean(0))
            counts['exchangeable_cost_count_cases']+=1
# Reservation breakpoints vs a direct sequential controller, with variable reserves and exact equality.
for _ in range(120):
    n=int(rng.integers(1,7));c=rng.integers(1,10,n);y=rng.integers(0,2,n);r=c+rng.integers(0,12,n);g=np.arange(int(c.sum()+r.max())+1);o=ordered(n,27,np.random.default_rng(77))
    arr=np.c_[c,y,np.arange(n),r].astype(object);actual=curve([arr],g,27,77,mode='reserve');expected=np.zeros((4,len(g)))
    for j,b in enumerate(g):
        vals=[]
        for order in o:
            spent=success=k=0
            for i in order:
                if spent+r[i]>b:break
                spent+=c[i];success+=y[i];k+=1
            vals.append([success/n,success==0,k/n,spent])
        expected[:,j]=np.mean(vals,axis=0)
    for idx,name in enumerate(('utility','zero','coverage','spend')):assert np.allclose(actual[name][0],expected[idx])
    counts['reservation_cases']+=1
# Exact finite-grid no-loss and compensation criteria, including plateaus and unattainable targets.
for _ in range(180):
    L=3;g=np.unique(np.r_[0,2,rng.integers(1,10,5),10]);b0=2;B=L*b0;u=np.cumsum(rng.integers(0,3,(L,len(g))),axis=1);u-=u[:,[0]];base=u[:,np.searchsorted(g,b0)]
    allix=np.array(list(it.product(range(len(g)),repeat=L)));a=g[allix];v=u[np.arange(L),allix];budget=a.sum(1);protected=(v>=base).all(1)
    mins=np.array([g[np.flatnonzero(u[l]>=base[l])[0]] for l in range(L)])
    assert np.all(mins<=b0);assert (protected&(budget<=B)).any()
    for t in range(L):
        for target in range(base[t]+1,u[t,-1]+2):
            ids=np.flatnonzero(u[t]>=target);q=g[ids[0]] if len(ids) else np.inf
            assert bool((protected&(v[:,t]>=target)&(budget<=B)).any())==bool(mins.sum()-mins[t]+q<=B)
    for target in range(int(u.max())+2):
        q=[next((int(g[j]) for j in range(len(g)) if u[l,j]>=target),np.inf) for l in range(L)]
        assert bool(((v>=target).all(1)&(budget<=B)).any())==bool(sum(q)<=B)
        ok=(v>=target).all(1)&(a>=b0).all(1)
        actual=int(budget[ok].min()-B) if ok.any() else np.inf
        assert actual==sum(max(0,z-b0) for z in q)
    counts['funding_and_no_loss_cases']+=1
print(dict(counts));print('PASS:',sum(counts.values()),'independent case groups')
