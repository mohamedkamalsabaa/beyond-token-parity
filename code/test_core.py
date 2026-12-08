import itertools
import numpy as np
from evaluate import curves, solve, assess, auc_identity, topup
rng=np.random.default_rng(51)
checks=0
for _ in range(100):
    L=3; grid=np.arange(7); B=6
    u=np.cumsum(rng.integers(0,4,(L,7)),axis=1)/25
    u-=u[:,0,None]; baseline=np.array([2]*L); base=u[:,2]
    candidates=np.array([a for a in itertools.product(grid,repeat=L) if sum(a)<=B]); vals=u[np.arange(L)[None,:],candidates]
    for kwargs in ({},{'floor':.99*base.mean()},{'individual':base},{'objective':'mean'}):
        ok=np.ones(len(vals),bool)
        if 'floor' in kwargs: ok &= vals.mean(1)>=kwargs['floor']-1e-10
        if 'individual' in kwargs: ok &= (vals>=base-1e-10).all(1)
        vv=vals[ok]; a=solve(u,grid,B,**kwargs); v=u[np.arange(L),a]
        assert a.sum()<=B
        if 'floor' in kwargs: assert v.mean()>=kwargs['floor']-1e-8
        if 'individual' in kwargs: assert (v>=base-1e-8).all()
        if kwargs.get('objective')=='mean': assert np.isclose(v.mean(),vv.mean(1).max())
        else:
            best=vv.min(1).max(); assert np.isclose(v.min(),best), (kwargs, u, a, v, best)
            assert np.isclose(v.mean(),vv[np.isclose(vv.min(1),best)].mean(1).max())
        checks+=1
for _ in range(100):
    c=rng.integers(1,6,4); y=rng.integers(0,2,4); C=sum(c); grid=np.arange(C+1); orders=np.array(list(itertools.permutations(range(4))))
    u=curves(np.array([np.c_[c,y]]),grid,orders)[0]
    assert np.isclose(u[:-1].sum()/C,auc_identity(c,y)); checks+=1
print(f'{checks} independent exhaustive checks passed')
