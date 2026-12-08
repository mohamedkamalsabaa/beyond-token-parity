"""Independent enumeration of small discrete risk optimization cases."""
import itertools
import numpy as np
from risk_extension import risk_policy
rng=np.random.default_rng(58421)
for trial in range(80):
 L=3;g=np.arange(5);b=2;U=np.sort(rng.integers(0,101,size=(L,len(g))),axis=1)/100;Z=np.sort(rng.integers(0,101,size=(L,len(g))),axis=1)[:,::-1]/100
 for joint in [False,True]:
  floor=.99*U[:,b].mean();low=U[:,b].min() if joint else 0; candidates=[]
  for ix in itertools.product(range(len(g)),repeat=L):
   if g[list(ix)].sum()>L*b:continue
   u=U[np.arange(L),ix];z=Z[np.arange(L),ix]
   if u.mean()>=floor-1e-10 and u.min()>=low-1e-10:candidates.append((z.max(),-u.mean()))
  optimum=min(candidates);a=risk_policy(U,Z,g,b,joint);v=(Z[np.arange(L),a].max(),-U[np.arange(L),a].mean());np.testing.assert_allclose(v,optimum,atol=1e-10)
print('PASS 160 exhaustive synthetic allocation checks')
