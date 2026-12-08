import itertools, numpy as np
from full_audit import replay, evaluated, analyze_run, transfer, orders
from evaluate import solve, curves
from meter_audit import replay as original
rng=np.random.default_rng(91); checks=0
for _ in range(40):
 n=5; c=rng.integers(1,12,(3,n));y=rng.integers(0,2,(3,n));res=c+rng.integers(0,5,c.shape);o=np.array(list(itertools.permutations(range(n))));g=np.arange(0,40,2)
 for reserve in (None,res):
  for skip in (False,True):
   r=replay(c,y,g,o,reserve,skip);expected=np.zeros((4,len(c),len(g)))
   for l in range(len(c)):
    for k,b in enumerate(g):
     vals=[]
     for order in o:
      spend=s=j=0
      for i in order:
       if spend+(c if reserve is None else reserve)[l,i]>b:
        if skip:continue
        break
       spend+=c[l,i];s+=y[l,i];j+=1
      vals.append([s/n,s==0,spend,j/n])
     expected[:,l,k]=np.mean(vals,axis=0)
   for j,key in enumerate(('utility','zero','spend','coverage')): assert np.allclose(r[key],expected[j]);checks+=1
 for _j in range(2):
  u=np.cumsum(rng.integers(0,3,(3,5)),axis=1)/20;u-=u[:,[0]];pop=rng.integers(1,4,3);grid=np.arange(5);B=7
  cand=np.array([a for a in itertools.product(grid,repeat=3) if pop@a<=B]);v=u[np.arange(3)[None,:],cand];a=solve(u,grid,B,weights=pop,population=pop);z=u[np.arange(3),a];best=v.min(1).max();assert np.isclose(z.min(),best);assert np.isclose(np.average(z,weights=pop),np.average(v[np.isclose(v.min(1),best)],axis=1,weights=pop).max());checks+=1
print(checks,'replay / weighted MILP comparisons passed',flush=True)
# Test the entire analysis using fake aligned ledgers. Never used as research evidence.
raw={};meter={};clusters={};sums={}
for s in ('calibration','test'):
 x=rng.integers(2,12,(3,12));z=rng.integers(1,4,(3,12));y=rng.integers(0,2,(3,12));d=y*rng.integers(0,2,(3,12));raw[s]=np.stack([x,z,y,d],-1);meter[s]=np.stack([x+4*z,x*3+4*z,x*5+4*z,np.ones_like(x),y,d],-1);clusters[s]=np.repeat(np.arange(6),2);sums[s]=[]
a=dict(raw=raw,meter=meter,clusters=clusters,summaries=sums,meta=dict(max_new_tokens=4,task='xnli',model='fake'),langs=['a','b','c'],name='fake')
r=analyze_run(a,repeats=8,nboot=5,nnull=3,refits=2,steps=10)
assert len(r['policy_comparisons'])==3 and len(r['frontier'])==6 and len(r['meters']['meters'])==4 and len(r['population_sensitivity'])==3
assert transfer(a,a,8,10)['calibration_source_only']
print('End-to-end synthetic audit passed',flush=True)
