import itertools,numpy as np
from meter_audit import replay,low_budget,units,build,analyze
rng=np.random.default_rng(9)
checks=0
for _ in range(100):
    n=int(rng.integers(2,7));c=rng.integers(1,15,n);y=rng.integers(0,2,n);orders=np.array(list(itertools.permutations(range(n))));b=np.arange(np.sort(c)[:2].sum())
    r=replay(c[None,:],y[None,:],b,orders)
    for j,x in enumerate(b):
        u,z=low_budget(c,y,x);assert np.isclose(r['utility'][0][j],u) and np.isclose(r['zero_success_risk'][0][j],z);checks+=1
assert units('e\u0301','codepoints')==1 and units('e\u0301','bytes')==2
p={};rows=[]
for s in ('calibration','test'):
 for l in ('a','b'):
  for i in ('1','2'):
   p[s,l,i]='hello' if l=='a' else '世界';rows.append(dict(split=s,language=l,item_id=i,answer='A',input_tokens=10,output_tokens=2,correct=1,valid=1,truncated=int(i=='2')))
d=build(rows,p,['a','b']);r=analyze(d,['a','b'],50)
assert r['meters']['token']['correct']['full_workload_success_rate']==[1.,1.]
assert r['meters']['token']['valid_correct_nontruncated']['full_workload_success_rate']==[.5,.5]
assert r['meters']['constant_task']['test_mean_cost_by_language']==[18.,18.]
print(f'{checks} exact low-budget comparisons passed; Unicode, raw ledger, tariff and delivery checks passed.')
