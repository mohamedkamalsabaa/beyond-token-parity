from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.stats import hypergeom
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('results_root', type=Path, help='Extracted final analysis archive containing scored_ledger.csv and analysis/')
parser.add_argument('--output', type=Path, default=Path(__file__).with_name('risk_baselines.csv'))
args=parser.parse_args()
R=args.results_root
D=pd.read_csv(R/'scored_ledger.csv',keep_default_na=False,dtype={'item_id':str})
D=D[(D.arm=='english') & (D.split=='test')]
rows=[]
for p in sorted((R/'analysis').glob('*/result.json')):
 r=json.loads(p.read_text()); mid,task,_=r['key'];g=np.array(r['curves']['grid']); b=r['b'];langs=r['languages'];d=D[(D.model==mid)&(D.task==task)]; U=np.array(r['curves']['replay']['utility']);Z=np.array(r['curves']['replay']['zero']);A=np.array(r['curves']['aggregate']['zero']);rng=np.random.default_rng(43); shared=None
 for i,l in enumerate(langs):
  x=d[d.language==l].sort_values('item_id');c=x.cost.to_numpy(int);y=x.correct.to_numpy(int);n=len(c);s=int(y.sum());h=hypergeom.pmf(0,n,s,np.arange(n+1));k=np.minimum(n,g/c.mean());floor=h[np.floor(k).astype(int)];rnd=h[np.rint(k).astype(int)]
  if shared is None or task=='tydi': o=np.argsort(rng.random((10000,n)),axis=1)
  else:o=shared
  if task!='tydi' and shared is None:shared=o
  cost=np.cumsum(c[o],axis=1);yy=y[o];valid=yy.astype(bool);z=1-np.searchsorted(np.sort(np.min(np.where(valid,cost,np.iinfo(np.int64).max),axis=1)),g,side='right')/len(o);assert np.allclose(z,Z[i]);idx=np.searchsorted(g,cost,side='left');weights=np.broadcast_to(np.diff(h),cost.shape);zc=1+np.cumsum(np.bincount(idx.ravel(),weights=weights.ravel(),minlength=len(g)+1))[:len(g)]/len(o);uc=np.cumsum(np.bincount(idx.ravel(),minlength=len(g)+1))[:len(g)]/len(o)/n*(s/n)
  for j,bb in enumerate(g):rows.append(dict(model=mid,task=task,language=l,budget=bb,reference=b,ratio=bb/b,Z=z[j],interpolated=A[i,j],floor=floor[j],nearest=rnd[j],cost_distribution=zc[j],U=U[i,j],U_cost_distribution=uc[j]))
 print('PASS',mid,task,flush=True)
out=pd.DataFrame(rows);args.output.parent.mkdir(parents=True,exist_ok=True);out.to_csv(args.output,index=False)
for subset,q in [('all',out),('parallel',out[out.task!='tydi']),('primary',out[out.budget==out.reference]),('low <= primary',out[out.budget<=out.reference])]:
 print(subset,len(q))
 for col in ['interpolated','floor','nearest','cost_distribution']:
  e=(q.Z-q[col]).abs();r=q.loc[e.idxmax()];print(col,'max',e.max(),'mean',e.mean(),'case',r[['model','task','language','budget','Z',col]].to_dict())
print(out[(out.language=='te')&(out.model.str.contains('Llama'))&(out.budget==727)].to_string(index=False))
