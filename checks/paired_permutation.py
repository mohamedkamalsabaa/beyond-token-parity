"""Additional post-hoc diagnostic: preserve cross-language paired label vectors in aligned tasks.
Only shuffled labels, no new inference; identical statistic and order weights to v08.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--code',type=Path);p.add_argument('--output',type=Path,default=Path('paired_permutation.csv'));a=p.parse_args();sys.path.insert(0,str(a.code or a.root/'code'))
from analysis import arrays,budget,ordered,approximation,FRACTIONS
D=pd.read_csv(a.root/'scored_ledger.csv',keep_default_na=False,dtype={'item_id':str,'cluster_id':str});D=D[(D.arm=='english') & (D.task!='tydi')];out=[]
for (m,t),d in D.groupby(['model','task']):
 langs,ca,te=arrays(d,aligned=True);g=np.unique([budget(ca,f) for f in FRACTIONS]);app=approximation(te,g)['utility'];n=len(te[0]);o=ordered(n,64,np.random.default_rng(197));w=[]
 for x in te:
  cs=np.cumsum(x[:,0].astype(int)[o],axis=1);w.append(np.stack([np.bincount(o.ravel(),weights=(cs<=bb).ravel(),minlength=n)/(64*n) for bb in g],axis=1))
 Y=np.array([x[:,1].astype(float) for x in te]);obs=float(np.max(np.abs(np.array([y@z for y,z in zip(Y,w)])-app)));r=json.loads((a.root/'analysis'/(m.replace('/','__')+'_'+t+'_english')/'result.json').read_text());assert abs(obs-r['permutations']['global']['observed'])<1e-12
 for mode in ['global','within_cluster']:
  groups=[np.arange(n)] if mode=='global' else [np.flatnonzero(te[0][:,2]==v) for v in np.unique(te[0][:,2])];null=[]
  for start in range(0,4999,100):
   count=min(100,4999-start);rng=np.random.default_rng(320000+start);idx=np.broadcast_to(np.arange(n),(count,n)).copy()
   for ix in groups:
    if len(ix)>1:idx[:,ix]=ix[ordered(len(ix),count,rng)]
   z=np.zeros(count)
   for k,(y,ww) in enumerate(zip(Y,w)):z=np.maximum(z,np.max(np.abs(y[idx]@ww-app[k]),axis=1))
   null.extend(z.tolist())
  pv=(1+sum(z>=obs-1e-12 for z in null))/5000;out.append(dict(model=m,task=t,mode=mode,p=pv,observed=obs,original_p=r['permutations'][mode]['p_diagnostic']));print(m,t,mode,pv,flush=True)
q=pd.DataFrame(out).sort_values('p');q['holm']=np.maximum.accumulate(np.minimum(1,q.p.to_numpy()*np.arange(len(q),0,-1)));q.to_csv(a.output,index=False);print('MIN',q.p.min(),'MIN HOLM',q.holm.min(),flush=True)
