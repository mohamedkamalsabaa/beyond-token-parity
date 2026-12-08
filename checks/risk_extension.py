"""Post-hoc CPU extension; fixed calibration policies, untouched test workloads."""
import sys,json, argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from analysis import arrays,curve,budget,val,resample
from evaluate import solve
from full_audit import grid_for

def risk_policy(U,Z,g,b,joint=False):
 L,K=U.shape; total=L*b; j=np.searchsorted(g,b); floor=.99*U[:,j].mean(); lower=U[:,j].min() if joint else 0
 A=np.zeros((L+2,L*K));
 for l in range(L): A[l,l*K:(l+1)*K]=1
 A[L]=np.tile(g,L); A[L+1]=U.ravel()*1000/L
 C=LinearConstraint(csr_matrix(A),np.r_[np.ones(L),-np.inf,floor*1000],np.r_[np.ones(L),total,np.inf]); obj=-U.ravel()*1000/L
 def opt(t):
  mask=(Z<=t+1e-12)&(U>=lower-1e-12)
  if not mask.any(1).all() or np.where(mask,g,np.inf).min(1).sum()>total:return None
  r=milp(obj,integrality=np.ones(L*K),bounds=Bounds(np.zeros(L*K),mask.ravel().astype(float)),constraints=C,options={'mip_rel_gap':0.0})
  if r.status==2:return None
  assert r.status==0,r.message
  ix=r.x.reshape(L,K).argmax(1); assert mask[np.arange(L),ix].all() and g[ix].sum()<=total and U[np.arange(L),ix].mean()>=floor-1e-8
  return g[ix]
 ts=np.unique(Z); lo=0;hi=len(ts)-1
 while lo<hi:
  m=(lo+hi)//2
  if opt(ts[m]) is None:lo=m+1
  else:hi=m
 a=opt(ts[lo]);assert a is not None
 if lo:assert opt(ts[lo-1]) is None
 return a

def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path('results'));p.add_argument('--out',type=Path,required=True);p.add_argument('--bootstrap',type=int,default=500);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 D=pd.read_csv(a.results/'scored_ledger.csv',keep_default_na=False);D=D[D.arm=='english']; summary=[];alloc=[];intervals=[];stats=[]
 for (model,task),d in D.groupby(['model','task']):
  langs,ca,te=arrays(d,aligned=task!='tydi'); L=len(langs);aligned=task!='tydi';r=json.loads((a.results/'analysis'/(model.replace('/','__')+'_'+task+'_english')/'result.json').read_text())
  for f in [.025,.1]:
   b=budget(ca,f);g=grid_for(b,L,60);C=curve(ca,g,10000,42,aligned);T=curve(te,g,10000,43,aligned);j=np.searchsorted(g,b);eq=np.full(L,b)
   if f==.1:
    assert b==r['b'] and np.array_equal(g,r['curves']['grid']);assert np.allclose(T['utility'],r['curves']['replay']['utility']) and np.allclose(T['zero'],r['curves']['replay']['zero'])
   U=C['utility'];Z=C['zero'];pol={'equal':eq,'utility':solve(U,g,L*b,floor=.99*U[:,j].mean()),'risk':risk_policy(U,Z,g,b),'joint':risk_policy(U,Z,g,b,True)}
   for name,credits in pol.items():
    for split,q in [('calibration',C),('test',T)]:
     v=val(q,g,credits);e=val(q,g,eq);summary.append(dict(model=model,task=task,fraction=f,split=split,policy=name,b=b,worst=v['worst'],mean=v['mean'],risk=v['risk_max'],delta_worst=v['worst']-e['worst'],delta_mean=v['mean']-e['mean'],delta_risk=v['risk_max']-e['risk_max'],mean_floor_holds=v['mean']>=.99*e['mean']-1e-10));
     for l,credit,u,z in zip(langs,credits,v['utility'],[q['zero'][i,np.searchsorted(g,c)] for i,c in enumerate(credits)]):alloc.append(dict(model=model,task=task,fraction=f,split=split,policy=name,language=l,credits=credit,utility=u,risk=z))
   # Fixed allocations: paired cluster bootstrap on lower budget only; exploratory percentile intervals, no corrected claims.
   if f==.025 and a.bootstrap:
    gg=np.unique(np.concatenate(list(pol.values())));boot=[]
    for k in range(a.bootstrap):
     tt=resample(te,aligned,np.random.default_rng(310000+k));tr=curve(tt,gg,128,320000+k,aligned);v={name:val(tr,gg,c) for name,c in pol.items()};boot.append([[v[name][e]-v[base][e] for e in ['worst','mean','risk_max']] for name,base in [('risk','equal'),('joint','equal'),('risk','utility'),('joint','utility')]])
    for idx,(name,base) in enumerate([('risk','equal'),('joint','equal'),('risk','utility'),('joint','utility')]):
     for j2,end in enumerate(['worst','mean','risk_max']):
      x=np.asarray(boot)[:,idx,j2];lo,hi=np.quantile(x,[.025,.975]);intervals.append(dict(model=model,task=task,fraction=f,policy=name,reference=base,endpoint=end,lo=lo,hi=hi,replicates=a.bootstrap,orders=128))
   pd.DataFrame(summary).to_csv(a.out/'policies.csv',index=False);pd.DataFrame(alloc).to_csv(a.out/'allocations.csv',index=False);pd.DataFrame(intervals).to_csv(a.out/'bootstrap.csv',index=False)
  print('PASS',model,task,flush=True)
 R=pd.read_csv(a.results/'risk_baselines.csv');support=json.loads((a.results/'supported_language_sensitivity.json').read_text());keys={(s['model'],s['task'],l) for s in support for l in s['supported_languages'] if len(s['supported_languages'])>=2};supported=np.array([(m,t,l) in keys for m,t,l in zip(R.model,R.task,R.language)])
 for label,q in [('all',R),('positive_low',R[(R.budget>0)&(R.budget<=R.reference)]),('parallel',R[R.task!='tydi']),('supported_four',R[supported]),('supported_four_low',R[supported&(R.budget>0)&(R.budget<=R.reference)])]:
  for col in ['interpolated','floor','nearest','cost_distribution']:
   e=(q.Z-q[col]).abs()*100;stats.append(dict(subset=label,reference=col,n=len(e),mae=e.mean(),median=e.median(),rmse=np.sqrt(np.mean(e**2)),p90=e.quantile(.9),p95=e.quantile(.95),p99=e.quantile(.99),max=e.max(),gt5=(e>5).mean(),gt10=(e>10).mean()))
 pd.DataFrame(stats).to_csv(a.out/'risk_error_distribution.csv',index=False)
if __name__=='__main__':main()
