"""Additional post-hoc calibration comparators and matched protocol checks."""
import sys,json,argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import hypergeom
from risk_extension import risk_policy
from analysis import arrays,curve,budget,val,approximation,ordered
from full_audit import grid_for

def distribution_reference(rows,g,aligned):
 rng=np.random.default_rng(42);shared=ordered(len(rows[0]),10000,rng) if aligned else None; Z=[]; U=[]
 for x in rows:
  n=len(x);o=shared if aligned else ordered(n,10000,rng);c=x[:,0].astype(int);s=int(x[:,1].astype(int).sum());h=hypergeom.pmf(0,n,s,np.arange(n+1));idx=np.searchsorted(g,np.cumsum(c[o],axis=1),side='left');zc=1+np.cumsum(np.bincount(idx.ravel(),weights=np.broadcast_to(np.diff(h),idx.shape).ravel(),minlength=len(g)+1))[:len(g)]/len(o);uc=np.cumsum(np.bincount(idx.ravel(),minlength=len(g)+1))[:len(g)]/len(o)/n*(s/n); Z.append(np.clip(zc,0,1));U.append(uc)
 return np.array(U),np.array(Z)

def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path('results'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);D=pd.read_csv(a.results/'scored_ledger.csv',keep_default_na=False);out=[];matched=[];prices=[]
 for (m,t),d in D[D.arm=='english'].groupby(['model','task']):
  aligned=t!='tydi';langs,ca,te=arrays(d,aligned=aligned);L=len(langs)
  for f in [.025,.1]:
   b=budget(ca,f);g=grid_for(b,L,60);C=curve(ca,g,10000,42,aligned);T=curve(te,g,10000,43,aligned);A=approximation(ca,g);DU,DZ=distribution_reference(ca,g,aligned);eq=np.full(L,b);base=val(T,g,eq)
   for name,U,Z in [('mean_cost',A['utility'],A['zero']),('cost_distribution',DU,DZ)]:
    x=risk_policy(U,Z,g,b);v=val(T,g,x);out.append(dict(model=m,task=t,fraction=f,policy=name,worst=v['worst'],mean=v['mean'],risk=v['risk_max'],delta_risk=v['risk_max']-base['risk_max'],mean_floor_holds=v['mean']>=.99*base['mean']-1e-10,credits=json.dumps(x.tolist())))
  # Dollar schedule equivalent to original 1:4 credit ratio; descriptive historical schedule only.
  for (sp,l),q in d.groupby(['split','language']):
   assert (q.cost==q.input_tokens+4*q.output_tokens).all();prices.append(dict(model=m,task=t,split=sp,language=l,full_workload_usd=q.cost.sum()*.4/1e6,usd_per_correct=q.cost.sum()*.4/1e6/q.correct.sum() if q.correct.sum() else np.nan))
  if t=='xnli':
   alt=D[(D.model==m)&(D.task==t)&(D.arm=='constrained')];keys=['split','language','item_id']; free=d.set_index(keys).loc[alt.set_index(keys).index].reset_index();
   _,cc,tt=arrays(free,aligned=True);_,ac,at=arrays(alt,aligned=True);b=budget(cc,.1);g=grid_for(b,L,60);eq=np.full(L,b)
   for name,cl,tl in [('free',cc,tt),('constrained',ac,at)]:
    C=curve(cl,g,10000,42,True);T=curve(tl,g,10000,43,True);x=risk_policy(C['utility'],C['zero'],g,b);v=val(T,g,x);e=val(T,g,eq);matched.append(dict(model=m,protocol=name,b=b,equal_worst=e['worst'],equal_mean=e['mean'],equal_risk=e['risk_max'],risk_worst=v['worst'],risk_mean=v['mean'],risk_max=v['risk_max']))
  print('PASS',m,t,flush=True)
 pd.DataFrame(out).to_csv(a.out/'reference_policies.csv',index=False);pd.DataFrame(matched).to_csv(a.out/'matched_constrained.csv',index=False);pd.DataFrame(prices).to_csv(a.out/'historical_tariff.csv',index=False)
if __name__=='__main__':main()
