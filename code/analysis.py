"""Expanded preregistration-style protocol (post-hoc extension, not preregistered).
All fitting on calibration, fixed test only. No paid APIs or human labels fabricated.
"""
import itertools,math,time,hashlib,json
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd
from scipy.stats import hypergeom
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
from evaluate import solve,policies
from full_audit import grid_for
from expand import OLD,NEW,KEY,old_records,read_gold,metrics,atomic,sha,localize,tasks_for
FRACTIONS=[.005,.01,.025,.05,.1,.25,.5,1.]
POLICY_FRACTIONS=[.025,.1,.5]

def ordered(n,r,rng):return np.argsort(rng.random((r,n)),axis=1)
def curve(rows,grid,repeats,seed,aligned=True,mode='actual'):
 """Rows: (cost,success,cluster,reservation), one array per language. Shared orders for aligned tasks.
 Return U, Z, coverage, expected spend. Histogram of breakpoints gives exact MC replay."""
 rng=np.random.default_rng(seed);gr=np.asarray(grid);L=len(rows);G=len(gr);U=np.zeros((L,G));Z=U.copy();C=U.copy();S=U.copy();shared=ordered(len(rows[0]),repeats,rng) if aligned else None
 for l,x in enumerate(rows):
  n=len(x);o=shared if aligned else ordered(n,repeats,rng);assert o.shape[1]==n
  c=x[:,0].astype('int64')[o];y=x[:,1].astype('int64')[o];cost=np.cumsum(c,axis=1);need=cost
  if mode=='reserve':need=np.maximum.accumulate(cost-c+x[:,3].astype('int64')[o],axis=1)
  assert np.all(need>=cost)
  k=np.searchsorted(gr,need,side='left');bins=k.ravel();
  def cum(w=None):return np.cumsum(np.bincount(bins,weights=None if w is None else w.ravel(),minlength=G+1))[:G]
  U[l]=cum(y)/(repeats*n);C[l]=cum()/(repeats*n);S[l]=cum(c)/repeats
  first=np.argmax(y>0,axis=1);valid=(y>0).any(1);f=need[np.arange(repeats),first][valid];Z[l]=1-np.searchsorted(np.sort(f),gr,side='right')/repeats
 return dict(utility=U,zero=Z,coverage=C,spend=S)

def approximation(rows,grid):
 U=[];Z=[];lo=[];hi=[];zlo=[];zhi=[]
 for x in rows:
  c=x[:,0].astype(int);y=x[:,1].astype(int);n=len(c);s=int(y.sum());p=s/n;b=np.asarray(grid)
  k=np.minimum(n,b/c.mean());U.append(p*k/n);k0=np.floor(k).astype(int);w=k-k0;Z.append((1-w)*hypergeom.pmf(0,n,s,k0)+w*hypergeom.pmf(0,n,s,np.minimum(n,k0+1)))
  # For every permutation, k_lo <= affordable prefix length <= k_hi.
  kl=np.searchsorted(np.cumsum(np.sort(c)[::-1]),b,side='right');kh=np.searchsorted(np.cumsum(np.sort(c)),b,side='right');lo.append(p*kl/n);hi.append(p*kh/n);zlo.append(hypergeom.pmf(0,n,s,kh));zhi.append(hypergeom.pmf(0,n,s,kl))
 return {k:np.asarray(v) for k,v in [('utility',U),('zero',Z),('utility_lower',lo),('utility_upper',hi),('zero_lower',zlo),('zero_upper',zhi)]}

def resample(rows,aligned,rng):
 def pick(x):
  cl=x[:,2];g=[np.flatnonzero(cl==v) for v in np.unique(cl)];return np.concatenate([g[j] for j in rng.integers(len(g),size=len(g))])
 if aligned:
  ix=pick(rows[0]);return [x[ix] for x in rows]
 return [x[pick(x)] for x in rows]

def val(r,g,a):
 ix=np.searchsorted(g,a);assert np.array_equal(g[ix],a);v=r['utility'][np.arange(len(a)),ix];z=r['zero'][np.arange(len(a)),ix];return dict(utility=v.tolist(),worst=float(min(v)),mean=float(v.mean()),risk_max=float(max(z)),risk_mean=float(z.mean()),credits=np.asarray(a).tolist(),allocated=int(sum(a)),spend=r['spend'][np.arange(len(a)),ix].tolist() if 'spend' in r else None)
def deltas(v,e):return [v['worst']-e['worst'],v['mean']-e['mean'],v['risk_max']-e['risk_max']]
def as_array(rows):return np.array([np.c_[x[:,0].astype(int),x[:,1].astype(int)] for x in rows])
def budget(rows,f):return max(1,round(np.mean([x[:,0].astype(float).mean()*len(x) for x in rows])*f))

def robust_policy(U,boot,g,b):
 """Empirical simultaneous calibration bands, not guaranteed coverage under shift.
 Use a lower band for utility and paired difference from equal credits; equal feasible.
 MILP max-min lower utility with mean lower paired delta >= -1% lower baseline.
 """
 L,K=U.shape;j=np.searchsorted(g,b);D=U-U[:,j,None];bd=boot-boot[:,:,j,None];err=float(np.quantile(np.max(np.abs(boot-U),axis=(1,2)),.95));de=float(np.quantile(np.max(np.abs(bd-D),axis=(1,2)),.95));low=np.maximum(0,U-err);dl=np.maximum(-1,D-de);dl[:,j]=0;floor=-.01*float(low[:,j].mean());n=L*K
 mat=[];lbs=[];ubs=[]
 for l in range(L):
  r=np.zeros(n+1);r[l*K:(l+1)*K]=1;mat.append(r);lbs.append(1);ubs.append(1)
 r=np.r_[np.tile(g,L),0];mat.append(r);lbs.append(-np.inf);ubs.append(L*b)
 r=np.r_[dl.ravel()*1000/L,0];mat.append(r);lbs.append(floor*1000);ubs.append(np.inf)
 for l in range(L):
  r=np.zeros(n+1);r[l*K:(l+1)*K]=low[l]*1000;r[-1]=-1000;mat.append(r);lbs.append(0);ubs.append(np.inf)
 res=milp(np.r_[np.zeros(n),-1000],integrality=np.r_[np.ones(n),0],bounds=Bounds(np.zeros(n+1),np.ones(n+1)),constraints=LinearConstraint(csr_matrix(mat),lbs,ubs),options={'mip_rel_gap':0.0});assert res.status==0,res.message
 ix=res.x[:-1].reshape(L,K).argmax(1);a=g[ix];assert a.sum()<=L*b and dl[np.arange(L),ix].mean()>=floor-1e-8
 # Deterministic lexicographic tie break, favor higher estimated mean among equal robust minima.
 mask=low>=low[np.arange(L),ix].min()-1e-10
 res2=milp(-U.ravel()*1000/L,integrality=np.ones(n),bounds=Bounds(np.zeros(n),mask.ravel().astype(float)),constraints=LinearConstraint(csr_matrix(np.asarray(mat[:L+2])[:,:-1]),lbs[:L+2],ubs[:L+2]),options={'mip_rel_gap':0.0})
 assert res2.status==0,res2.message;ix=res2.x.reshape(L,K).argmax(1);a=g[ix];assert a.sum()<=L*b and dl[np.arange(L),ix].mean()>=floor-1e-8 and mask[np.arange(L),ix].all()
 return a,dict(simultaneous_utility_error=err,simultaneous_paired_delta_error=de,lower_delta_floor=floor,calibration_lower_worst=float(low[np.arange(L),ix].min()))

def funding_compare(ca,te,b,R,aligned,seed):
 L=len(ca);mx=max(b,max(sum(x[:,0].astype(int)) for x in ca),max(sum(x[:,0].astype(int)) for x in te));g=np.unique(np.r_[np.linspace(0,mx,241,dtype=int),b,mx]);r=curve(ca,g,R,seed,aligned);a=approximation(ca,g);t=curve(te,g,R,seed+1,aligned);target=float(r['utility'][:,np.searchsorted(g,b)].max());out=[]
 for u in sorted(set([target,.25,.5])):
  for name,v in [('replay',r),('aggregate',a)]:
   ceiling=np.asarray([x[:,1].astype(float).mean() for x in ca]);ix=[np.searchsorted(row,u-1e-12) for row in v['utility']];alloc=None if max(ix)>=len(g) else np.maximum(b,g[ix]);out.append(dict(method=name,target=u,ceiling_infeasible=bool(min(ceiling)<u-1e-12),topup=None if alloc is None else int(sum(alloc)-L*b),test=None if alloc is None else val(t,g,alloc)))
 return out

def build(root,base,rep,n_ty,n_con):
 old,sens=old_records(base,rep);data,hashes=tasks_for(base,root,n_ty,n_con);records={**old};sources={t:{tuple(str(r[k]) for k in KEY):r for r in v} for t,v in data.items()}
 for p in sorted((root/'runs').glob('*/meta.json')):
  m=json.loads(p.read_text());assert m['complete'] and m['rows']==m['expected'],p;d=pd.read_csv(p.with_name('raw.csv'),keep_default_na=False,dtype={'item_id':str,'cluster_id':str,'answer':str,'gold':str});assert len(d)==m['expected'] and not d.duplicated(KEY).any();assert (d.cost==d.input_tokens+4*d.output_tokens).all();records[m['model'],m['task'],m['arm']]=(d,m)
 out={};summ=[];raw=[]
 for (mid,task,arm),(d,m) in records.items():
  d=d.copy();src=sources['constrained' if arm=='constrained' else ('cap_'+task if arm.startswith('cap_') else task)];expected={k for k in src if k[1]=='ar'} if arm in ('arabic','cap_arabic') else set(src);assert set(map(tuple,d[KEY].to_numpy()))==expected,(mid,task,arm);assert m['hashes']==hashes[task]
  new=[];cp=[];bt=[];prompts=[]
  for s,l,i,g,cl,a,tr in d[KEY+['gold','cluster_id','answer','truncated']].itertuples(index=False,name=None):
   r=src[s,l,i];gold=read_gold(g);assert gold==r['gold'] and cl==str(r['cluster_id']);new.append(metrics(task,a,gold,int(tr)));p=localize(task,r['prompt']) if arm in ('arabic','cap_arabic') else r['prompt'];prompts.append(p);import unicodedata
   p=unicodedata.normalize('NFC',p);a=unicodedata.normalize('NFC',a);cp.append(len(p)+4*len(a));bt.append(len(p.encode())+4*len(a.encode()))
  for col in new[0]:d[col]=[x[col] for x in new]
  d['prompt']=prompts;d['codepoints']=cp;d['bytes']=bt;d['flat']=1;d['reservation']=d.input_tokens+4*int(m.get('cap',m.get('max_new_tokens',48)));d['model']=mid;d['task']=task;d['arm']=arm
  if arm=='constrained':d['reservation']=d.cost
  assert (d.reservation>=d.cost).all();raw.append(d)
  for (s,l),v in d.groupby(['split','language']):
   summ.append(dict(model=mid,task=task,arm=arm,split=s,language=l,n=len(v),**{k:float(pd.to_numeric(v[k],errors='coerce').mean()) for k in ['correct','strict','delivered','truncated','cost','squad_em','squad_f1','char_f1']}))
  out[mid,task,arm]=d
 pd.DataFrame(summ).to_csv(root/'scores.csv',index=False);pd.concat(raw,ignore_index=True).drop(columns='prompt').to_csv(root/'scored_ledger.csv',index=False)
 return out,sens

def arrays(d,cost='cost',predicate='correct',aligned=True):
 result={};langs=sorted(d.language.unique());
 for split in ['calibration','test']:
  v=d[d.split==split];rr=[];ids=None;clusters=None
  for l in langs:
   t=v[v.language==l].sort_values('item_id');assert len(t)>0;idx=t.item_id.tolist();cl=t.cluster_id.tolist()
   if aligned:
    if ids is None:ids=idx;clusters=cl
    else:assert idx==ids and cl==clusters,'alignment or cluster mismatch'
   rr.append(t[[cost,predicate,'cluster_id','reservation']].to_numpy(dtype=object))
  assert len({len(x) for x in rr})==1
  result[split]=rr
 return langs,result['calibration'],result['test']

def paired_and_annotation(root,D):
 pairs=[];ann=[]
 for (mid,task,arm),d in D.items():
  if arm=='english' and task in ('xquad','tydi'):
   x=d[d.split=='test'];groups=x.assign(disagree=x.correct!=x.squad_em).groupby(['language','disagree','truncated']);
   for _,v in groups:
    for r in v.sample(min(len(v),2),random_state=57).to_dict('records'):ann.append({k:r[k] for k in ['model','task','language','item_id','prompt','answer','gold']}|{'human_correct_rater1':'','human_correct_rater2':'','language_valid_rater1':'','language_valid_rater2':''})
  if arm in ('arabic','constrained','cap_arabic','cap_english'):
   a=D[mid,task,'arabic' if arm=='cap_arabic' else 'english'];a=a.set_index(KEY).loc[d.set_index(KEY).index];b=d.set_index(KEY)
   if arm!='arabic':assert np.array_equal(a.input_tokens.to_numpy(),b.input_tokens.to_numpy()),('Prompt token count mismatch',mid,task,arm)
   for (s,l),v in b.groupby(level=['split','language']):
    w=a.loc[v.index];pairs.append(dict(model=mid,task=task,arm=arm,split=s,language=l,n=len(v),free_accuracy=w.correct.mean(),alternative_accuracy=v.correct.mean(),free_strict=w.strict.mean(),alternative_strict=v.strict.mean(),free_cost=w.cost.mean(),alternative_cost=v.cost.mean(),changed_correct=int((w.correct!=v.correct).sum())))
 pd.DataFrame(pairs).to_csv(root/'matched_protocols.csv',index=False);ann=pd.DataFrame(ann);ann.sample(min(500,len(ann)),random_state=58).to_csv(root/'private_human_annotation_template.csv',index=False)
 # Compare budget outcomes on exactly matched free/constrained or localized samples.
 budgets=[]
 for (mid,task,arm),d in D.items():
  if arm not in ('constrained','arabic'):continue
  free=D[mid,task,'english'].set_index(KEY).loc[d.set_index(KEY).index].reset_index();langs,ca,te=arrays(free,aligned=True);_,cc,tt=arrays(d,aligned=True);b=budget(ca,.1);g=grid_for(b,len(langs),60);entry=dict(model=mid,task=task,arm=arm,languages=langs,b=b)
  for name,a,z in [('free',ca,te),('alternative',cc,tt)]:
   r=curve(z,g,1000,43,True);q=curve(a,g,1000,42,True);eq=np.full(len(langs),b);al=solve(q['utility'],g,len(langs)*b,floor=.99*q['utility'][:,np.searchsorted(g,b)].mean());entry[name]=dict(equal=val(r,g,eq),constrained_allocation=val(r,g,al))
  budgets.append(entry)
 atomic(root/'matched_protocol_budgets.json',budgets)

def audit_case(root,key,d,R=10000,B=5000,P=4999,F=500,steps=60,boot_orders=48,perm_orders=64):
 mid,task,arm=key;aligned=task!='tydi';langs,ca,te=arrays(d,aligned=aligned);L=len(langs);b=budget(ca,.1);g=grid_for(b,L,steps);eq=np.full(L,b);C=curve(ca,g,R,42,aligned);T=curve(te,g,R,43,aligned);A=approximation(ca,g);AT=approximation(te,g);j=np.searchsorted(g,b);folder=root/'analysis'/ (mid.replace('/','__')+'_'+task+'_'+arm);folder.mkdir(parents=True,exist_ok=True)
 # Output checkpoints keyed by experiment settings + source ledger hash.
 import scipy
 spec=dict(R=R,B=B,P=P,F=F,steps=steps,boot_orders=boot_orders,perm_orders=perm_orders,ledger=sha(d.to_csv(index=False).encode()),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__);sp=folder/'spec.json'
 if sp.exists():assert json.loads(sp.read_text())==spec,'Analysis configuration changed; choose new output directory'
 else:atomic(sp,spec)
 if (folder/'result.json').exists():return json.loads((folder/'result.json').read_text())
 al=policies(C['utility'],g,b,as_array(ca));al['aggregate_same_solver']=solve(A['utility'],g,L*b,floor=.99*A['utility'][:,j].mean());
 # Calibration-only uncertainty bands and nested refits, checkpoint per replicate.
 fp=folder/'refits.jsonl';prior=[json.loads(s) for s in fp.read_text().splitlines() if s.strip()] if fp.exists() else []
 for i in range(len(prior),F):
  rng=np.random.default_rng(80000+i);cc=resample(ca,aligned,rng);tt=resample(te,aligned,rng);cr=curve(cc,g,boot_orders,80001+i,aligned);a=solve(cr['utility'],g,L*b,floor=.99*cr['utility'][:,j].mean());tr=curve(tt,g,boot_orders,90001+i,aligned);e=val(tr,g,eq);v=val(tr,g,a);entry=dict(i=i,cal_curve=cr['utility'].tolist(),joint=deltas(v,e),credits=a.tolist())
  with fp.open('a') as f:f.write(json.dumps(entry)+'\n')
  prior.append(entry)
  if (i+1)%50==0:print(folder.name,'refit',i+1,'/',F,flush=True)
 boots=np.asarray([x['cal_curve'] for x in prior]);al['robust'],rb=robust_policy(C['utility'],boots,g,b)
 ev=val(T,g,eq);results={k:dict(test=val(T,g,a),calibration=val(C,g,a),delta=deltas(val(T,g,a),ev)) for k,a in al.items()}
 # Principal bootstrap family: empirical vs aggregate optimizer and vs equal; robust vs equal.
 contrasts=[('maxmin_99pct_mean','equal'),('maxmin_99pct_mean','aggregate_same_solver'),('robust','equal')];gg=np.unique(np.concatenate(list(al.values())));bp=folder/'fixed_bootstrap.jsonl';bo=[json.loads(s) for s in bp.read_text().splitlines() if s.strip()] if bp.exists() else []
 for i in range(len(bo),B):
  rng=np.random.default_rng(110000+i);tt=resample(te,aligned,rng);tr=curve(tt,gg,boot_orders,120000+i,aligned);v={k:val(tr,gg,al[k]) for k in {v for pair in contrasts for v in pair}};r=[deltas(v[x],v[y]) for x,y in contrasts];bo.append(r)
  with bp.open('a') as f:f.write(json.dumps(r)+'\n')
  if (i+1)%500==0:print(folder.name,'bootstrap',i+1,'/',B,flush=True)
 # Family-wise Bonferroni over 15 primary settings x 3 contrasts x 3 endpoints.
 alpha=.05/(15*len(contrasts)*3);vv=np.asarray(bo);ci={f'{x}_vs_{y}':dict(ci95=np.quantile(vv[:,i,:],[.025,.975],axis=0).tolist(),familywise_percentile=np.quantile(vv[:,i,:],[alpha/2,1-alpha/2],axis=0).tolist(),tail_resolution_warning=bool(B*alpha/2<10)) for i,(x,y) in enumerate(contrasts)}
 ci['maxmin_99pct_mean_vs_aggregate_same_solver']['primary_familywise_worst_ci']=np.quantile(vv[:,1,0],[.05/(2*15),1-.05/(2*15)]).tolist()
 # Fixed orders and costs -> admission probabilities per item; permutation statistic linear in labels.
 bg=np.unique([budget(ca,f) for f in FRACTIONS]);approx=approximation(te,bg)['utility'];weights=[];rng=np.random.default_rng(197);shared=ordered(len(te[0]),perm_orders,rng) if aligned else None
 for x in te:
  n=len(x);o=shared if aligned else ordered(n,perm_orders,rng);cs=np.cumsum(x[:,0].astype(int)[o],axis=1);weights.append(np.stack([np.bincount(o.ravel(),weights=(cs<=bb).ravel(),minlength=n)/(perm_orders*n) for bb in bg],axis=1))
 obs=np.array([x[:,1].astype(float)@w for x,w in zip(te,weights)]);stat=float(np.max(np.abs(obs-approx)));null={}
 for mode in ['global','within_cluster']:
  pp=folder/(mode+'_perm.jsonl');pv=[float(s) for s in pp.read_text().splitlines() if s.strip()] if pp.exists() else []
  for begin in range(len(pv),P,100):
   r=min(100,P-begin);rng=np.random.default_rng(200000+begin);maxstat=np.zeros(r)
   for l,(x,w) in enumerate(zip(te,weights)):
    y=x[:,1].astype(float);z=np.broadcast_to(y,(r,len(x))).copy();groups=[np.arange(len(x))] if mode=='global' else [np.flatnonzero(x[:,2]==v) for v in np.unique(x[:,2])]
    for ix in groups:
     if len(ix)>1:z[:,ix]=y[ix][ordered(len(ix),r,rng)]
    maxstat=np.maximum(maxstat,np.max(np.abs(z@w-approx[l]),axis=1))
   with pp.open('a') as f:f.writelines(str(float(v))+'\n' for v in maxstat)
   pv.extend(maxstat.tolist())
  null[mode]=dict(observed=stat,p_diagnostic=(1+sum(z>=stat-1e-12 for z in pv))/(P+1),null_quantiles=np.quantile(pv,[.025,.5,.975]).tolist(),note='Fixed MC admission weights; exchangeability diagnostic, not causal. Holm across 30 tests reported separately.')
 # Sensitivity: same optimizer and independent test, 3 budget levels, grid resolution, tariff, strict and official SQuAD EM, prospective reserve.
 sensitivity=[]
 def comparison(cc,tt,bb,gg,tag,mode='actual'):
  cr=curve(cc,gg,R,42,aligned,mode);tr=curve(tt,gg,R,43,aligned,mode);ap=approximation(cc,gg);j0=np.searchsorted(gg,bb);aa={'equal':np.full(L,bb),'replay':solve(cr['utility'],gg,L*bb,floor=.99*cr['utility'][:,j0].mean())}
  if mode=='actual':aa['aggregate']=solve(ap['utility'],gg,L*bb,floor=.99*ap['utility'][:,j0].mean())
  e=val(tr,gg,aa['equal']);sensitivity.append(dict(scenario=tag,budget=bb,policies={k:dict(test=val(tr,gg,x),delta=deltas(val(tr,gg,x),e)) for k,x in aa.items()}))
 for f in POLICY_FRACTIONS:
  bb=budget(ca,f);comparison(ca,te,bb,grid_for(bb,L,steps),f'budget_{f}')
 for st in [30,120]:comparison(ca,te,b,grid_for(b,L,st),f'grid_{st}')
 for ratio in [1,2,5,8]:
  dd=d.copy();dd['alt']=dd.input_tokens+ratio*dd.output_tokens;_,cc,tt=arrays(dd,'alt',aligned=aligned);comparison(cc,tt,b,g,f'input_output_1_{ratio}')
 for pr in ['delivered']+(['squad_em'] if task!='xnli' else []):
  _,cc,tt=arrays(d,predicate=pr,aligned=aligned);comparison(cc,tt,b,g,pr)
 for met in ['codepoints','bytes','flat']:
  dd=d.copy();scale=dd[dd.split=='calibration'].cost.mean()/dd[dd.split=='calibration'][met].mean();dd['alt']=np.maximum(1,np.rint(dd[met]*scale)).astype(int);_,cc,tt=arrays(dd,'alt',aligned=aligned);comparison(cc,tt,b,g,met)
 comparison(ca,te,b,g,'reserve','reserve')
 # Calibration-only repeated cluster subsamples; test split never selected/tuned.
 calibration_subsamples=[]
 for seed in [42,73,101,131,181]:
  rng=np.random.default_rng(seed)
  def pick(x):
   c=x[:,2];u=np.unique(c);chosen=rng.choice(u,max(1,math.ceil(.8*len(u))),replace=False);return np.flatnonzero(np.isin(c,chosen))
  if aligned:
   ii=pick(ca[0]);cc=[x[ii] for x in ca]
  else:cc=[x[pick(x)] for x in ca]
  # Fixed absolute budget on a smaller calibration workload: sensitivity only, not independent split validation.
  cr=curve(cc,g,R,seed,aligned);aa=solve(cr['utility'],g,L*b,floor=.99*cr['utility'][:,j].mean());calibration_subsamples.append(dict(seed=seed,retained=[len(x) for x in cc],test=val(T,g,aa),delta=deltas(val(T,g,aa),ev)))
 frontier=[];opt=float(C['utility'][np.arange(L),np.searchsorted(g,al['utilitarian'])].mean())
 for f in [0,.75,.9,.95,.99,1.]:
  aa=solve(C['utility'],g,L*b,floor=f*opt);frontier.append(dict(fraction_of_calibration_optimum=f,calibration=val(C,g,aa),test=val(T,g,aa)))
 populations=[]
 for pop in [1+np.arange(L)%3,1+np.arange(L)[::-1]%3]:
  total=int(pop.sum()*b);pg=np.unique(np.r_[np.linspace(0,total,steps+1,dtype=int),b,total]);cr=curve(ca,pg,R,42,aligned);tr=curve(te,pg,R,43,aligned);jj=np.searchsorted(pg,b);aa=solve(cr['utility'],pg,total,floor=.99*np.average(cr['utility'][:,jj],weights=pop),weights=pop,population=pop)
  base=val(tr,pg,eq);q=val(tr,pg,aa);populations.append(dict(pop=pop.tolist(),weighted_budget=int(pop@aa),total=total,base_weighted_mean=float(np.average(base['utility'],weights=pop)),policy_weighted_mean=float(np.average(q['utility'],weights=pop)),test=q,delta_worst=q['worst']-base['worst']))
 # Ex-post ordering/skip sensitivities at equal credits; not deployable policies.
 rng=np.random.default_rng(43);shared=ordered(len(te[0]),min(R,1000),rng) if aligned else None;order_diag=[]
 for l,x in zip(langs,te):
  c=x[:,0].astype(int);y=x[:,1].astype(int);n=len(x);o=shared if aligned else ordered(n,min(R,1000),rng);rem=np.full(len(o),b);ss=np.zeros(len(o))
  for k in range(n):
   ii=o[:,k];take=rem>=c[ii];rem-=c[ii]*take;ss+=y[ii]*take
  def order_u(ix):return float(np.sum(y[ix]*(np.cumsum(c[ix])<=b))/n)
  order_diag.append(dict(language=l,skip=float(ss.mean()/n),short_first=order_u(np.argsort(c,kind='stable')),long_first=order_u(np.argsort(-c,kind='stable'))))
 convergence=[]
 for r in [250,1000,R]:
  if r<=R:convergence.append(dict(orders=r,equal=val(curve(te,g,r,43,aligned),g,eq)))
 # Published tariffs are illustrative price schedules applied to local token ledgers, not actual bills.
 price=[]
 for name,pi,po in [('gpt-4.1-mini_snapshot',.40,1.60),('gpt-6.1-sol_snapshot',1.,5.)]:
  for s in ['calibration','test']:
   for l,v in d[d.split==s].groupby('language'):
    cost=float((pi*v.input_tokens+po*v.output_tokens).sum()/1e6);price.append(dict(schedule=name,split=s,language=l,usd_counterfactual_full=cost,usd_per_correct=cost/v.correct.sum() if v.correct.sum() else None))
 result=dict(key=list(key),languages=langs,b=b,baseline=ev,policies=results,robust_band=rb,intervals=ci,refit_quantiles=np.quantile([v['joint'] for v in prior],[.025,.5,.975],axis=0).tolist(),permutations=null,sensitivity=sensitivity,calibration_subsamples=calibration_subsamples,frontier=frontier,populations=populations,ordering=order_diag,convergence=convergence,funding=funding_compare(ca,te,b,R,aligned,42),curves=dict(grid=g.tolist(),replay={k:v.tolist() for k,v in T.items()},aggregate={k:v.tolist() for k,v in AT.items()},max_abs_error=float(np.max(np.abs(T['utility']-AT['utility'])))),prices=price)
 atomic(folder/'result.json',result);return result

def analyze_all(root,base,rep,config,checkpoint=None):
 D,sens=build(root,base,rep,config['n_ty'],config['n_con']);paired_and_annotation(root,D);cases=[k for k in D if k[2]=='english'];expected={(m,t,'english') for m in OLD+NEW for t in ['xnli','xquad','tydi']}|{(m,t,'arabic') for m in OLD+NEW for t in ['xnli','xquad']}|{(m,'xnli','constrained') for m in OLD+NEW}|{(m,t,a) for m in NEW for t in ['xnli','xquad'] for a in ['cap_english','cap_arabic']};assert set(D)==expected,('Missing or unexpected arms',expected-set(D),set(D)-expected)
 # Preserve and rescore the prior 3360 matched cap-sensitivity outputs; never overwrite source data.
 ss=[]
 for (m,t,a),(d,meta) in sens.items():
  old=D[m,t,a].set_index(KEY).loc[d.set_index(KEY).index].reset_index();d=d.copy();d['new_correct']=[metrics(t,r.answer,read_gold(r.gold),int(r.truncated))['correct'] for r in d.itertuples()];d['old_correct']=old.correct.to_numpy();d['old_cost']=old.cost.to_numpy()
  for (sp,l),v in d.groupby(['split','language']):ss.append(dict(model=m,task=t,arm=a,split=sp,language=l,n=len(v),old_correct=v.old_correct.mean(),new_correct=v.new_correct.mean(),old_cost=v.old_cost.mean(),new_cost=v.cost.mean(),changed_correct=int((v.new_correct!=v.old_correct).sum())))
 pd.DataFrame(ss).to_csv(root/'prior_cap_sensitivity.csv',index=False)
 summary=[]
 for k in sorted(cases):
  print('ANALYSIS',k,flush=True);r=audit_case(root,k,D[k],**config['stats']);
  for p,v in r['policies'].items():summary.append(dict(model=k[0],task=k[1],policy=p,worst=v['test']['worst'],mean=v['test']['mean'],risk=v['test']['risk_max'],delta_worst=v['delta'][0],delta_worst_pp=100*v['delta'][0],delta_mean=v['delta'][1],delta_risk=v['delta'][2],harmed_groups=sum(x<y-1e-10 for x,y in zip(v['test']['utility'],r['baseline']['utility']))))
  pd.DataFrame(summary).to_csv(root/'policy_summary.csv',index=False)
  if checkpoint:checkpoint()
 # Same task model transfer and same model task transfer; shared languages and source-only fit.
 transfers=[];allr=[]
 for k in sorted(cases):
  r=json.loads((root/'analysis'/(k[0].replace('/','__')+'_'+k[1]+'_'+k[2])/'result.json').read_text());allr.append((k,r))
 # Holm-adjust diagnostic p values, independent of dependence between tests.
 ps=sorted([(r['permutations'][mode]['p_diagnostic'],k,mode) for k,r in allr for mode in ['global','within_cluster']],key=lambda v:v[0]);last=0;adjust=[]
 for i,(p,k,mode) in enumerate(ps):
  last=max(last,min(1.,p*(len(ps)-i)));adjust.append(dict(model=k[0],task=k[1],mode=mode,p=p,holm=last))
 pd.DataFrame(adjust).to_csv(root/'permutation_holm.csv',index=False)
 for src,dst in itertools.permutations(sorted(cases),2):
  if not (src[0]==dst[0] or src[1]==dst[1]):continue
  sl,sc,_=arrays(D[src],aligned=src[1]!='tydi');tl,_,tt=arrays(D[dst],aligned=dst[1]!='tydi');common=sorted(set(sl)&set(tl));cc=[sc[sl.index(l)] for l in common];te=[tt[tl.index(l)] for l in common];L=len(common);b=budget(cc,.1);g=grid_for(b,L,config['stats']['steps']);cr=curve(cc,g,config['stats']['R'],42,src[1]!='tydi');aa=solve(cr['utility'],g,L*b,floor=.99*cr['utility'][:,np.searchsorted(g,b)].mean());factor=len(te[0])/len(cc[0]);target_a=np.floor(aa*factor).astype(int);target_b=int(np.floor(b*factor));eq=np.full(L,target_b);excess=max(0,int(target_a.sum()-L*target_b));
  if excess:target_a[np.argmax(target_a)]-=excess
  tg=np.unique(np.r_[target_a,eq]);tr=curve(te,tg,config['stats']['R'],43,dst[1]!='tydi');transfers.append(dict(source=list(src),target=list(dst),languages=common,source_budget=b,target_budget=target_b,per_item_rescale=factor,test=val(tr,tg,target_a),delta=deltas(val(tr,tg,target_a),val(tr,tg,eq))))
 atomic(root/'transfer.json',transfers)
 supported={'meta-llama/Llama-3.1-8B-Instruct':set('en de fr it pt hi es th'.split()),'HuggingFaceTB/SmolLM3-3B':set('en fr es de it pt'.split())};supp=[]
 for k in sorted(cases):
  if k[0] not in supported:continue
  langs,ca,te=arrays(D[k],aligned=k[1]!='tydi');ix=[i for i,l in enumerate(langs) if l in supported[k[0]]];entry=dict(model=k[0],task=k[1],supported_languages=[langs[i] for i in ix],excluded=[l for l in langs if l not in supported[k[0]]]);
  if len(ix)>=2:
   ca=[ca[i] for i in ix];te=[te[i] for i in ix];b=budget(ca,.1);g=grid_for(b,len(ix),config['stats']['steps']);cr=curve(ca,g,config['stats']['R'],42,k[1]!='tydi');tr=curve(te,g,config['stats']['R'],43,k[1]!='tydi');eq=np.full(len(ix),b);aa=solve(cr['utility'],g,len(ix)*b,floor=.99*cr['utility'][:,np.searchsorted(g,b)].mean());entry.update(equal=val(tr,g,eq),policy=val(tr,g,aa),delta=deltas(val(tr,g,aa),val(tr,g,eq)))
  else:entry['status']='Fewer than two declared supported languages; no fairness comparison.'
  supp.append(entry)
 atomic(root/'supported_language_sensitivity.json',supp)
 atomic(root/'analysis_complete.json',dict(cases=15,settings=config['stats'],note='Human annotations not performed; mathematical priority and manuscripts require human review.'))
