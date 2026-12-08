import argparse,json,sys,re
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('paper',type=Path);p.add_argument('--out',type=Path,default=Path('.'));p.add_argument('--code',type=Path);a=p.parse_args();R=a.root;P=a.paper;O=a.out;O.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(a.code or R/'code'))
from analysis import arrays,curve,val,deltas, resample,solve,approximation,budget
from full_audit import grid_for
D=pd.read_csv(R/'scored_ledger.csv',dtype={'item_id':str,'cluster_id':str},keep_default_na=False);D=D[D.arm=='english'].copy();assert len(D)==61000
models=['Qwen/Qwen3-4B','Qwen/Qwen2.5-1.5B-Instruct','Qwen/Qwen2.5-7B-Instruct','HuggingFaceTB/SmolLM3-3B','meta-llama/Llama-3.1-8B-Instruct'];tasks=['xnli','xquad','tydi'];short=['Qwen3-4B','Qwen2.5-1.5B','Qwen2.5-7B','SmolLM3-3B','Llama-3.1-8B']; rs={tuple(r['key'][:2]):(r,f.parent) for f in (R/'analysis').glob('*/result.json') for r in [json.loads(f.read_text())]}; assert len(rs)==15
# compare all table cells numerically at printed precision, including sign and interval.
def rows(name):return [[x.strip() for x in l.split('&')] for l in (P/name).read_text().splitlines() if l.strip().endswith(r'\\') and '&' in l]
def same(a,b,precision=2):
 if isinstance(b,str):assert a.replace(r'\_','_').replace(' \\', '').strip()==b,(a,b);return
 a=a.replace(r'\\','').strip(); assert abs(float(a)-b)<=.5*10**-precision+1e-9,(a,b)
num=0; summ=[]; stats=[]; leave=[]; checks=[]; pvalues=[]
accuracy=rows('accuracy.tex');primary=rows('primary.tex');risk=rows('riskfund.tex');matched=rows('constrained.tex');assert len(accuracy)==len(primary)==len(risk)==15 and len(matched)==5
for mi,m in enumerate(models):
 for ti,t in enumerate(tasks):
  i=3*mi+ti;r,folder=rs[m,t];d=D[(D.model==m)&(D.task==t)];v=d[d.split=='test'];b=r['b'];g=np.array(r['curves']['grid']);langs,ca,te=arrays(d,aligned=t!='tydi');assert langs==r['languages'];assert budget(ca,.1)==b
  # Recreate all 10,000-order calibration/test grids and compare utility, risk, coverage and spend.
  T=curve(te,g,10000,43,t!='tydi');C=curve(ca,g,10000,42,t!='tydi');A=approximation(te,g)
  for k in T:np.testing.assert_allclose(T[k],r['curves']['replay'][k],rtol=0,atol=1e-9)
  for k in A:np.testing.assert_allclose(A[k],r['curves']['aggregate'][k],rtol=0,atol=1e-9)
  for name,pol in r['policies'].items():
   for label,cur in [('test',T),('calibration',C)]:
    orig=pol[label];new=val(cur,g,orig['credits']);assert sum(orig['credits'])<=len(langs)*b
    for k in ['utility','worst','mean','risk_max','risk_mean','spend']:np.testing.assert_allclose(new[k],orig[k],rtol=0,atol=1e-9)
  eq=r['baseline'];fair=r['policies']['maxmin_99pct_mean'];delta=fair['delta'];ci=r['intervals']['maxmin_99pct_mean_vs_equal']['familywise_percentile'];harm=sum(np.array(fair['test']['utility'])<np.array(eq['utility'])-1e-10)
  ar=accuracy[i];pr=primary[i];rr=risk[i];assert all(x[0]==short[mi] and x[1]=={'xnli':'XNLI','xquad':'XQuAD','tydi':'TyDiQA'}[t] for x in [ar,pr,rr]);
  for x,k in zip(ar[2:],['correct','strict','delivered','truncated','squad_em','squad_f1']):
   if t=='xnli' and k.startswith('squad'):assert x.replace(r'\\','').strip()=='--'
   else:same(x,100*pd.to_numeric(v[k]).mean());num+=1
  for x,y in zip(pr[2:5],[eq['worst'],fair['test']['worst'],delta[0]]):same(x,y*100);num+=1
  for x,y in zip(pr[5].strip('[]').split(','),[ci[0][0],ci[1][0]]):same(x,100*y);num+=1
  same(pr[6],100*delta[1]);same(pr[7],harm,0);num+=2
  f=next(x for x in r['funding'] if x['method']=='replay' and x['target'] not in [.25,.5]);risk025=next(x for x in r['sensitivity'] if x['scenario']=='budget_0.025')['policies']['equal']['test']['risk_max'];
  for x,y in zip(rr[2:],[np.max(abs(T['utility']-A['utility'])),np.max(abs(T['zero']-A['zero'])),risk025,f['topup']/(b*len(langs)),f['target'],f['test']['worst']]):same(x,y*100);num+=1
  for row in rows('policies_'+t+'.tex'):
   name=row[0].replace(r'\_','_'); vv=r['policies'][name]['test'];x,y=row[mi+1].replace(r'\\','').split('/');same(x,100*vv['worst']);same(y,100*vv['mean']);num+=2
  bo=np.array([json.loads(l) for l in (folder/'fixed_bootstrap.jsonl').read_text().splitlines()]);rf=[json.loads(l) for l in (folder/'refits.jsonl').read_text().splitlines()]; assert bo.shape==(5000,3,3) and len(rf)==500 and [v['i'] for v in rf]==list(range(500));assert np.isfinite(bo).all();
  names=list(r['intervals']);q=np.quantile(bo,[.05/270,1-.05/270],axis=0);nom=np.quantile(bo,[.025,.975],axis=0)
  for j,name in enumerate(names):np.testing.assert_allclose(q[:,j],r['intervals'][name]['familywise_percentile']);np.testing.assert_allclose(nom[:,j],r['intervals'][name]['ci95'])
  np.testing.assert_allclose(np.quantile(bo[:,1,0],[.05/30,1-.05/30]),r['intervals'][names[1]]['primary_familywise_worst_ci']);np.testing.assert_allclose(np.quantile([x['joint'] for x in rf],[.025,.5,.975],axis=0),r['refit_quantiles']);
  # Verify three fixed-policy replicates at spaced indices directly, and three nested refits.
  al={k:np.array(v['test']['credits']) for k,v in r['policies'].items()};gg=np.unique(np.concatenate(list(al.values())));pairs=[('maxmin_99pct_mean','equal'),('maxmin_99pct_mean','aggregate_same_solver'),('robust','equal')]
  for j in [0,2499,4999]:
   tt=resample(te,t!='tydi',np.random.default_rng(110000+j));tr=curve(tt,gg,48,120000+j,t!='tydi');vs={k:val(tr,gg,x) for k,x in al.items()};np.testing.assert_allclose([deltas(vs[x],vs[y]) for x,y in pairs],bo[j],atol=1e-12);checks.append((m,t,'bootstrap',j))
  for j in [0,249,499]:
   rng=np.random.default_rng(80000+j);cc=resample(ca,t!='tydi',rng);tt=resample(te,t!='tydi',rng);cr=curve(cc,g,48,80001+j,t!='tydi');np.testing.assert_allclose(cr['utility'],rf[j]['cal_curve']);aa=np.array(rf[j]['credits']);jj=np.searchsorted(g,b);tr=curve(tt,g,48,90001+j,t!='tydi');np.testing.assert_allclose(deltas(val(tr,g,aa),val(tr,g,np.full(len(langs),b))),rf[j]['joint']);assert aa.sum()<=len(langs)*b; assert cr['utility'][np.arange(len(langs)),np.searchsorted(g,aa)].mean()>=.99*cr['utility'][:,jj].mean()-1e-8
   # Solver versions may choose different tied allocations; check objective independently.
   sol=solve(cr['utility'],g,len(langs)*b,floor=.99*cr['utility'][:,jj].mean());u=cr['utility'][np.arange(len(langs)),np.searchsorted(g,aa)];w=cr['utility'][np.arange(len(langs)),np.searchsorted(g,sol)];assert abs(u.min()-w.min())<1e-7 and abs(u.mean()-w.mean())<1e-7,(m,t,j,u.min(),w.min());checks.append((m,t,'refit',j))
  for mode in ['global','within_cluster']:
   pv=np.array([float(l) for l in (folder/(mode+'_perm.jsonl')).read_text().splitlines()]);assert len(pv)==4999 and np.isfinite(pv).all();ob=r['permutations'][mode]['observed'];pp=(1+sum(pv>=ob-1e-12))/5000;assert pp==r['permutations'][mode]['p_diagnostic'];np.testing.assert_allclose(np.quantile(pv,[.025,.5,.975]),r['permutations'][mode]['null_quantiles']);pvalues.append((m,t,mode,pp))
  # Leave-one-calibration-article-out: no target fitting, absolute original fund, archived full test grid.
  if t=='xquad':
   for cl in sorted(set(ca[0][:,2])):
    cc=[x[x[:,2]!=cl] for x in ca];cr=curve(cc,g,2000,42,True);jj=np.searchsorted(g,b);sol=solve(cr['utility'],g,len(langs)*b,floor=.99*cr['utility'][:,jj].mean());test=val(T,g,sol);leave.append(dict(model=m,removed_cluster=cl,n_cal=len(cc[0]),delta_worst=test['worst']-eq['worst'],delta_mean=test['mean']-eq['mean'],retained_mean=test['mean']/eq['mean'],changed_groups=sum(sol!=al['maxmin_99pct_mean'])))
  stats.append(dict(model=m,task=t,nominal_lower=nom[0,0,0],adjusted_lower=q[0,0,0],refit_lower=r['refit_quantiles'][0][0],refit_positive=np.mean([x['joint'][0]>0 for x in rf]),refit_welfare_positive=np.mean([x['joint'][1]>=0 for x in rf]),cal_subsample_positive=sum(x['delta'][0]>0 for x in r['calibration_subsamples']),primary_delta=delta[0],mean_ratio=fair['test']['mean']/eq['mean'],max_mc_worst_delta=max(abs(x['equal']['worst']-eq['worst']) for x in r['convergence'])))
  summ.append(dict(model=m,task=t,delta_worst=delta[0],delta_mean=delta[1],delta_risk=delta[2],harm=harm,mean_ratio=fair['test']['mean']/eq['mean'],aggregate_same=al['aggregate_same_solver'].tolist()==al['maxmin_99pct_mean'].tolist(),noharm_equal=al['no_harm_calibration'].tolist()==al['equal'].tolist(),robust_equal=al['robust'].tolist()==al['equal'].tolist(),ratio=max(eq['utility'])/min(eq['utility']),u_error=np.max(abs(T['utility']-A['utility'])),z_error=np.max(abs(T['zero']-A['zero'])),z_primary_error=np.max(abs(T['zero'][:,np.searchsorted(g,b)]-A['zero'][:,np.searchsorted(g,b)])),risk025=risk025,topup=f['topup']/(b*len(langs)),topup_attained=f['test']['worst']>=f['target'],infeasible25=next(x['ceiling_infeasible'] for x in r['funding'] if x['method']=='replay' and x['target']==.25),infeasible50=next(x['ceiling_infeasible'] for x in r['funding'] if x['method']=='replay' and x['target']==.5)))
  print('PASS',m,t,'table, curves, policies, replicate summaries, sampled re-execution',flush=True)
# matched table recompute from original matched protocol records, independently join from full scored ledger
DD=pd.read_csv(R/'scored_ledger.csv',dtype={'item_id':str,'cluster_id':str},keep_default_na=False); 
for mi,m in enumerate(models):
 v=DD[(DD.model==m)&(DD.task=='xnli')&(DD.split=='test')];x=v[v.arm=='english'];y=v[v.arm=='constrained'];z=x.merge(y,on=['language','item_id'],suffixes=('_free','_alt'),validate='one_to_one');assert len(z)==750
 for j,k in enumerate(['correct_free','correct_alt','strict_free','strict_alt','cost_free','cost_alt']):same(matched[mi][j+1],z[k].mean()*(100 if j<4 else 1),2 if j<4 else 1);num+=1
pvalues.sort(key=lambda x:x[-1]);pval=pd.read_csv(R/'permutation_holm.csv');last=0
for i,(m,t,mode,pv) in enumerate(pvalues):
 last=max(last,min(1,pv*(30-i)));q=pval[(pval.model==m)&(pval.task==t)&(pval['mode']==mode)].iloc[0];assert abs(q.p-pv)<1e-12 and abs(q.holm-last)<1e-12
pd.DataFrame(summ).to_csv(O/'numerical_summary.csv',index=False);pd.DataFrame(stats).to_csv(O/'statistical_summary.csv',index=False);pd.DataFrame(leave).to_csv(O/'xquad_leave_one_article.csv',index=False);pd.DataFrame(checks,columns=['model','task','type','index']).to_csv(O/'sampled_reexecution.csv',index=False);print('TABLE NUMERIC CELLS:',num,'REEXECUTED:',len(checks),'LOO:',len(leave),flush=True)
