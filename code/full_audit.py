"""Complete offline audit of fresh aligned model outputs. No billing or human-study claims."""
import argparse,csv,json,hashlib,itertools
from pathlib import Path
import numpy as np
from runner import data_for,XNLI,XQUAD,sha
from evaluate import solve,policies,assess,topup,auc_identity
from meter_audit import build,analyze as meter_analyze

FRACTIONS=np.array([.005,.01,.025,.05,.1,.25,.5,1.])
POLICY_FRACTIONS=(.025,.1,.5)
PRIMARY=.1
SEED=42

def orders(n,r,seed):
    rng=np.random.default_rng(seed)
    return np.array([rng.permutation(n) for _ in range(r)])

def prefixes(c,y,o,reservation=None,skip=False):
    """Build breakpoints for stop replay; prospective requires reservation before call."""
    if skip: raise ValueError('skip needs explicit budgets')
    costs=np.cumsum(c[:,o],axis=-1)
    success=np.cumsum(y[:,o],axis=-1)
    if reservation is None: need=costs
    else:
        if np.any(reservation<c): raise ValueError('reservation less than actual cost')
        prior=np.concatenate([np.zeros_like(costs[...,:1]),costs[...,:-1]],axis=-1)
        need=np.maximum.accumulate(prior+reservation[:,o],axis=-1)
    return need,success,costs

def replay(c,y,grid,o,reservation=None,skip=False):
    c=np.asarray(c);y=np.asarray(y);grid=np.asarray(grid)
    L,N=c.shape; R=len(o); G=len(grid)
    if skip:
        utility=np.zeros((L,G));zero=utility.copy();spend=utility.copy();count=utility.copy()
        for l in range(L):
            rem=np.broadcast_to(grid,(R,G)).copy();s=np.zeros_like(rem);k=np.zeros_like(rem)
            for j in range(N):
                ids=o[:,j];cost=c[l,ids,None]; req=cost if reservation is None else reservation[l,ids,None]
                take=rem>=req;rem-=cost*take;s+=y[l,ids,None]*take;k+=take
            utility[l]=s.mean(0)/N;zero[l]=(s==0).mean(0);spend[l]=(grid-rem).mean(0);count[l]=k.mean(0)/N
        return dict(utility=utility,zero=zero,spend=spend,coverage=count)
    need,success,costs=prefixes(c,y,o,reservation)
    utility=np.zeros((L,G));zero=utility.copy();spend=utility.copy();coverage=utility.copy()
    for l in range(L):
        idx=np.array([np.searchsorted(a,grid,side='right') for a in need[l]])
        s=np.take_along_axis(np.c_[np.zeros(R,dtype=int),success[l]],idx,axis=1)
        p=np.take_along_axis(np.c_[np.zeros(R,dtype=int),costs[l]],idx,axis=1)
        utility[l]=s.mean(0)/N;zero[l]=(s==0).mean(0);spend[l]=p.mean(0);coverage[l]=idx.mean(0)/N
    return dict(utility=utility,zero=zero,spend=spend,coverage=coverage)

def evaluated(r,grid,a,pop=None):
    a=np.asarray(a);idx=np.searchsorted(grid,a);assert np.array_equal(np.asarray(grid)[idx],a)
    L=len(a); v=r['utility'][np.arange(L),idx]; z=r['zero'][np.arange(L),idx]; s=r['spend'][np.arange(L),idx]; cov=r['coverage'][np.arange(L),idx]
    w=np.ones(L,dtype=int) if pop is None else np.asarray(pop)
    return dict(credits=a.tolist(),reserved=int(w@a),utility=v.tolist(),worst=float(v.min()),worst_indices=np.flatnonzero(np.isclose(v,v.min(),atol=1e-12,rtol=0)).tolist(),mean=float(np.average(v,weights=w)),gap=float(np.ptp(v)),zero_success_risk=z.tolist(),expected_spend=s.tolist(),weighted_total_expected_spend=float(w@s),coverage=cov.tolist(),unspent=(a-s).tolist())

def grid_for(b,L,steps=60):return np.unique(np.r_[np.linspace(0,b*L,steps+1,dtype=int),b,b*L])

def budget_from(c,f):return max(1,int(round(c.mean()*c.shape[1]*f)))

def dataset_ledger(path,root):
    m=json.loads(path.read_text());task=m['task'];n=m['n']
    if n<200 or not m['complete'] or m['rows']!=m['expected']: return None
    tasks,hashes=data_for(task,root,n,m['seed'])
    if hashes!=m['hashes']:raise ValueError(f'data hashes differ: {path}')
    with (path.parent/'raw.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    langs=XNLI if task=='xnli' else XQUAD
    if len(rows)!=m['expected'] or m['expected']!=2*n*len(langs): raise ValueError('invalid row count')
    prompts={(r['split'],r['language'],r['item_id']):r['prompt'] for r in tasks}
    gold={(r['split'],r['language'],r['item_id']):r['gold'] for r in tasks}
    source_clusters={(r['split'],r['language'],r['item_id']):r['cluster_id'] for r in tasks}
    by={(r['split'],r['language'],r['item_id']):r for r in rows}
    if len(by)!=len(rows):raise ValueError('duplicate keys')
    if set(by)!=set(source_clusters) or any(str(source_clusters[k])!=by[k]['cluster_id'] for k in by):raise ValueError('cluster or alignment mismatch')
    meter=build(rows,prompts,langs); raw={}; clusters={}; summaries={}
    for split in ('calibration','test'):
        ids=sorted({i for s,l,i in prompts if s==split}); clusters[split]=np.array([by[split,'en',i]['cluster_id'] for i in ids])
        if len(ids)!=n: raise ValueError('unequal item count')
        a=[];summ=[]
        for l in langs:
            zz=[]; f1=[]; invalid=[]; trunc=[]
            for i in ids:
                r=by[split,l,i]; ni,no,ok,v,t=[int(r[x]) for x in ('input_tokens','output_tokens','correct','valid','truncated')]
                if ni<1 or no<1 or no>m['max_new_tokens']: raise ValueError('invalid token count')
                # recompute outcome independently; never remove model failures
                from runner import score
                score2=score(task,r['answer'],gold[split,l,i]);
                if ok!=score2['correct'] or v!=score2['valid']:raise ValueError('scoring mismatch')
                zz.append([ni,no,ok,ok*v*(1-t)]);invalid.append(1-v);trunc.append(t)
                if score2['char_f1'] is not None:f1.append(score2['char_f1'])
            a.append(zz);summ.append(dict(language=l,invalid_rate=float(np.mean(invalid)),truncation_rate=float(np.mean(trunc)),char_f1=float(np.mean(f1)) if f1 else None))
        raw[split]=np.array(a,dtype=int);summaries[split]=summ
    return dict(meta=m,langs=list(langs),raw=raw,meter=meter,clusters=clusters,summaries=summaries,name=path.parent.name)

def policy_audit(ca,te,b,oc,ot,steps=60,res_ca=None,res_te=None):
    L=len(ca);g=grid_for(b,L,steps); cr=replay(ca[:,:,0],ca[:,:,1],g,oc,res_ca);tr=replay(te[:,:,0],te[:,:,1],g,ot,res_te)
    al=policies(cr['utility'],g,b,ca);out={}
    for k,a in al.items():out[k]=dict(calibration=evaluated(cr,g,a),test=evaluated(tr,g,a))
    eq=out['equal']['test']; opt=out['utilitarian']['calibration']['mean'];opt_t=out['utilitarian']['test']['mean']
    for k,v in out.items():
        t=v['test'];v['delta_worst']=t['worst']-eq['worst'];v['delta_mean']=t['mean']-eq['mean'];v['heldout_harmed_groups']=int(np.sum(np.array(t['utility'])<np.array(eq['utility'])-1e-10));v['calibration_price_of_fairness']=(opt-v['calibration']['mean'])/opt if opt else None;v['heldout_welfare_gap']=(opt_t-t['mean'])/opt_t if opt_t else None
    return dict(b=b,grid=g.tolist(),policies=out),al

def funding(ca,te,b,oc,ot,steps=120):
    L=len(ca); maximum=max(b,int(ca[:,:,0].sum(1).max()),int(te[:,:,0].sum(1).max()));g=np.unique(np.r_[np.linspace(0,maximum,steps+1,dtype=int),b,maximum])
    cr=replay(ca[:,:,0],ca[:,:,1],g,oc);tr=replay(te[:,:,0],te[:,:,1],g,ot);base=cr['utility'][:,np.searchsorted(g,b)]; ceiling=ca[:,:,1].mean(1);out=[]
    for target in sorted(set([.25,.5,.75,float(base.max())])):
        structural=bool(np.any(ceiling<target-1e-12));a=[]
        if not structural:
            for row in cr['utility']:
                ix=np.searchsorted(row,target-1e-12)
                if ix==len(g): break
                a.append(max(b,int(g[ix])))
        out.append(dict(target=target,structural_infeasible_on_calibration=structural,grid_feasible=len(a)==L,additional_credits=int(sum(a)-L*b) if len(a)==L else None,heldout=evaluated(tr,g,a) if len(a)==L else None))
    return dict(ceiling_calibration=ceiling.tolist(),ceiling_test=te[:,:,1].mean(1).tolist(),targets=out)

def bootstrap_fixed(te,clusters,alloc,nboot=1000,repeats=24,seed=42):
    """Aligned cluster resampling; conditional on fitted policy, fixed absolute budget.
    Cluster resampling can change workload length; report fraction of resampled items."""
    rng=np.random.default_rng(seed); unique=np.unique(clusters); groups=[np.flatnonzero(clusters==g) for g in unique];g=np.unique(np.concatenate(list(alloc.values())));stats={k:[] for k in alloc if k!='equal'}
    if len(unique)<2:return {'status':'too few clusters','clusters':int(len(unique))}
    for _ in range(nboot):
        ix=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]);x=te[:,ix];o=orders(len(ix),repeats,int(rng.integers(0,2**31-1)))
        r=replay(x[:,:,0],x[:,:,1],g,o);e=evaluated(r,g,alloc['equal'])
        for k in stats:
            t=evaluated(r,g,alloc[k]);stats[k].append([t['worst']-e['worst'],t['mean']-e['mean']])
    alpha=.05/max(1,2*len(stats))
    intervals={k:dict(delta_worst_95ci=np.quantile(v,[.025,.975],axis=0)[:,0].tolist(),delta_mean_95ci=np.quantile(v,[.025,.975],axis=0)[:,1].tolist(),bonferroni_worst_ci=np.quantile(v,[alpha/2,1-alpha/2],axis=0)[:,0].tolist(),bonferroni_mean_ci=np.quantile(v,[alpha/2,1-alpha/2],axis=0)[:,1].tolist()) for k,v in stats.items()}
    return {'clusters':len(unique),'replicates':nboot,'orders_per_replicate':repeats,'conditional_on_calibration':True,'intervals':intervals,'note':'Percentile bootstrap on aligned clusters; approximate Bonferroni intervals for two endpoints across all policy contrasts within one run; no p-values inferred from non-smooth minimum statistic.'}

def calibration_stability(ca,te,clusters,test_clusters,b,ot,steps=60,nboot=20,repeats=48,seed=73):
    """Joint independent resampling of calibration and test clusters, refitting each policy.
    Small refit count is a sensitivity analysis, not a precise 95% interval."""
    rng=np.random.default_rng(seed); gs=[np.flatnonzero(clusters==g) for g in np.unique(clusters)]; ts=[np.flatnonzero(test_clusters==g) for g in np.unique(test_clusters)];L=len(ca);grid=grid_for(b,L,steps);rt=replay(te[:,:,0],te[:,:,1],grid,ot);eq=evaluated(rt,grid,np.full(L,b));vals=[];aa=[];joint=[]
    if min(len(gs),len(ts))<2:return {'status':'too few clusters'}
    for _ in range(nboot):
        ix=np.concatenate([gs[j] for j in rng.integers(0,len(gs),len(gs))]);d=ca[:,ix];o=orders(len(ix),repeats,int(rng.integers(2**31-1)));u=replay(d[:,:,0],d[:,:,1],grid,o)['utility'];base=u[:,np.searchsorted(grid,b)];a=solve(u,grid,L*b,floor=.99*base.mean());x=evaluated(rt,grid,a);aa.append(a.tolist());vals.append([x['worst']-eq['worst'],x['mean']-eq['mean']])
        ti=np.concatenate([ts[j] for j in rng.integers(0,len(ts),len(ts))]);v=te[:,ti];vo=orders(len(ti),repeats,int(rng.integers(2**31-1)));rr=replay(v[:,:,0],v[:,:,1],grid,vo);tx=evaluated(rr,grid,a);ex=evaluated(rr,grid,np.full(L,b));joint.append([tx['worst']-ex['worst'],tx['mean']-ex['mean']])
    return dict(refits=nboot,heldout_fixed_delta_quantiles=np.quantile(vals,[.025,.5,.975],axis=0).tolist(),joint_resampled_delta_quantiles=np.quantile(joint,[.025,.5,.975],axis=0).tolist(),allocations=aa,note='joint refit sensitivity; low replicate counts do not support precise confidence intervals')

def coupling(te,budgets,o,clusters,nnull=199,seed=19):
    rng=np.random.default_rng(seed);obs=replay(te[:,:,0],te[:,:,1],budgets,o)['utility'];out={}
    for mode in ('global','within_cluster'):
        groups=[np.arange(te.shape[1])] if mode=='global' else [np.flatnonzero(clusters==g) for g in np.unique(clusters)]; vals=[]
        for _ in range(nnull):
            y=te[:,:,1].copy()
            for l in range(len(y)):
                for ix in groups:y[l,ix]=rng.permutation(y[l,ix])
            vals.append(replay(te[:,:,0],y,budgets,o)['utility'])
        v=np.array(vals);out[mode]=dict(observed=obs.tolist(),null_mean=v.mean(0).tolist(),delta=(obs-v.mean(0)).tolist(),null_interval=np.quantile(v,[.025,.975],axis=0).tolist(),permutations=nnull,exchangeability_assumption='diagnostic null; not causal inference',nontrivial_clusters=int(sum(len(x)>1 for x in groups)))
    return out

def analyze_run(d,repeats=500,nboot=1000,nnull=199,refits=20,steps=60):
    ra,rt=d['raw']['calibration'],d['raw']['test'];L,N,_=ra.shape;oc=orders(N,repeats,SEED);ot=orders(N,repeats,SEED+1)
    def pair(r,ratio=4,k=2):return np.stack([r[:,:,0]+ratio*r[:,:,1],r[:,:,k]],axis=-1)
    ca,te=pair(ra),pair(rt);b=budget_from(ca[:,:,0],PRIMARY);bs=np.unique([budget_from(ca[:,:,0],f) for f in FRACTIONS]);out=dict(meta=d['meta'],languages=d['langs'],status='real model outputs, hypothetical credit replay, no invoices',summary=d['summaries'],budget_grid=bs.tolist(),primary_budget=b,order_replicates=repeats)
    out['marginals']=[dict(language=l,accuracy=float(te[j,:,1].mean()),mean_cost=float(te[j,:,0].mean()),cost_per_success=float(te[j,:,0].sum()/te[j,:,1].sum()) if te[j,:,1].sum() else None,cost_success_cov=float(np.mean((te[j,:,0]-te[j,:,0].mean())*(te[j,:,1]-te[j,:,1].mean()))),normalized_auc=float(auc_identity(*te[j].T))) for j,l in enumerate(d['langs'])]
    out['meters']=meter_analyze(d['meter'],d['langs'],repeats)
    out['policy_comparisons']=[]
    for f in POLICY_FRACTIONS:
        rr,al=policy_audit(ca,te,budget_from(ca[:,:,0],f),oc,ot,steps);rr['fraction']=f;out['policy_comparisons'].append(rr)
        if f==PRIMARY: primary=al
    out['funding']=funding(ca,te,b,oc,ot)
    out['monte_carlo_convergence']={str(k):replay(te[:,:,0],te[:,:,1],bs,ot[:k])['utility'].tolist() for k in sorted(set([min(100,repeats),min(250,repeats),repeats]))}
    out['bootstrap']=bootstrap_fixed(te,d['clusters']['test'],primary,nboot=nboot) if nboot else {'skipped':True}
    out['calibration_stability']=calibration_stability(ca,te,d['clusters']['calibration'],d['clusters']['test'],b,ot,steps,refits) if refits else {'skipped':True}
    out['coupling']=coupling(te,bs,ot[:min(100,repeats)],d['clusters']['test'],nnull) if nnull else {'skipped':True}
    # Same absolute pooled reference budget, no test-price fitting.
    out['tariffs']={}; out['allocation_by_meter']={}
    for ratio in (1,2,4,8):
        a,t=pair(ra,ratio),pair(rt,ratio);out['tariffs'][str(ratio)]=policy_audit(a,t,b,oc,ot,steps)[0]
    for j,name in enumerate(('token','codepoints','bytes','constant_task')):
        am,tm=d['meter']['calibration'],d['meter']['test']; scale=am[:,:,0].mean()/am[:,:,j].mean();ac=np.maximum(1,np.rint(am[:,:,j]*scale)).astype(int);tc=np.maximum(1,np.rint(tm[:,:,j]*scale)).astype(int)
        out['allocation_by_meter'][name]={}
        for k,pred in ((4,'correct'),(5,'valid_correct_nontruncated')):
            out['allocation_by_meter'][name][pred]=policy_audit(np.stack([ac,am[:,:,k]],-1),np.stack([tc,tm[:,:,k]],-1),b,oc,ot,steps)[0]
    cap=int(d['meta']['max_new_tokens']);res_ca=ra[:,:,0]+4*cap;res_te=rt[:,:,0]+4*cap
    out['prospective_reservation']=policy_audit(ca,te,b,oc,ot,steps,res_ca,res_te)[0]
    out['ordering']={}
    for mode,o in [('random',ot),('short_first',np.argsort(rt[:,:,0].mean(0))[None,:]),('long_first',np.argsort(-rt[:,:,0].mean(0))[None,:])]:
        r=replay(te[:,:,0],te[:,:,1],bs,o);out['ordering'][mode]={k:v.tolist() for k,v in r.items()}
    out['ordering']['skip_unaffordable']={k:v.tolist() for k,v in replay(te[:,:,0],te[:,:,1],bs,ot,skip=True).items()}
    g=grid_for(b,L,steps);cr=replay(ca[:,:,0],ca[:,:,1],g,oc);tr=replay(te[:,:,0],te[:,:,1],g,ot);u=cr['utility'];a=solve(u,g,L*b,objective='mean'); optimum=evaluated(cr,g,a)['mean'];out['frontier']=[]
    for fraction in (.0,.75,.9,.95,.99,1.):
        a=solve(u,g,L*b,floor=fraction*optimum);out['frontier'].append(dict(welfare_fraction=fraction,calibration=evaluated(cr,g,a),test=evaluated(tr,g,a)))
    out['grid_sensitivity']={str(k):policy_audit(ca,te,b,oc,ot,k)[0] for k in (30,120)}
    out['population_sensitivity']={}
    for name,pop in [('uniform',np.ones(L,dtype=int)),('synthetic_skew',1+np.arange(L)%3),('reverse_skew',1+np.arange(L)[::-1]%3)]:
        total=int(pop.sum()*b);pg=np.unique(np.r_[np.linspace(0,total,steps+1,dtype=int),b,total]);pc=replay(ca[:,:,0],ca[:,:,1],pg,oc);pt=replay(te[:,:,0],te[:,:,1],pg,ot);u=pc['utility'];base=u[:,np.searchsorted(pg,b)];a=solve(u,pg,total,floor=.99*np.average(base,weights=pop),weights=pop,population=pop);out['population_sensitivity'][name]=dict(population=pop.tolist(),budget=total,baseline=evaluated(pt,pg,np.full(L,b),pop),allocation=evaluated(pt,pg,a,pop),calibration=evaluated(pc,pg,a,pop))
    return out

def transfer(source,target,repeats=500,steps=60):
    langs=sorted(set(source['langs'])&set(target['langs']));a=source['raw']['calibration'][[source['langs'].index(l) for l in langs]];t=target['raw']['test'][[target['langs'].index(l) for l in langs]]
    if a.shape[1]!=t.shape[1]:raise ValueError('transfer requires same workload length')
    ca=np.stack([a[:,:,0]+4*a[:,:,1],a[:,:,2]],-1);te=np.stack([t[:,:,0]+4*t[:,:,1],t[:,:,2]],-1);b=budget_from(ca[:,:,0],PRIMARY);r,_=policy_audit(ca,te,b,orders(a.shape[1],repeats,SEED),orders(t.shape[1],repeats,SEED+1),steps)
    return dict(source=source['name'],target=target['name'],languages=langs,calibration_source_only=True,**r)

def dump(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)

def main(root,out,repeats=500,nboot=1000,nnull=199,refits=20,steps=60):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);datasets=[]
    for path in sorted(root.glob('*/meta.json')):
        d=dataset_ledger(path,root)
        if d is None:print('SKIP pilot/partial',path.parent.name,flush=True);continue
        datasets.append(d);dest=out/(d['name']+'.json');signature={'source_raw_sha256':sha((path.parent/'raw.csv').read_bytes()),'audit_sha256':sha(Path(__file__).read_bytes()),'evaluate_sha256':sha(Path(__file__).with_name('evaluate.py').read_bytes()),'meter_sha256':sha(Path(__file__).with_name('meter_audit.py').read_bytes()),'repeats':repeats,'bootstrap':nboot,'null':nnull,'refits':refits,'steps':steps}
        if dest.exists() and json.loads(dest.read_text()).get('analysis_signature')==signature:print('RESUME analysis',d['name'],flush=True);continue
        print('ANALYZE',d['name'],flush=True);r=analyze_run(d,repeats,nboot,nnull,refits,steps);r['analysis_signature']=signature;dump(dest,r)
    cross=[]
    for s,t in itertools.permutations(datasets,2):
        # transfer only across one dimension at a time
        if s['meta']['model']==t['meta']['model'] or s['meta']['task']==t['meta']['task']:cross.append(transfer(s,t,repeats,steps))
    dump(out/'transfer.json',cross);dump(out/'analysis_manifest.json',dict(complete_runs=[d['name'] for d in datasets],settings=dict(repeats=repeats,bootstrap=nboot,null=nnull,refits=refits,steps=steps),note='Only complete full runs included; conditional cluster bootstrap and separate refit sensitivity; no commercial API.'))
    print('FINISHED',len(datasets),'full runs',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('out');p.add_argument('--repeats',type=int,default=500);p.add_argument('--bootstrap',type=int,default=1000);p.add_argument('--null',type=int,default=199);p.add_argument('--refits',type=int,default=20);p.add_argument('--steps',type=int,default=60);a=p.parse_args();main(a.root,a.out,a.repeats,a.bootstrap,a.null,a.refits,a.steps)
