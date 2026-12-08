"""Verify V23 table against archived (or recomputed) extension CSVs and check allocation consistency."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--extension', type=Path, default=ROOT/'extension')
a=p.parse_args(); e=a.extension
pol=pd.read_csv(e/'policies.csv'); ref=pd.read_csv(e/'reference_policies.csv'); alloc=pd.read_csv(e/'allocations.csv')
keys=['model','task','fraction','policy']; sk=keys+['split']
assert len(pol)==240 and len(ref)==60 and not pol.duplicated(sk).any() and not ref.duplicated(keys).any()
assert len(pol[['model','task']].drop_duplicates())==15
for k, q in alloc.groupby(keys):
    c=q[q.split=='calibration'].sort_values('language'); t=q[q.split=='test'].sort_values('language'); assert len(c)==len(t)
    assert c.language.tolist()==t.language.tolist() and c.credits.tolist()==t.credits.tolist()
    r=pol[(pol.model==k[0])&(pol.task==k[1])&(pol.fraction==k[2])&(pol.policy==k[3])]
    assert len(r)==2 and c.credits.sum()<=len(c)*r.b.iloc[0] and (c.credits>=0).all()
    for split,x in [('calibration',c),('test',t)]:
        v=r[r.split==split].iloc[0]; np.testing.assert_allclose([x.utility.min(),x.utility.mean(),x.risk.max()],[v.worst,v['mean'],v.risk],atol=1e-10,rtol=0)
    if k[3] in ('utility','risk','joint'):
        eq=pol[(pol.model==k[0])&(pol.task==k[1])&(pol.fraction==k[2])&(pol.policy=='equal')&(pol.split=='calibration')].iloc[0]
        assert c.utility.mean()>=.99*eq['mean']-1e-8
        if k[3]=='joint': assert c.utility.min()>=eq.worst-1e-8
for r in ref.itertuples():
    eq=pol[(pol.model==r.model)&(pol.task==r.task)&(pol.fraction==r.fraction)&(pol.policy=='equal')&(pol.split=='test')].iloc[0]
    v=alloc[(alloc.model==r.model)&(alloc.task==r.task)&(alloc.fraction==r.fraction)&(alloc.policy=='equal')&(alloc.split=='test')]
    x=json.loads(r.credits); assert len(x)==len(v) and sum(x)<=len(x)*eq.b and min(x)>=0
    assert abs(r.delta_risk-(r.risk-eq.risk))<1e-10
    assert r.mean_floor_holds==(r.mean>=.99*eq['mean']-1e-10)
alltest=pd.concat([pol[pol.split=='test'],ref],ignore_index=True)
labels={'Equal credits':'equal','Utility max-min':'utility','Replay risk':'risk','Joint risk':'joint','Mean-cost risk':'mean_cost','Cost-dist. risk':'cost_distribution'}
rows=0
for line in (ROOT/'extension/risk_extension.tex').read_text().splitlines():
    if '&' not in line: continue
    parts=[x.strip().removesuffix(r'\\').strip() for x in line.split('&')]
    if parts[1] not in labels: continue
    f=float(parts[0])/100; q=alltest[(alltest.fraction==f)&(alltest.policy==labels[parts[1]])]; assert len(q)==15
    expected=[100*q.risk.mean(),100*q.worst.mean(),100*q['mean'].mean(),(q.delta_risk< -1e-10).sum(),q.mean_floor_holds.sum()]
    np.testing.assert_allclose([float(x) for x in parts[2:]],expected,atol=.005000001,rtol=0);rows+=1
assert rows==12
b=pd.read_csv(e/'bootstrap.csv'); assert len(b)==180 and (b.replicates==250).all() and (b.orders==128).all() and (b.lo<=b.hi).all()
d=pd.read_csv(e/'risk_error_distribution.csv'); assert len(d)==20
R=pd.read_csv(ROOT/'results/risk_baselines.csv'); support=json.loads((ROOT/'results/supported_language_sensitivity.json').read_text()); ks={(s['model'],s['task'],l) for s in support for l in s['supported_languages'] if len(s['supported_languages'])>=2}; mask=np.array([(m,t,l) in ks for m,t,l in zip(R.model,R.task,R.language)]); low=(R.budget>0)&(R.budget<=R.reference)
for label,q in [('all',R),('positive_low',R[low]),('parallel',R[R.task!='tydi']),('supported_four',R[mask]),('supported_four_low',R[mask&low])]:
    for col in ['interpolated','floor','nearest','cost_distribution']:
        err=(q.Z-q[col]).abs()*100; row=d[(d.subset==label)&(d.reference==col)].iloc[0]
        expected=[len(err),err.mean(),err.median(),np.sqrt(np.mean(err**2)),err.quantile(.9),err.quantile(.95),err.quantile(.99),err.max(),(err>5).mean(),(err>10).mean()]
        np.testing.assert_allclose(row[['n','mae','median','rmse','p90','p95','p99','max','gt5','gt10']].to_numpy(float),expected,atol=1e-9,rtol=0)
print('PASS: 300 case/split policy evaluations, allocation consistency, 60 printed table cells, 20 error summaries, 180 bootstrap interval records')
