"""CPU-only mathematical and format checks; no real model inference."""
import itertools,tempfile,json,sys
from pathlib import Path
import numpy as np
from analysis import curve,approximation,robust_policy,val,ordered
from expand import squad,metrics,tydi_records,TYDI
from full_audit import replay,orders,grid_for

def test():
 rng=np.random.default_rng(20261206);count=0
 for _ in range(100):
  n=int(rng.integers(2,7));c=rng.integers(1,12,n);y=rng.integers(0,2,n);g=np.arange(sum(c)+1);x=np.array([[a,b,str(i//2),a+4] for i,(a,b) in enumerate(zip(c,y))],dtype=object);a=approximation([x],g);s=[];z=[]
  for o in itertools.permutations(range(n)):
   o=np.asarray(o);k=np.searchsorted(np.cumsum(c[o]),g,side='right');v=np.r_[0,np.cumsum(y[o])][k];s.append(v/n);z.append(v==0)
  U=np.mean(s,0);Z=np.mean(z,0);assert np.all(U>=a['utility_lower'][0]-1e-12) and np.all(U<=a['utility_upper'][0]+1e-12);assert np.all(Z>=a['zero_lower'][0]-1e-12) and np.all(Z<=a['zero_upper'][0]+1e-12)
  rr=curve([x],g,25,42);o=ordered(n,25,np.random.default_rng(42));rr2=replay(c[None,:],y[None,:],g,o);assert all(np.allclose(rr[k],rr2[k]) for k in rr);rr=curve([x],g,25,42,mode='reserve');rr2=replay(c[None,:],y[None,:],g,o,reservation=(c+4)[None,:]);assert all(np.allclose(rr[k],rr2[k]) for k in rr);count+=1
 # Verify robust lexicographic result against exhaustive enumeration on small monotone curves.
 for _ in range(30):
  L=3;g=np.arange(6);b=2;u=np.cumsum(rng.integers(0,4,(L,len(g))),1)/40.;u-=u[:,:1];boot=np.clip(u[None]+rng.normal(0,.008,(20,L,len(g))),0,1);a,r=robust_policy(u,boot,g,b);low=np.maximum(0,u-r['simultaneous_utility_error']);dl=np.maximum(-1,u-u[:,b,None]-r['simultaneous_paired_delta_error']);dl[:,b]=0;choices=[]
  for q in itertools.product(g,repeat=L):
   if sum(q)>L*b or dl[np.arange(L),q].mean()<r['lower_delta_floor']-1e-10:continue
   choices.append((float(low[np.arange(L),q].min()),float(u[np.arange(L),q].mean())))
  best=max(choices);got=(float(low[np.arange(L),a].min()),float(u[np.arange(L),a].mean()));assert np.allclose(got,best,atol=1e-9),(got,best);count+=1
 assert squad('The answer, yes','answer yes')==(1,1.0);assert metrics('xnli','B. Neutral',['B'],0)['correct']==1 and metrics('xnli','B. Neutral',['B'],0)['strict']==0
 # Official SQuAD-like JSON schema fixture (NOT real TyDi data).
 with tempfile.TemporaryDirectory() as tmp:
  p=Path(tmp)
  for part in ['train','dev']:
   doc={'data':[{'title':f'{part}-{l}', 'paragraphs':[{'context':'one answer','qas':[{'id':f'{l}-{part}-{i}','question':'what','answers':[{'text':'answer','answer_start':4}]} for i in range(4)]}]} for l in TYDI]}
   (p/f'tydiqa-goldp-v1.1-{part}.json').write_text(json.dumps(doc))
  d,h=tydi_records(p,3);assert len(d)==54 and len(h)==2 and len({(r['split'],r['language'],r['item_id']) for r in d})==54
 # Check Parquet schema path with mocked network/reader (no real downloads here).
 from unittest.mock import patch
 import pandas as pd
 import expand
 with tempfile.TemporaryDirectory() as tmp:
  p=Path(tmp);jroot=p/'json_source';jroot.mkdir();proot=p/'parquet_source';proot.mkdir()
  frames={}
  for part in ['train','dev']:
   articles=[];flat=[]
   for l in TYDI:
    title=f'{part}-{l}';qas=[]
    for i in range(4):
     ident=f'{l}-{part}-{i}';qas.append({'id':ident,'question':'what','answers':[{'text':'answer','answer_start':4}]})
     flat.append({'title':title,'context':'one answer','id':ident,'question':'what','answers':{'text':['answer'],'answer_start':[4]}})
    articles.append({'title':title,'paragraphs':[{'context':'one answer','qas':qas}]})
   (jroot/f'tydiqa-goldp-v1.1-{part}.json').write_text(json.dumps({'data':articles}))
   (proot/f'tydiqa-goldp-{part}-{expand.TYDI_HF_REV[:7]}.parquet').write_bytes(part.encode())
   frames[part]=pd.DataFrame(flat)
  def fake_read(path):
   return frames['train' if '-train-' in path.name else 'dev']
  with patch.object(expand,'TYDI_HF_COUNTS',{'train':36,'dev':36}),patch.object(pd,'read_parquet',side_effect=fake_read):
   a,_=tydi_records(jroot,3);b,h=tydi_records(proot,3)
   assert a==b and len(h)==2 and (p/'tydi_source_provenance.json').is_file()
 print('PASS: JSON/Parquet fixture sampling equivalence and provenance (mocked reader).')
 print(f'PASS: {count} randomized/exhaustive mathematical cases, replay/reservation equivalence, SQuAD and XNLI scoring, synthetic TyDi format.')
if __name__=='__main__':test()
