"""V08 additive inference. Original v07 records are never overwritten."""
import ast,csv,gc,hashlib,json,os,random,re,sqlite3,string,shutil,time,zipfile
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
from runner import data_for,score,fetch,sha
from runner_arabic import localize
OLD=['Qwen/Qwen3-4B','HuggingFaceTB/SmolLM3-3B','Qwen/Qwen2.5-1.5B-Instruct']
NEW=['Qwen/Qwen2.5-7B-Instruct','meta-llama/Llama-3.1-8B-Instruct']
TYDI={'arabic':'ar','bengali':'bn','english':'en','finnish':'fi','indonesian':'id','korean':'ko','russian':'ru','swahili':'sw','telugu':'te'}
KEY=['split','language','item_id']
def atomic(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False));t.replace(p)
def norm_squad(s):return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s.lower().translate(str.maketrans('','',string.punctuation))).split())
def squad(s,g):
 a=norm_squad(s);b=norm_squad(g);x=a.split();y=b.split();n=sum((Counter(x)&Counter(y)).values());return int(a==b),2*n/(len(x)+len(y)) if n else 0.
def metrics(task,s,g,truncated):
 orig=score('xnli' if task=='xnli' else 'xquad',s,g)
 if task=='xnli':
  m=re.match(r'^\s*([ABCabc])(?:\s*$|[\s.。:：)\-])',s);pred=m.group(1).upper() if m else '';correct=int(pred==g[0]);em=f1=None
 else:correct=orig['correct'];em=max(squad(s,x)[0] for x in g);f1=max(squad(s,x)[1] for x in g)
 return dict(correct=correct,strict=orig['correct'],valid=orig['valid'],delivered=orig['correct']*orig['valid']*(1-truncated),squad_em=em,squad_f1=f1,char_f1=orig['char_f1'])
def read_gold(s):
 if isinstance(s,list):return s
 try:return json.loads(s)
 except (ValueError,TypeError):return ast.literal_eval(s)
def safe_extract(z,target):
 target=Path(target).resolve()
 for n in z.namelist():
  if not (target/n).resolve().is_relative_to(target):raise ValueError('unsafe archive path')
 z.extractall(target)
def restore_inputs(root,input_root,original=None,repair=None):
 root=Path(root);root.mkdir(parents=True,exist_ok=True);base=root/'original';rep=root/'repair'
 def restore(dst,filename,sentinel,explicit):
  if (dst/sentinel).exists():return
  src=Path(explicit) if explicit else None
  if src is None:
   matches=list(Path(input_root).rglob(filename));dirs=[p.parent for p in Path(input_root).rglob(sentinel.split('/')[-1]) if str(p).endswith(sentinel)]
   for _ in sentinel.split('/')[1:]:dirs=[p.parent for p in dirs]
   candidates=matches or dirs
   if len(candidates)!=1:raise RuntimeError(f'Attach exactly one {filename} or extracted directory; found {candidates}')
   src=candidates[0]
  if src.is_file():
   with zipfile.ZipFile(src) as z:safe_extract(z,dst)
  else:shutil.copytree(src,dst,dirs_exist_ok=True)
  assert (dst/sentinel).exists(),(dst,sentinel)
 restore(base,'linguistic_justice_results.zip','lj_results/source/xnli.zip',original)
 restore(rep,'linguistic_justice_targeted_repair.zip','fp32_pilot.json',repair)
 return base,rep

def old_records(base,rep):
 out={};orig={};sens={}
 def read(p):
  m=json.loads(p.with_name('meta.json').read_text());d=pd.read_csv(p,keep_default_na=False,dtype={'item_id':str,'cluster_id':str,'answer':str,'gold':str});assert m['complete'] and len(d)==m['expected']==m['rows'] and not d.duplicated(KEY).any();assert (d.cost==d.input_tokens+4*d.output_tokens).all();assert d.output_tokens.between(1,m['max_new_tokens']).all();return d,m
 for p in base.rglob('raw.csv'):
  if '_n200_' not in str(p):continue
  d,m=read(p);k=(m['model'],m['task'],'arabic' if 'lj_arabic' in p.parts else 'english');orig[k]=(d,m);out[k]=(d,m)
 assert len(orig)==12
 for p in rep.rglob('raw.csv'):
  d,m=read(p);k=(m['model'],m['task'],m['wrapper']);a,am=orig[k];assert all(m[x]==am[x] for x in ['revision','hashes','template_sha256']);aa=a.set_index(KEY);dd=d.set_index(KEY);assert dd.index.isin(aa.index).all();assert dd[['gold','cluster_id','input_tokens']].equals(aa.loc[dd.index,['gold','cluster_id','input_tokens']]);
  if m['arm']=='fp32_replacement':assert len(d)==len(a);out[k]=(d,m)
  else:sens[k]=(d,m)
 assert len(sens)==12 and sum(len(d) for d,m in sens.values())==3360
 for k,(d,m) in out.items():
  assert not d.answer.str.fullmatch('!+').all();assert k[0]!='Qwen/Qwen2.5-1.5B-Instruct' or m.get('arm')=='fp32_replacement'
 return out,sens

TYDI_HF_REPO='google-research-datasets/tydiqa'
TYDI_HF_REV='da78f23f9119363459acbaf46bf89426ff26c259'
TYDI_HF_COUNTS={'train':49881,'dev':5077}

def tydi_flat_json(b):
 for a in json.loads(b)['data']:
  for p in a['paragraphs']:
   for q in p['qas']:
    yield str(a.get('title') or ''),p['context'],str(q['id']),q['question'],[x['text'] for x in q['answers'] if x['text']]

def tydi_flat_parquet(df):
 assert {'title','context','id','question','answers'}<=set(df.columns)
 for r in df.itertuples(index=False):
  yield str(r.title or ''),r.context,str(r.id),r.question,[x for x in r.answers['text'] if x]

def tydi_records(root,n=100):
 out=[];hashes={};seen=set();seen_articles=set();root=Path(root);root.mkdir(parents=True,exist_ok=True)
 # Preserve complete local SQuAD-format fixtures/archives when supplied, but do
 # not require access to the Google Storage endpoint. Never mix source formats.
 parts=['train','dev']
 jsonpaths={p:root/f'tydiqa-goldp-v1.1-{p}.json' for p in parts}
 use_json=all(p.is_file() for p in jsonpaths.values())
 if not use_json:
  from huggingface_hub import hf_hub_download
  parpaths={}
  for part in parts:
   splitname='train' if part=='train' else 'validation'
   filename=f'secondary_task/{splitname}-00000-of-00001.parquet'
   dest=root/f'tydiqa-goldp-{part}-{TYDI_HF_REV[:7]}.parquet'
   if not dest.exists():
    downloaded=hf_hub_download(repo_id=TYDI_HF_REPO,repo_type='dataset',filename=filename,revision=TYDI_HF_REV,token=False)
    tmp=dest.with_suffix('.tmp');shutil.copyfile(downloaded,tmp);tmp.replace(dest)
   parpaths[part]=dest
  provenance={'repo':TYDI_HF_REPO,'revision':TYDI_HF_REV,'config':'secondary_task','split_mapping':{'train':'calibration','validation':'test'},'files':{p:{'name':parpaths[p].name,'sha256':sha(parpaths[p].read_bytes())} for p in parts}}
  atomic(root.parent/'tydi_source_provenance.json',provenance)
 for split,part in [('calibration','train'),('test','dev')]:
  if use_json:
   b=jsonpaths[part].read_bytes();hashes[part]=sha(b);rows_iter=tydi_flat_json(b)
  else:
   p=parpaths[part];hashes[part]=sha(p.read_bytes());df=pd.read_parquet(p)
   assert len(df)==TYDI_HF_COUNTS[part],(part,len(df))
   assert not df['id'].duplicated().any(),f'Duplicate TyDi IDs: {part}'
   rows_iter=tydi_flat_parquet(df)
  by=defaultdict(list)
  for title,context,i,question,g in rows_iter:
   l=TYDI.get(i.split('-')[0])
   if l is None or not g:continue
   cl=l+':'+str(title or sha(context.encode()))
   if i in seen or cl in seen_articles:continue
   by[l].append(dict(split=split,language=l,item_id=i,cluster_id=cl,prompt=f"Passage: {context}\nQuestion: {question}\nAnswer with only the shortest exact span from the passage, in the language of the passage.",gold=g))
  assert set(by)==set(TYDI.values()),set(by)
  for l in sorted(by):
   rows=sorted(by[l],key=lambda x:x['item_id']);assert len(rows)>=n,(l,split,len(rows));selected=random.Random(420+(part=='dev')).sample(rows,n);assert len({r['item_id'] for r in selected})==n;out+=selected;seen.update(r['item_id'] for r in selected);seen_articles.update(r['cluster_id'] for r in selected)
 return out,hashes

def tasks_for(base,root,n_ty=100,n_con=50):
 data={};hashes={}
 for task in ['xnli','xquad']:
  data[task],hashes[task]=data_for(task,base/'lj_results',200,42)
 data['tydi'],hashes['tydi']=tydi_records(root/'source',n_ty)
 # select identical aligned item IDs across languages; all 5 models use same selection
 subset=[]
 for s in ['calibration','test']:
  ids=sorted({r['item_id'] for r in data['xnli'] if r['split']==s});take=set(random.Random(1234+(s=='test')).sample(ids,n_con));subset += [r for r in data['xnli'] if r['split']==s and r['item_id'] in take]
 data['constrained']=subset
 for task in ['xnli','xquad']:
  cap=[]
  for sp in ['calibration','test']:
   ids=sorted({r['item_id'] for r in data[task] if r['split']==sp});take=set(random.Random(4321+(sp=='test')).sample(ids,20));cap += [r for r in data[task] if r['split']==sp and r['item_id'] in take]
  data['cap_'+task]=cap
 return data,hashes

def load_model(mid,revision,dtype,token,large):
 import torch,transformers
 from transformers import AutoTokenizer,AutoModelForCausalLM
 tok=AutoTokenizer.from_pretrained(mid,revision=revision,token=token,padding_side='left');tok.pad_token=tok.pad_token or tok.eos_token
 if isinstance(tok.chat_template,str):
  tok.chat_template=re.sub(r'''strftime_now\(["']%d %B %Y["']\)''','"06 December 2026"',tok.chat_template)
  # Llama uses date_string with strftime_now; pass fixed date_string in apply_chat_template.
 dt={'float16':torch.float16,'float32':torch.float32}[dtype]
 if torch.cuda.device_count()>=2:
  dev='balanced';mem={i:'12GiB' for i in range(2)}
 elif large:
  if torch.cuda.get_device_properties(0).total_memory>=23*1024**3:dev={'':0};mem=None
  else:raise RuntimeError('Large model requires T4 x2 or a GPU with >=23 GiB VRAM in FP16; no silent quantization.')
 else:dev={'':0};mem=None
 kwargs=dict(revision=revision,token=token,torch_dtype=dt,attn_implementation='sdpa',device_map=dev)
 if mem:kwargs['max_memory']=mem
 model=AutoModelForCausalLM.from_pretrained(mid,**kwargs).eval()
 if any(str(v) in ('cpu','disk') for v in getattr(model,'hf_device_map',{}).values()):raise RuntimeError('Unexpected CPU/disk offload; change hardware, not experiment silently')
 assert model.config._attn_implementation=='sdpa', 'SDPA not active'
 print('MODEL DEVICE MAP:',mid,getattr(model,'hf_device_map',{}),'attention:',model.config._attn_implementation,flush=True)
 return tok,model

def run_arm(root,mid,task,arm,records,hashes,revision,dtype,tok,model,batch):
 import torch,transformers
 from contextlib import nullcontext
 from torch.nn.attention import sdpa_kernel, SDPBackend
 root=Path(root);name=mid.replace('/','__')+'_'+task+'_'+arm;out=root/'runs'/name;out.mkdir(parents=True,exist_ok=True)
 cap=1 if arm=='constrained' else ((32 if task=='xnli' else 96) if arm.startswith('cap_') else (8 if task=='xnli' else 48))
 records=sorted(records,key=lambda r:tuple(str(r[k]) for k in KEY));key=lambda r:json.dumps([str(r[k]) for k in KEY],ensure_ascii=False)
 spec=dict(model=mid,task=task,arm=arm,revision=revision,dtype=dtype,cap=cap,hashes=hashes,records_sha=sha(json.dumps(records,ensure_ascii=False,sort_keys=True).encode()),template_sha=sha(json.dumps(tok.chat_template,ensure_ascii=False).encode()),torch=str(torch.__version__),transformers=transformers.__version__,gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],device_map=str(getattr(model,'hf_device_map',{})),expected=len(records),attention='sdpa',tydi_backend='efficient_only' if task=='tydi' else None,code_sha=sha(Path(__file__).read_bytes()))
 db=sqlite3.connect(out/'checkpoint.sqlite');db.execute('create table if not exists meta (spec text)');db.execute('create table if not exists rows (key text primary key, value text)');old=db.execute('select spec from meta').fetchone()
 if old:assert json.loads(old[0])==spec,'Resume specification mismatch'
 else:db.execute('insert into meta values (?)',(json.dumps(spec),));db.commit()
 done={x[0] for x in db.execute('select key from rows')};todo=[r for r in records if key(r) not in done];start=time.monotonic();bs=batch
 eos=model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);eos.discard(None);eos.add(tok.eos_token_id);eos.discard(None)
 dev=model.get_input_embeddings().weight.device
 def render(r):
  p=localize(task,r['prompt']) if arm in ('arabic','cap_arabic') else r['prompt'];kw={'enable_thinking':False} if ('Qwen3' in mid or 'SmolLM3' in mid) else {};return tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True,date_string='06 December 2026',**kw)
 def generate(chunk):
  texts=[render(r) for r in chunk];enc=tok(texts,padding=True,return_tensors='pt',add_special_tokens=False).to(dev);ni=enc.attention_mask.sum(1).tolist()
  with torch.inference_mode(), (sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION) if task=='tydi' else nullcontext()):
   if arm=='constrained':
    # Force exactly one label token; choose among token IDs decoding to A/B/C (or leading space variant).
    ids={}
    for label in 'ABC':
     ids[label]=sorted({a[0] for s in (label,' '+label) if len(a:=tok.encode(s,add_special_tokens=False))==1 and tok.decode(a).strip()==label});assert ids[label],(mid,label)
    candidates=sorted(set(sum(ids.values(),[])));label_by={x:l for l,xx in ids.items() for x in xx};assert len(label_by)==sum(map(len,ids.values()))
    logits=model(**enc,use_cache=False,logits_to_keep=1).logits[:,-1,candidates].float();assert torch.isfinite(logits).all(),'Nonfinite constrained logits';ans=[label_by[candidates[i]] for i in logits.argmax(1).tolist()];seqs=[None]*len(ans)
   else:
    gen=model.generate(**enc,do_sample=False,max_new_tokens=cap,pad_token_id=tok.pad_token_id,return_dict_in_generate=True,output_scores=True)
    # Check chosen-token scores are finite, as well as any NaN or +inf in logits (negative inf masking permitted).
    for j,s in enumerate(gen.scores):
     if torch.isnan(s).any() or torch.isposinf(s).any() or not torch.isfinite(s).any(dim=1).all():raise RuntimeError('Nonfinite generation scores; do not interpret as model capability')
    seqs=gen.sequences[:,enc.input_ids.shape[1]:].cpu().tolist();ans=[]
  outrows=[]
  for j,r in enumerate(chunk):
   if arm=='constrained':a=ans[j];no=1;tr=0
   else:
    seq=seqs[j];stop=next((i+1 for i,t in enumerate(seq) if t in eos),None);no=stop if stop else len(seq);a=tok.decode(seq[:no],skip_special_tokens=True);tr=int(stop is None and no==cap)
   row={k:r[k] for k in KEY+['cluster_id','gold']};row.update(answer=a,input_tokens=int(ni[j]),output_tokens=no,cost=int(ni[j])+4*no,truncated=tr,**metrics(task,a,r['gold'],tr));outrows.append(row)
  return outrows
 def export():
  rows=[json.loads(v) for v, in db.execute('select value from rows order by key')];pd.DataFrame(rows).to_csv(out/'raw.csv.tmp',index=False);(out/'raw.csv.tmp').replace(out/'raw.csv');atomic(out/'meta.json',{**spec,'rows':len(rows),'complete':len(rows)==len(records)})
 try:
  if todo:
   # Calibration-only multilingual smoke check (not part of statistical analysis unless actual sampled row run).
   pilot=[next(r for r in records if r['split']=='calibration' and r['language']==l) for l in sorted({r['language'] for r in records})];probe=[]
   if task=='tydi':
    # Length-only hardware stress test; no selection/filtering of evaluation rows.
    lens=[len(tok.encode(render(r),add_special_tokens=False)) for r in records]
    j=max(range(len(lens)),key=lens.__getitem__)
    print('LONGEST TYDI INPUT:',mid,lens[j],'tokens; running single-item memory preflight',flush=True)
    generate([records[j]])
    print('LONGEST TYDI PREFLIGHT PASSED:',mid,flush=True)
    gc.collect();torch.cuda.empty_cache()
   for r in pilot:probe+=generate([r])
   atomic(out/'pilot.json',probe)
   if all(not r['answer'].strip() or re.fullmatch(r'!+',r['answer'].strip()) for r in probe):raise RuntimeError(f'Degenerate pilot: {name}. Stop, preserve prior data.')
  i=0
  while i<len(todo):
   chunk=todo[i:i+bs]
   oom=False
   try:rows=generate(chunk)
   except torch.cuda.OutOfMemoryError:
    if bs==1:raise
    oom=True
   if oom:
    gc.collect();torch.cuda.empty_cache()
    bs=max(1,bs//2);print('OOM: batch',bs,flush=True);continue
   for r in rows:db.execute('insert into rows values (?,?)',(key(r),json.dumps(r,ensure_ascii=False)))
   db.commit();i+=len(chunk)
   if i%max(1,bs*40)<bs or i==len(todo):print(name,len(done)+i,'/',len(records),'min',round((time.monotonic()-start)/60,1),flush=True);export()
 finally:export();db.close()

def run_all(root,base,rep,token=None,batch=4,n_ty=100,n_con=50,selected=None):
 import torch
 from huggingface_hub import HfApi
 old,sens=old_records(base,rep);data,hashes=tasks_for(base,root,n_ty,n_con)
 for (mid,task,arm),(d,m) in old.items():
  if arm=='english':
   assert hashes[task]==m['hashes'];src={tuple(str(r[k]) for k in KEY):r for r in data[task]};assert set(src)==set(map(tuple,d[KEY].to_numpy()));assert all(read_gold(g)==src[(s,l,i)]['gold'] and cl==str(src[(s,l,i)]['cluster_id']) for s,l,i,g,cl in d[KEY+['gold','cluster_id']].itertuples(index=False,name=None))
 for mid in selected or OLD+NEW:
  large=mid in NEW;revfile=root/'revisions'/ (mid.replace('/','__')+'.json')
  if large:
   if revfile.exists():rev=json.loads(revfile.read_text())['revision']
   else:rev=HfApi().model_info(mid,token=token).sha;atomic(revfile,{'revision':rev})
   dtype='float16'
  else:rev=old[mid,'xnli','english'][1]['revision'];dtype='float32' if '1.5B' in mid else 'float16'
  arms=[('tydi','english',data['tydi']),('xnli','constrained',data['constrained'])]
  if large:arms=[(t,'english',data[t]) for t in ('xnli','xquad')]+[(t,'arabic',[r for r in data[t] if r['language']=='ar']) for t in ('xnli','xquad')]+arms+[(t,'cap_english',data['cap_'+t]) for t in ('xnli','xquad')]+[(t,'cap_arabic',[r for r in data['cap_'+t] if r['language']=='ar']) for t in ('xnli','xquad')]
  if all((p:=root/'runs'/(mid.replace('/','__')+'_'+t+'_'+a)/'meta.json').exists() and json.loads(p.read_text()).get('complete') for t,a,_ in arms):print('Already complete',mid);continue
  tok,model=load_model(mid,rev,dtype,token,large)
  try:
   if not large:
    # Reproduce archived template for the existing model, including Smol date.
    assert sha(json.dumps(tok.chat_template,ensure_ascii=False).encode())==old[mid,'xnli','english'][1]['template_sha256']
   for task,arm,rows in arms:run_arm(root,mid,task,arm,rows,hashes[task],rev,dtype,tok,model,batch)
  finally:del model,tok;gc.collect();torch.cuda.empty_cache()
