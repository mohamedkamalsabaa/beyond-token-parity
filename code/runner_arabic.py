"""Fresh independent evaluation; no API billing. Run on Kaggle with Internet enabled."""
import csv, hashlib, json, random, re, time, unicodedata, zipfile, io, os, sqlite3, gc
from collections import Counter
from pathlib import Path
from urllib.request import urlopen, Request
XNLI='ar bg de el en es fr hi ru sw th tr ur vi zh'.split()
XQUAD='ar de el en es hi ru th tr vi zh'.split()
MODELS=['Qwen/Qwen3-4B','HuggingFaceTB/SmolLM3-3B','Qwen/Qwen2.5-1.5B-Instruct']
LABEL={'entailment':'A','neutral':'B','contradiction':'C'}

def fetch(url,path):
    path=Path(path)
    if not path.exists():
        with urlopen(Request(url,headers={'User-Agent':'LinguisticJusticeResearch/1.0'}),timeout=120) as r: b=r.read()
        tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_bytes(b); tmp.replace(path)
    return path.read_bytes()

def sha(b): return hashlib.sha256(b).hexdigest()
def xnli_rows(b,split,n,seed):
    data={}
    for r in csv.DictReader(io.StringIO(b.decode('utf-8-sig')),delimiter='\t'):
        l=r['language']; k=r['pairID']; y=r['gold_label']
        if l not in XNLI or y not in LABEL: continue
        d=data.setdefault(k,{})
        if l in d: raise ValueError(f'duplicate XNLI {k}/{l}')
        d[l]=(r['sentence1'],r['sentence2'],LABEL[y],r.get('promptID',k))
    ids=sorted(k for k,d in data.items() if set(d)==set(XNLI) and len({z[2] for z in d.values()})==1)
    if len(ids)<n: raise ValueError(f'only {len(ids)} aligned XNLI rows; need {n}')
    out=[]
    for k in random.Random(seed).sample(ids,n):
        for l in XNLI:
            p,h,y,g=data[k][l]
            out.append(dict(split=split,language=l,item_id=k,cluster_id=g,prompt=f'Premise: {p}\nHypothesis: {h}\nDetermine the relationship.\nA. Entailment\nB. Neutral\nC. Contradiction\nAnswer with only A, B, or C.',gold=[y]))
    return out

def xquad_rows(docs,n,seed):
    by={}; clusters={}
    for l,doc in docs.items():
        by[l]={}
        for ai,a in enumerate(doc['data']):
            for p in a['paragraphs']:
                for q in p['qas']:
                    k=q['id']
                    if k in by[l]: raise ValueError('duplicate XQuAD ID')
                    by[l][k]=(p['context'],q['question'],[x['text'] for x in q['answers']])
                    if l=='en': clusters[k]=f'article_{ai}'
    ids=set(by['en'])
    if any(set(v)!=ids for v in by.values()): raise ValueError('unaligned XQuAD IDs')
    groups=sorted(set(clusters.values())); rng=random.Random(seed); rng.shuffle(groups)
    # Select a deterministic article-level partition with enough items on both sides.
    for j in range(1,len(groups)):
        ca=set(groups[:j]); dev=sorted(k for k in ids if clusters[k] in ca); test=sorted(ids-set(dev))
        if len(dev)>=n and len(test)>=n: break
    else: raise ValueError('not enough disjoint XQuAD articles')
    out=[]
    for split,ks in [('calibration',dev),('test',test)]:
        for k in rng.sample(ks,n):
            for l in XQUAD:
                p,q,y=by[l][k]
                out.append(dict(split=split,language=l,item_id=k,cluster_id=clusters[k],prompt=f'Passage: {p}\nQuestion: {q}\nAnswer with only the shortest exact span from the passage, in the language of the passage.',gold=y))
    return out

def norm(s):
    return ' '.join(''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if not unicodedata.category(c).startswith('P')).split())
def char_f1(a,b):
    a=''.join(norm(a).split()); b=''.join(norm(b).split()); common=sum((Counter(a)&Counter(b)).values()); return 2*common/(len(a)+len(b)) if a and b else float(a==b)
def score(task,text,gold):
    if task=='xnli':
        m=re.fullmatch(r'\s*([ABCabc])\s*[.。]?\s*',text); pred=m.group(1).upper() if m else None
        return dict(correct=int(pred==gold[0]),valid=int(pred is not None),char_f1=None,prediction=pred)
    s=norm(text); return dict(correct=int(bool(s) and any(s==norm(g) for g in gold)),valid=int(bool(s)),char_f1=max(char_f1(text,g) for g in gold),prediction=text)

def localize(task,prompt):
    if task=='xnli':
        prefix='Premise: '; middle='\nHypothesis: '; suffix='\nDetermine the relationship.\nA. Entailment\nB. Neutral\nC. Contradiction\nAnswer with only A, B, or C.'
        assert prompt.startswith(prefix) and prompt.endswith(suffix)
        p,h=prompt[len(prefix):-len(suffix)].split(middle,1)
        return f'المقدمة: {p}\nالفرضية: {h}\nحدد العلاقة.\nA. استلزام\nB. حياد\nC. تناقض\nأجب بالحرف A أو B أو C فقط.'
    prefix='Passage: ';middle='\nQuestion: ';suffix='\nAnswer with only the shortest exact span from the passage, in the language of the passage.'
    assert prompt.startswith(prefix) and prompt.endswith(suffix)
    p,q=prompt[len(prefix):-len(suffix)].rsplit(middle,1)
    return f'النص: {p}\nالسؤال: {q}\nأجب فقط بأقصر مقطع مطابق حرفيًا من النص، وبلغة النص.'

def data_for(task,root,n,seed):
    from runner import data_for as main_data
    rows,hashes=main_data(task,root,n,seed)
    return [{**r,'prompt':localize(task,r['prompt'])} for r in rows if r['language']=='ar'],hashes

def save_export(db,out,meta,expected):
    rows=[json.loads(r[0]) for r in db.execute('SELECT value FROM results ORDER BY key')]
    for r in rows: r['cost']=r['input_tokens']+4*r['output_tokens'] # illustrative integer credits, not USD
    for path,fields in [(out/'eval.csv',['split','language','item_id','cost','correct']),(out/'raw.csv',['split','language','item_id','cluster_id','input_tokens','output_tokens','cost','correct','valid','char_f1','answer','prediction','gold','truncated'])]:
        tmp=path.with_suffix('.tmp')
        with tmp.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader();w.writerows(rows)
        tmp.replace(path)
    template=db.execute("SELECT value FROM metadata WHERE key='template_sha256'").fetchone() if db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='metadata'").fetchone() else None
    if template: meta={**meta,'template_sha256':template[0]}
    m={**meta,'rows':len(rows),'expected':expected,'complete':len(rows)==expected}
    tmp=out/'meta.tmp';tmp.write_text(json.dumps(m,indent=2));tmp.replace(out/'meta.json')
    return m

def run(model_id,task,root,n=200,batch=8,seed=42,max_minutes=None):
    import torch, transformers
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM,AutoTokenizer
    if not torch.cuda.is_available(): raise RuntimeError('Enable GPU in Kaggle settings')
    root=Path(root);root.mkdir(parents=True,exist_ok=True);out=root/f'{model_id.replace("/","__")}_{task}_n{n}_s{seed}';out.mkdir(exist_ok=True)
    tasks,hashes=data_for(task,root,n,seed)
    spec={'model':model_id,'task':task,'n':n,'seed':seed,'hashes':hashes,'dtype':'float16','max_new_tokens':8 if task=='xnli' else 48,'prompt_protocol':'arabic-wrapper-v2-frozen-date','template_date':'06 December 2026','runner_sha256':sha(Path(__file__).read_bytes()),'cost':'input + 4*output abstract credits (not dollars)','torch':torch.__version__,'transformers':transformers.__version__,'gpu':torch.cuda.get_device_name(0)}
    db=sqlite3.connect(out/'checkpoint.sqlite');db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT)');db.execute('CREATE TABLE IF NOT EXISTS results (key TEXT PRIMARY KEY,value TEXT)');db.commit()
    prior=db.execute("SELECT value FROM metadata WHERE key='spec'").fetchone()
    if prior:
        meta=json.loads(prior[0]); assert all(meta[k]==v for k,v in spec.items()),'Resume config mismatch; use original runtime/code or separate directory'
    else:
        meta={**spec,'revision':HfApi().model_info(model_id).sha};db.execute('INSERT INTO metadata VALUES (?,?)',('spec',json.dumps(meta)));db.commit()
    def key(r): return json.dumps([r['split'],r['language'],r['item_id']],ensure_ascii=False)
    done={r[0] for r in db.execute('SELECT key FROM results')}; todo=[r for r in tasks if key(r) not in done]
    if not todo:
        m=save_export(db,out,meta,len(tasks));db.close();return m
    tok=AutoTokenizer.from_pretrained(model_id,revision=meta['revision'],padding_side='left');tok.pad_token=tok.pad_token or tok.eos_token
    # Fix dynamic date in SmolLM3 template for reproducible multi-day runs.
    if isinstance(tok.chat_template,str):
        tok.chat_template=re.sub(r'''strftime_now\(["']%d %B %Y["']\)''', '"06 December 2026"', tok.chat_template)
        if 'strftime_now(' in tok.chat_template: raise ValueError('Unexpected dynamic date in chat template; review before inference')
    template_hash=sha(json.dumps(tok.chat_template,ensure_ascii=False).encode())
    previous_template=db.execute("SELECT value FROM metadata WHERE key='template_sha256'").fetchone()
    if previous_template and previous_template[0]!=template_hash:raise ValueError('chat template changed')
    db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',('template_sha256',template_hash));db.commit();meta['template_sha256']=template_hash
    model=AutoModelForCausalLM.from_pretrained(model_id,revision=meta['revision'],torch_dtype=torch.float16,attn_implementation='eager',device_map={'':0}).eval()
    eos=model.generation_config.eos_token_id; eos=set(eos if isinstance(eos,list) else [eos]);eos.discard(None)
    if tok.eos_token_id is not None: eos.add(tok.eos_token_id)
    torch.manual_seed(seed); start=time.monotonic(); i=0; bs=batch
    try:
        while i<len(todo):
            if max_minutes and (time.monotonic()-start)/60>=max_minutes: break
            chunk=todo[i:i+bs]; texts=[]
            for r in chunk:
                kwargs={'enable_thinking':False} if 'Qwen3' in model_id or 'SmolLM3' in model_id else {}
                texts.append(tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True,**kwargs))
            try:
                enc=tok(texts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda:0')
                with torch.inference_mode(): gen=model.generate(**enc,do_sample=False,max_new_tokens=meta['max_new_tokens'],pad_token_id=tok.pad_token_id)
                seqs=gen[:,enc.input_ids.shape[1]:].cpu().tolist(); ins=enc.attention_mask.sum(1).cpu().tolist();del enc,gen
            except torch.cuda.OutOfMemoryError:
                if bs==1: raise
                bs=max(1,bs//2);gc.collect();torch.cuda.empty_cache(); print('OOM: reducing batch to',bs,flush=True);continue
            for r,seq,nin in zip(chunk,seqs,ins):
                stop=next((j+1 for j,t in enumerate(seq) if t in eos),None);nout=stop if stop is not None else len(seq)
                ans=tok.decode(seq[:nout],skip_special_tokens=True)
                value={k:v for k,v in r.items() if k!='prompt'};value.update(score(task,ans,r['gold']),answer=ans,input_tokens=nin,output_tokens=nout,truncated=int(stop is None and nout==meta['max_new_tokens']))
                db.execute('INSERT INTO results VALUES (?,?)',(key(r),json.dumps(value,ensure_ascii=False)))
            db.commit();i+=len(chunk)
            if i%max(1,bs*20)<bs or i==len(todo): print(model_id,task,len(done)+i,'/',len(tasks),'elapsed min',round((time.monotonic()-start)/60,1),flush=True)
    finally:
        m=save_export(db,out,meta,len(tasks));db.close();del model,tok;gc.collect();torch.cuda.empty_cache()
    return m
