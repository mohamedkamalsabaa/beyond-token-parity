"""CPU-only closeout: source reconstruction and input-token recount. Never loads model weights."""
import os, sys, json, hashlib, re, random, zipfile, shutil, gc, traceback
from pathlib import Path
from collections import defaultdict
import pandas as pd
from runner import data_for, XNLI, XQUAD
from runner_arabic import localize
from expand import old_records, read_gold, safe_extract, tydi_records, KEY


def sha(b): return hashlib.sha256(b).hexdigest()

def read_rows(p):
    return pd.read_csv(p, keep_default_na=False, dtype={k:str for k in KEY+['cluster_id','gold','answer']})

def find_one(paths, label):
    paths=sorted(set(paths))
    if len(paths)!=1: raise RuntimeError(f'Expected exactly one {label}, found: {paths}')
    return paths[0]

def unzip(src,dst):
    dst.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(src) as z:
        bad=z.testzip()
        if bad: raise ValueError(f'Corrupt archive {src}: {bad}')
        safe_extract(z,dst)

def prepare(inp, work):
    inp,work=Path(inp),Path(work);work.mkdir(parents=True,exist_ok=True)
    oldpack=list(inp.rglob('LJ_Previous_Results_Input.zip'))
    aliases=['lj_original_v07_archive.bin','lj_repair_v07_archive.bin']
    if oldpack:
        bundle=work/'previous_bundle';unzip(find_one(oldpack,'previous input zip'),bundle)
        original,repair=[find_one(bundle.rglob(a),a) for a in aliases]
    else:
        original,repair=[find_one(inp.rglob(a),a) for a in aliases]
    base,rep,new=[work/x for x in ['original','repair','new']]
    unzip(original,base);unzip(repair,rep)
    # Select the final CPU archive, not the earlier GPU-only handoff.
    candidates=[]
    for p in inp.rglob('*.zip'):
        if not p.name.startswith('linguistic_justice_v08_results'): continue
        with zipfile.ZipFile(p) as z:
            if {'analysis_complete.json','tydi_source_provenance.json'}<=set(z.namelist()):candidates.append(p)
    extracted=[p.parent for p in inp.rglob('tydi_source_provenance.json') if (p.parent/'analysis_complete.json').exists() and (p.parent/'runs').is_dir()]
    if candidates: unzip(find_one(candidates,'final CPU results archive'),new)
    else: shutil.copytree(find_one(extracted,'extracted final CPU results'),new,dirs_exist_ok=True)
    return base,rep,new

def build_runs(base,rep,new):
    old,sens=old_records(base,rep);runs={**old}
    for (mid,task,arm),v in sens.items():runs[mid,task,'prior_cap_'+arm]=v
    for p in sorted((new/'runs').glob('*/meta.json')):
        m=json.loads(p.read_text());k=(m['model'],m['task'],m['arm']);assert k not in runs
        runs[k]=(read_rows(p.with_name('raw.csv')),m)
    assert len(runs)==50 and sum(len(d) for d,m in runs.values())==78100
    for k,(d,m) in runs.items():
        assert m['complete'] and len(d)==m['rows']==m['expected'] and not d.duplicated(KEY).any(),k
    return runs

def independent_tydi(new,runs):
    langmap={'arabic':'ar','bengali':'bn','english':'en','finnish':'fi','indonesian':'id','korean':'ko','russian':'ru','swahili':'sw','telugu':'te'}
    p=json.loads((new/'tydi_source_provenance.json').read_text());assert p['revision']=='da78f23f9119363459acbaf46bf89426ff26c259'
    records={};seen=set();seen_articles=set();hashes={}
    for part,split,seed,n in [('train','calibration',420,49881),('dev','test',421,5077)]:
        meta=p['files'][part];f=new/'source'/meta['name'];hashes[part]=sha(f.read_bytes());assert hashes[part]==meta['sha256'];d=pd.read_parquet(f);assert len(d)==n and d.id.is_unique
        groups=defaultdict(list)
        for r in d.to_dict('records'):
            i=str(r['id']);lang=langmap.get(i.split('-')[0]);g=[str(x) for x in r['answers']['text'] if x]
            if lang is None or not g:continue
            context=r['context'];cluster=lang+':'+(str(r['title'] or '') or sha(context.encode()))
            if i in seen or cluster in seen_articles:continue
            groups[lang].append((i,cluster,g,context,r['question']))
        assert set(groups)==set(langmap.values())
        for l in sorted(groups):
            for i,c,g,context,q in random.Random(seed).sample(sorted(groups[l],key=lambda t:t[0]),100):
                records[split,l,i]=(c,g,context,q);seen.add(i);seen_articles.add(c)
    assert len(records)==1800
    overlaps={}
    for l in sorted(langmap.values()):
        a=[v for k,v in records.items() if k[:2]==('calibration',l)];b=[v for k,v in records.items() if k[:2]==('test',l)]
        overlaps[l]={'cluster_overlap':len({v[0] for v in a}&{v[0] for v in b}),'exact_context_overlap':len({v[2] for v in a}&{v[2] for v in b}),'exact_context_question_overlap':len({v[2:] for v in a}&{v[2:] for v in b})}
        assert overlaps[l]['cluster_overlap']==0
    checked=0
    for k,(d,m) in runs.items():
        if k[1]!='tydi':continue
        assert m['hashes']==hashes and len(d)==1800 and set(map(tuple,d[KEY].to_numpy()))==set(records)
        for r in d.itertuples(index=False):
            c,g,context,q=records[r.split,r.language,r.item_id];assert c==r.cluster_id and g==read_gold(r.gold);checked+=1
    assert checked==9000
    src={k:{'split':k[0],'language':k[1],'item_id':k[2],'cluster_id':v[0],'gold':v[1],'prompt':f'Passage: {v[2]}\nQuestion: {v[3]}\nAnswer with only the shortest exact span from the passage, in the language of the passage.'} for k,v in records.items()}
    return src,hashes,{'source_revision':p['revision'],'independently_reconstructed_items':len(records),'matched_prediction_rows':checked,'overlaps':overlaps}

def source_maps(base,new,runs):
    # Original code is used for prompt reconstruction; TyDi source is also independently extracted.
    source=base/'lj_results/source';assert (source/'xnli.zip').exists() and all((source/f'xquad.{l}.json').exists() for l in XQUAD)
    maps={};hashes={}
    for task in ('xnli','xquad'):
        r,h=data_for(task,base/'lj_results',200,42);maps[task]={tuple(str(x[k]) for k in KEY):x for x in r};hashes[task]=h
    maps['tydi'],hashes['tydi'],report=independent_tydi(new,runs)
    assert len(maps['xnli'])==6000 and len(maps['xquad'])==4400
    r,h=tydi_records(new/'source',100);assert h==hashes['tydi'] and {tuple(str(x[k]) for k in KEY):x for x in r}==maps['tydi']
    return maps,hashes,report

def recount(runs,maps,hashes,out,token=None):
    from transformers import AutoTokenizer
    import transformers
    assert transformers.__version__=='4.56.2',transformers.__version__
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    summary=[];diffs=[];errors=[]
    for mid in sorted({k[0] for k in runs}):
        entries=[(k,d,m) for k,(d,m) in runs.items() if k[0]==mid];rev={m['revision'] for k,d,m in entries};assert len(rev)==1;revision=next(iter(rev))
        print('TOKENIZER:',mid,revision,flush=True)
        try:
            tok=AutoTokenizer.from_pretrained(mid,revision=revision,token=token or False,padding_side='left');tok.pad_token=tok.pad_token or tok.eos_token
            if isinstance(tok.chat_template,str):tok.chat_template=re.sub(r'''strftime_now\(["']%d %B %Y["']\)''','"06 December 2026"',tok.chat_template)
            th=sha(json.dumps(tok.chat_template,ensure_ascii=False).encode());cache={}
        except Exception as e:
            errors.append({'model':mid,'error_type':type(e).__name__,'error':str(e)[:1000]});print('TOKENIZER BLOCKED:',mid,type(e).__name__,flush=True);continue
        for k,d,m in entries:
            _,task,arm=k
            try:
                assert m['hashes']==hashes[task],('source hash',k)
                assert th==m.get('template_sha',m.get('template_sha256')),('template hash',k)
                keys=list(map(tuple,d[KEY].to_numpy()));old='template_sha256' in m;arabic=arm.endswith('arabic')
                for key,cl,g in zip(keys,d.cluster_id,d.gold):
                    r=maps[task][key];assert str(r['cluster_id'])==str(cl) and r['gold']==read_gold(g),('source alignment',k,key)
                # Reconstruct archived prompt style exactly. No generation or model weights.
                missing=list(dict.fromkeys(key for key in keys if (task,arabic,old,key) not in cache))
                for i in range(0,len(missing),32):
                    kk=missing[i:i+32];texts=[]
                    for key in kk:
                        p=maps[task][key]['prompt'];p=localize(task,p) if arabic else p
                        kw={'enable_thinking':False} if 'Qwen3' in mid or 'SmolLM3' in mid else {}
                        if not old:kw['date_string']='06 December 2026'
                        texts.append(tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True,**kw))
                    lens=[len(ids) for ids in tok(texts,add_special_tokens=False,padding=False,truncation=False,verbose=False)['input_ids']]
                    for key,n in zip(kk,lens):cache[task,arabic,old,key]=n
                nbad=0;maxdiff=0
                for key,saved in zip(keys,d.input_tokens):
                    n=cache[task,arabic,old,key];delta=n-int(saved)
                    if delta:
                        nbad+=1;maxdiff=max(maxdiff,abs(delta));diffs.append(dict(model=mid,task=task,arm=arm,split=key[0],language=key[1],item_id=key[2],saved=int(saved),recount=n,delta=delta))
                summary.append(dict(model=mid,task=task,arm=arm,revision=revision,rows=len(d),matched=len(d)-nbad,mismatches=nbad,max_abs_diff=maxdiff,template_hash_match=True))
                print(task,arm,len(d)-nbad,'/',len(d),flush=True)
            except Exception as e:
                errors.append(dict(model=mid,task=task,arm=arm,error_type=type(e).__name__,error=str(e)[:1000]));print('ARM BLOCKED:',k,type(e).__name__,str(e)[:300],flush=True)
            pd.DataFrame(summary,columns=['model','task','arm','revision','rows','matched','mismatches','max_abs_diff','template_hash_match']).to_csv(out/'tokenizer_arm_summary.csv',index=False)
            pd.DataFrame(diffs,columns=['model','task','arm','split','language','item_id','saved','recount','delta']).to_csv(out/'tokenizer_mismatches.csv',index=False)
            (out/'tokenizer_errors.json').write_text(json.dumps(errors,indent=2))
        del tok,cache;gc.collect()
    # Also write when every model fails.
    pd.DataFrame(summary,columns=['model','task','arm','revision','rows','matched','mismatches','max_abs_diff','template_hash_match']).to_csv(out/'tokenizer_arm_summary.csv',index=False)
    pd.DataFrame(diffs,columns=['model','task','arm','split','language','item_id','saved','recount','delta']).to_csv(out/'tokenizer_mismatches.csv',index=False)
    (out/'tokenizer_errors.json').write_text(json.dumps(errors,indent=2))
    return {'expected_rows':78100,'expected_arms':50,'checked_rows':sum(x['rows'] for x in summary),'matched_rows':sum(x['matched'] for x in summary),'mismatches':len(diffs),'checked_arms':len(summary),'errors':len(errors),'complete':len(summary)==50 and sum(x['rows'] for x in summary)==78100 and not errors and not diffs,'output_token_reconstruction':'not possible exactly from decoded text; no generation repeated'}
