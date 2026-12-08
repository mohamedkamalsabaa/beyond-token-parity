"""Independent, CPU-only TyDiQA source audit. Requires pandas + pyarrow.
Usage: python tydi_source_check.py '/path/linguistic_justice_v08_results (1).zip'
No inference, internet, or model download. Reads archive without modifying it.
"""
import argparse,hashlib,io,json,random,zipfile
from collections import defaultdict
from pathlib import Path
import pandas as pd
LANG={'arabic':'ar','bengali':'bn','english':'en','finnish':'fi','indonesian':'id','korean':'ko','russian':'ru','swahili':'sw','telugu':'te'}
def sha(b):return hashlib.sha256(b).hexdigest()
def run(path):
 with zipfile.ZipFile(path) as z:
  p=json.loads(z.read('tydi_source_provenance.json'));assert p['revision']=='da78f23f9119363459acbaf46bf89426ff26c259';records={};seen=set();seen_articles=set()
  for part,split,seed,n in [('train','calibration',420,49881),('dev','test',421,5077)]:
   meta=p['files'][part];b=z.read('source/'+meta['name']);assert sha(b)==meta['sha256'];d=pd.read_parquet(io.BytesIO(b));assert len(d)==n and d.id.is_unique
   groups=defaultdict(list)
   for r in d.to_dict('records'):
    i=str(r['id']);lang=LANG.get(i.split('-')[0]);g=[str(x) for x in r['answers']['text'] if x]
    if lang is None or not g:continue
    title=str(r['title'] or '');context=r['context'];cluster=lang+':'+(title or sha(context.encode()))
    if i in seen or cluster in seen_articles:continue
    groups[lang].append((i,cluster,g,context,r['question']))
   assert set(groups)==set(LANG.values())
   for l in sorted(groups):
    chosen=random.Random(seed).sample(sorted(groups[l],key=lambda t:t[0]),100)
    for i,c,g,context,q in chosen:
     records[split,l,i]=(c,g,context,q);seen.add(i);seen_articles.add(c)
  assert len(records)==1800
  overlaps={}
  for l in sorted(LANG.values()):
   a=[v for k,v in records.items() if k[:2]==('calibration',l)];b=[v for k,v in records.items() if k[:2]==('test',l)]
   overlaps[l]={'cluster_overlap':len({v[0] for v in a}&{v[0] for v in b}),'exact_context_overlap':len({v[2] for v in a}&{v[2] for v in b}),'exact_context_question_overlap':len({v[2:] for v in a}&{v[2:] for v in b})};assert overlaps[l]['cluster_overlap']==0
  import ast
  arms=[n for n in z.namelist() if n.endswith('_tydi_english/raw.csv')];assert len(arms)==5
  checked=0
  for name in arms:
   df=pd.read_csv(io.BytesIO(z.read(name)),keep_default_na=False,dtype={'item_id':str,'cluster_id':str,'gold':str});assert len(df)==1800
   assert set(zip(df.split,df.language,df.item_id))==set(records)
   for r in df.itertuples(index=False):
    c,g,context,q=records[r.split,r.language,r.item_id]
    try:gold=json.loads(r.gold)
    except ValueError:gold=ast.literal_eval(r.gold)
    assert c==r.cluster_id and g==gold;checked+=1
  return {'source_revision':p['revision'],'independently_reconstructed_items':len(records),'matched_prediction_rows':checked,'overlaps':overlaps}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--output',default='tydi_independent_audit.json');a=p.parse_args();r=run(a.archive);Path(a.output).write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
