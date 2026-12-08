import csv,io,sqlite3,tempfile,json
from pathlib import Path
from runner import *
# Fake multilingual aligned XNLI; exercise loader, determinism and labels.
f=io.StringIO();w=csv.DictWriter(f,fieldnames=['language','pairID','gold_label','sentence1','sentence2','promptID'],delimiter='\t');w.writeheader()
for i in range(10):
    for l in XNLI:w.writerow(dict(language=l,pairID=str(i),gold_label='neutral',sentence1=f'{l} p',sentence2=f'{l} h',promptID='p'+str(i)))
a=xnli_rows(f.getvalue().encode(),'calibration',4,42);assert len(a)==60 and a==xnli_rows(f.getvalue().encode(),'calibration',4,42);assert {r['gold'][0] for r in a}=={'B'}
# XQuAD article-disjoint split shared across languages.
docs={l:{'data':[{'paragraphs':[{'context':l,'qas':[{'id':f'{i}-{j}','question':'?', 'answers':[{'text':l}]} for j in range(4)]}]} for i in range(6)]} for l in XQUAD}
b=xquad_rows(docs,8,42);assert len(b)==176;assert not ({r['cluster_id'] for r in b if r['split']=='calibration'} & {r['cluster_id'] for r in b if r['split']=='test'})
assert score('xnli',' B. ',['B'])['correct']==1
assert score('xnli','The answer is B',['B'])['valid']==0
assert score('xquad',' القاهرة! ',['القاهرة'])['correct']==1
assert score('xquad','',['القاهرة'])['correct']==0
assert char_f1('ab','ac')==.5
with tempfile.TemporaryDirectory() as d:
    db=sqlite3.connect(':memory:');db.execute('CREATE TABLE results (key TEXT PRIMARY KEY,value TEXT)');r=dict(split='test',language='ar',item_id='1',input_tokens=10,output_tokens=2,correct=1);db.execute('INSERT INTO results VALUES (?,?)',('x',json.dumps(r)))
    assert not save_export(db,Path(d),{},2)['complete']; assert save_export(db,Path(d),{},1)['complete'];assert list(csv.DictReader(open(Path(d)/'eval.csv')))[0]['cost']=='18'
print('Data alignment, article split, scoring, checkpoint export tests passed.')
