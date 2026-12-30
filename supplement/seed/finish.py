import math,json,sys,csv,re,hashlib
from pathlib import Path as P
k,mode=sys.argv[1:]
root=P('runs')/k
train=root/'model' if k!='0' else P('../../sup/runs/lpv2_image_1224c')
def read(p):return json.loads(p.read_text())
ref=read(P('../../sup/runs/lpv2_image_1224c/train_meta.json'))
cfg=read(train/'train_meta.json')
assert cfg['args']['seed']==int(k) and cfg['data']['train_examples']==2968
assert all(cfg['args'][a]==v for a,v in ref['args'].items() if a not in ('out','seed'))
assert read(train/'best_val.json')['selected_by']=='val'
if mode=='model':
 print(hashlib.sha256((train/'best_val/lora.pt').read_bytes()).hexdigest())
 sys.exit()
items=[r for f in (root/mode/'sup').glob('out_*.jsonl')for r in map(json.loads,f.open()) if not r['program_error']]
file='cal.csv' if mode=='cal' else 'jobs_'+mode+'.csv'
assert sorted(r['id'] for r in items)==sorted(r['id']for r in csv.DictReader(open(file)))
assert all(0<=r['n_queries']<=3 and r['n_interventions']<=1 for r in items)
if mode=='cal':
 assert len(items)==128 and all(not r['n_interventions'] for r in items)
 peaks=[]
 for r in items:
  values=[q['margin']for q in r['interventions']if q['margin'] is not None]
  assert all(math.isfinite(z) for z in values)
  peaks.append(max(values,default=-math.inf))
 tau=max(0.,sorted(peaks)[math.ceil(.85*len(peaks))-1])
 record=dict(tau=tau,calibration=len(items),no_margin=peaks.count(-math.inf),crossed=sum(x>tau for x in peaks))
 f=root/'threshold.json'
 if f.exists():assert read(f)==record
 else:f.write_text(json.dumps(record))
