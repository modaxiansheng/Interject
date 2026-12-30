"""Run on project login node. Read-only. Exports anonymous records only after all checks pass."""
import sys,hashlib,collections,math,json,csv,zlib,re,subprocess,statistics
from pathlib import Path as P
U=P.cwd()
assert U.name=='uni_v1' and __debug__
mode=sys.argv[1]
dry=mode=='validate'
def rows(f):
 for l in f.open():
  if l.endswith('\n'):
   r=json.loads(l)
   if not r['program_error']:yield r
def csvrows(f):return list(csv.DictReader(f.open()))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def task(x):return x['suite'].split('_')[1]+':'+str(x['task'])
def shots(jobs,root,arm,old=False):
 expected={r['id']:r for r in csvrows(jobs)}
 assert len(expected)==len(csvrows(jobs))
 archived=root/arm
 assert archived.is_dir(),str(archived)
 fp=sha(jobs)
 if not old:assert sha(root/'jobs.csv')==fp
 seen=set()
 for f in sorted(archived.glob('out_*.jsonl')):
  for r in rows(f):
   if r['id'] not in expected and old:continue
   x=expected[r['id']]
   assert r['id'] not in seen
   seen.add(r['id'])
   for k in ('id','task','suite','init_state','env_seed','max_steps'):assert str(x[k])==str(r[k]),(f,k)
   i=r['identity']
   assert r['privileged_state'] is None and r['variant']=='vpg_cl_c1224'
   assert r['policy_seed']==zlib.crc32(r['id'].encode())
   assert 0<r['steps']<=r['max_steps']
   assert r['jobs_sha256']==i['jobs_sha256']
   if not old:assert i['jobs_sha256']==fp,(jobs,fp,i['jobs_sha256'])
   for k in ['env_code','vla_weights_sha256']:assert i[k]==ref[k],(f,k)
   qq=r.get('interventions')or []
   assert r['n_queries']==len(qq)<=3 and all(not q.get('server_error') and not q.get('test_bonus') for q in qq)
   assert sum(q['executed'] not in ('continue',None) for q in qq)==r['n_interventions']<=1
   if arm=='plain':assert not qq and i['policy']=='none'
   else:
    assert i['knobs']['ck']==60 and i['knobs']['max_queries']==3 and i['knobs']['max_interventions']==1 and i['knobs']['render_guard']=='1'
   yield r
 if not dry:assert seen==set(expected),(str(root),arm,len(seen),len(expected))
def load(p):return json.loads(p.read_text())
def scorer(r,ad,tau):
 i=r['identity'];s=i['server']
 assert s['adapter_sha256']==r['adapter_sha256']==ad and i['policy']=='supervisor'
 assert s['vis_mode']=='image' and s['vis_side']==384 and s['score_mode']=='reward'
 assert s['gate']=='uni_v1+vpg1' and not s.get('test_bonus') and float(s['tau'])==tau
 for q in r['interventions']:
  assert q['n_images']==2 and q['gate']==s['gate'] and float(q['tau'])==tau
  scores=[(json.loads(k),v) for k,v in q['scores'].items()]
  c,=[v for k,v in scores if k['action']=='continue']
  alts=[(k,v)for k,v in scores if k['action']!='continue']
  if not alts:assert q['decision']['action']=='continue';continue
  best,v=max(alts,key=lambda a:a[1]);assert abs((v-c)-q['margin'])<1e-5
  if v-c>tau:assert best==q['decision']
  else:assert q['decision']['action']=='continue'
def compact(r):
 z=dict(s=r['steps'],q=[])
 if not dry:
  assert r['success'] in (True,False)
  z.update(y=int(r['success']))
 for q in r.get('interventions') or []:
  v=q.get('raw')
  v=v if isinstance(v,dict) else {}
  vis=v.get('visual') or {}
  z['q'].append(dict(step=q['step'],stall=q['stalled'],act=q['executed'] or 'continue',closed=bool(q['obs']['gripper']['closed']),match=v.get('matched'),vote=vis.get('votes'),label=vis.get('choice'),donor=v.get('donor'),pick=v.get('pick'),cue=q['decision'].get('instruction'),obj=q['decision'].get('object')))
 return z
def add(key,r,arm,**info):
 props=dict(task=task(r),cond=r['suite'].split('_')[-1],state=r['init_state'],seed=r['policy_seed'],env=r['env_seed'],cap=r['max_steps'],**info)
 z=data.setdefault(key,dict(**props,arms={}))
 assert all(z[k]==v for k,v in props.items()) and arm not in z['arms']
 z['arms'][arm]=compact(r)
def audit_gate(r,arm,mapping):
 uid=r['id'];suffix=r['suite']+'|'+str(r['task'])
 info=r['identity']['table'];assert r['identity']['policy']==arm
 assert info['code_sha256']==sha(V/'worker.py')
 assert info['sha256']==sha(V/('task.json' if arm=='taskonly' else 'table.json'))
 key=r['suite'].rsplit('_',1)[0]+'|'+str(r['task'])if arm=='taskonly' else suffix
 entry=tables[arm=='taskonly'].get(key,{}).get('action')
 assert r['table_entry']==entry
 for j,q in enumerate(r['interventions']):
  raw=q['raw'];assert raw['query_index']==j and raw['prior']==entry
  assert q['executed'] in ('continue','pregrasp','retry',None)
  pick=None
  if arm=='reference':
   h=raw['saved'];assert h['step']==q['step'] and not r['n_interventions']
   for kind,img in [('ext','main'),('wrist','wrist')]:
    path,digest=h[kind]
    assert digest[:16]==q['imgs_sha'][img] and sha(P(path))==digest
  elif arm in ('lookup','taskonly'):
   if j==0:pick=entry
   assert raw['visual'] is None
  else:
   hist=histories[suffix];assert raw['hist']==hist
   stall=q['stalled'];closed=q['obs']['gripper']['closed']
   risk=hist['y']<=2;positive=entry=='pregrasp' and r['suite'].endswith(('_task','_swap'))
   v=raw['visual']
   eligible=False
   if not j and positive and hist['q']>0:pick=entry
   elif (not j and risk) or (stall and hist['y']<=4) or (j and risk and q['step']>=hist['end']):
    w=mapping[uid].get(str(j))
    assert raw['matched']==bool(w)
    label='uncertain'
    if arm!='absent' and w:
     eligible=True
     if arm=='shuffle':
      assert raw['donor']==w['donor']!=uid
      assert v['input_sha']==[digest for path,digest in w['files']]
     else:
      h=[r['interventions'][j-1]['imgs_sha']['main']] if j else []
      assert raw['donor']==uid and [a[:16]for a in v['input_sha']]==h+[q['imgs_sha']['main'],q['imgs_sha']['wrist']]
     label={'AB':'keep','BA':'miss'}.get(v['votes'],'uncertain')
     assert v['choice']==label and v['images']==2+int(j>0)
    if not(label=='keep' and closed)and(risk or positive or label=='miss'):pick='pregrasp'
   assert bool(v)==eligible
  assert pick==raw['pick'],(r['id'],arm,j)
  if pick is None:assert q['executed'] in ('continue',None)
  if pick=='retry':assert q['executed']=='retry'
  if pick=='pregrasp':assert q['executed'] in ('pregrasp','continue',None)
def completed(name):
 q=U/('ij_'+name+'29')
 n=len(list((q/'runs').glob('*/FINISHED')))
 return n==dict(rotation=32,vision=3,seed=3,repeat=3)[name]
D=U/'old_task_cl_c1226'
V=U/'ij_vision29'
ref=next(rows(next((D/'input/plain').glob('out*.jsonl'))))['identity']
tables=[load(V/'table.json'),load(V/'task.json')]
histories=load(V/'hist.json')
pins=json.loads(sys.argv[2])
for name in (['rotation','seed','vision','repeat'] if dry else [mode]):
 Q=U/('ij_'+name+'29')
 assert sha(Q/'SHA256SUMS')==pins[name],name
 if not dry:
  assert completed(name)
  subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=Q,check=True)
 data={};notes={};counts=collections.Counter()
 def available(root,arm):return not dry or (root/arm).is_dir()
 if name=='rotation':
  cfg=load(Q/'config.json')
  for f in range(2,6):
   ad=cfg['cfg'][str(f)];assert sha(P(ad['adapter'])/'lora.pt')==ad['sha']
   for a in ('sup','plain'):
    for i in range(4):
     path=Q/'runs'/f'f{f}_{i}_{a}'
     if not available(path,a):continue
     for r in shots(Q/f'jobs_{f}_{i}_{a}.csv',path,a):
      fold=cfg['fold'][task(r)]
      role='plain'
      if a=='sup':
       scorer(r,ad['sha'],ad['tau'])
       role='held' if f==fold else 'seen'
       assert (task(r)in ad['source'])==(f!=fold)
       assert f==fold or f==2+(fold-1)%4
      else:assert f==fold
      add(r['id'],r,role,fold=fold)
  target=2048;arms={'plain','held','seen'}
 if name=='seed':
  for group in ['known','new']:
   for r in shots(Q/f'jobs_{group}.csv',D/'input','plain',True):add(r['id'],r,'plain',split=group)
  for n in '012':
   home=Q/'runs'/n
   if not (home/'adapter.sha').exists() or not (home/'adapter.sha').stat().st_size:
    assert dry;continue
   ad=(home/'adapter.sha').read_text().strip()
   if dry and not (home/'cal/sup').is_dir():continue
   cal=[]
   for r in shots(Q/'cal.csv',home/'cal','sup'):
    scorer(r,ad,math.inf)
    assert r['n_interventions']==0
    cal.append(max((q['margin']for q in r['interventions'] if q['margin'] is not None),default=-math.inf))
   if not (home/'threshold.json').exists():assert dry;continue
   t=load(home/'threshold.json');tau=t['tau']
   assert len(cal)==128 and tau==max(0,sorted(cal)[math.ceil(.85*128)-1])
   notes[n]=dict(**t,adapter=ad)
   for group in ['known','new']:
    if not available(home/group,'sup'):continue
    for r in shots(Q/f'jobs_{group}.csv',home/group,'sup'):
     scorer(r,ad,tau);add(r['id'],r,'s'+n,split=group)
  target=1408;arms={'plain','s0','s1','s2'}
 if name in ('vision','repeat'):
  arms={'reference','actual','shuffle','absent','taskonly','lookup'} if name=='vision' else {'actual'}
  overlap=load(V/'overlap.json')
  for i in range(3):
   for group in ['pilot','train']:
    root=Q/'runs'/str(i)/group
    windows=V/'runs'/str(i)/group/'windows.json'
    mapping=load(windows) if windows.exists() else {}
    if not dry:assert mapping
    for a in sorted(arms):
     if not available(root,a):continue
     for r in shots(Q/f'jobs_{group}_{i}.csv',root,a):
      audit_gate(r,a,mapping)
      key=r['suite']+'|'+str(r['task'])
      add(r['id'],r,a,split=group,overlap=overlap[r['id']],history=histories[key],entry=tables[0].get(key,{}).get('action'))
  target=1280
 n=sum(len(x['arms']) for x in data.values())
 if dry:print(name,'technical verification',n,'records including archived controls',flush=True)
 else:
  assert len(data)==target and all(set(r['arms'])==arms for r in data.values())
  doc=dict(study=name,manifest=pins[name],starts=data,meta=notes)
  assert '/share-' not in json.dumps(doc)
  print(json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False))
