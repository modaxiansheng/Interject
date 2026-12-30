from pathlib import Path as P
import os,math,csv,collections,json,re,hashlib
D=P(__file__).resolve().parent
U=D.parent
V=U/'vpg_cl_c1224'; L=U/'lto_c1225'
K=U/'old_task_cl_c1226/kn2_c1226'
assert D.name=='ij_rotation29' and __debug__
def sha(b):return hashlib.sha256(b).hexdigest()
def write(k,s):
 p=D/k
 if p.exists(): assert p.read_text()==s,k
 else:p.write_text(s)
def tkey(x):return x['suite'].split('_')[1]+':'+str(int(x['task']))
def key(x):return x['suite'],int(x['task']),int(x['init_state'])
def meta(path):return [json.loads(l)['meta']for l in path.open() if l.strip()]
def rd(n):return list(csv.DictReader(n.open()))
fold=json.load((L/'folds.json').open())['fold']
assert collections.Counter(fold.values())=={f:8 for f in range(1,6)}
def h(k):return sha(('interject-rotation-20261229/'+str(k)).encode())
ex=set(key(x)for n in ('extra_excluded','jobs_known','jobs_new')for x in rd(K/(n+'.csv')))
old=[]
for f,pat in (('transfer_c1228','jobs*plain.csv'),('ij_motion28','jobs_*.csv'),('ij_residual28','jobs_*.csv'),('ij_margin28','jobs_*.csv')):
 paths=sorted((U/f).glob(pat));assert paths
 for p in paths:ex.update(key(x) for x in rd(p));old.append(p)
pool=rd(D/'pool.csv')
assert len(pool)==len(set(map(key,pool)))==8000
ex.update(key(x)for x in pool if x['branch_data_with_this_init_state'])
g=collections.defaultdict(list)
for r in pool:
 f=fold[tkey(r)]
 assert (f==1)==bool(int(r['heldout_task']))
 if f>1 and key(r)not in ex:g[key(r)[:2]].append(r)
assert len(g)==128
sets={f:[]for f in range(2,6)}
for (suite,task),rows in sorted(g.items()):
 assert len(rows)>=16
 for x in sorted(rows,key=lambda x:h(key(x)))[:16]:
  i=int(x['init_state']); f=fold[tkey(x)]
  sets[f].append(dict(id=f'rotate29|{suite}|t{task}|s{i}|e{900+i}',suite=suite,task=task,init_state=i,env_seed=i+900,max_steps=int(x['max_steps'])))
allkeys={key(x)for v in sets.values()for x in v}
assert not (allkeys & ex) and len(allkeys)==2048
cfg={}
check=[*old,L/'folds.json',*sorted(V.glob('*.py')),V/'c_vcl_node.sh',*sorted(K.glob('*.csv'))]
for f in sets:
 d=L/f'data/f{f}'
 run=L/f'runs/f{f}_s0'
 assert (run/'DONE').exists() and json.load((run/'train_meta.json').open())['args']['seed']==0
 src={k for k,v in fold.items()if v not in (1,f)}
 for k in ('pairs_train','states_val','groups_val'):
  p=d/(k+'.jsonl');check.append(p);z=meta(p)
  seen=set(tkey(j)for j in z)
  assert seen<=src and (k=='groups_val' or seen==src)
  for j in z:
   assert tkey(j)==j['task_key']
   st=int(re.search(r'\|s(\d+)\|',j['id'])[1])
   assert (j['suite'],int(j['task']),st) not in allkeys
 tr=collections.defaultdict(list)
 val=run/'val.jsonl'
 for row in map(json.loads,val.open()):
  m=row['meta'];assert tkey(m) in src and m['split']=='val'
  a=[json.loads(v['text'])['action']for v in row['actions']]
  assert a.count('continue')==1 and len(a)>1 and len(a)==len(row['la'])==len(row['lb'])
  assert set(a)<={'continue','subgoal','retry','pregrasp','rephrase'}
  s=[float(x-y)for x,y in zip(row['la'],row['lb'])]
  tr[m['id']].append(max(x for x,k in zip(s,a)if k!='continue')-s[a.index('continue')])
 assert len(tr)==[121,128,141,132][f-2]
 margins=sorted(max(x)for x in tr.values());tau=max(0.,margins[math.ceil(.85*len(tr))-1])
 assert math.isfinite(tau)
 ad=run/'best_val'; ap=ad/'lora.pt'
 check.extend([val,run/'train_meta.json',run/'best_val.json',ap,ad/'lora_config.json'])
 cfg[f]=dict(adapter=str(ad),tau=tau,sha=sha(ap.read_bytes()),source_n=len(tr),source_crossed=sum(x>tau for x in margins),source=sorted(src))
 print(f,'source',len(src),'validation',len(tr),'tau',tau,'crossed',cfg[f]['source_crossed'])
 for typ,fs in [('sup',[f,(f-3)%4+2]),('plain',[f])]:
  arr=sorted([x for k in fs for x in sets[k]],key=lambda x:h(x['id']))
  assert len(arr)==(1024 if typ=='sup' else 512)
  for slot in range(4):
   sub=arr[slot::4]
   import io
   b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(sub[0]),lineterminator='\n');w.writeheader();w.writerows(sub)
   write(f'jobs_{f}_{slot}_{typ}.csv',b.getvalue())
write('config.json',json.dumps(dict(cfg=cfg,fold=fold),sort_keys=True,indent=1))
base=(V/'c_vcl_node.sh').read_text()
assert base.count('O="$V/runs/$RUN"')==1
write('node.sh',base.replace('O="$V/runs/$RUN"','O="$P/uni_v1/ij_rotation29/runs/$RUN"'))
for d in ['submit','runs','logs']:(D/d).mkdir(exist_ok=True)
check.extend(D/k for k in ('protocol.md','config.json','node.sh','run.sh','pool.csv','prepare.py','submit.py'))
check.extend(sorted(D.glob('jobs_*.csv')))
write('SHA256SUMS',''.join(sha(p.read_bytes())+'  '+str(p)+'\n' for p in check))
print('pin',sha((D/'SHA256SUMS').read_bytes()),'max_cap',max(x['max_steps']for v in sets.values()for x in v))
