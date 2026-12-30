from pathlib import Path as P
import json,hashlib,collections,csv,subprocess,sys
Q=P.cwd();U=Q.parent;K=U/'old_task_cl_c1226/kn2_c1226'
assert Q.name=='ij_vision29'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return list(csv.DictReader(f.open()))
def key(x):return x['suite'],int(x['task']),int(x['init_state'])
def rank(x):return hashlib.sha256(('image29/'+repr(x)).encode()).hexdigest()
states=U/'exp2_c1225/data/states_train.jsonl'
orig=K/'make_table.py'
z=orig.read_text()
assert "p[1], int(p[2][1:])" in z
for label in (True,False):
 target='table.json' if label else 'task.json'
 code=z if label else z.replace("p[1], int(p[2][1:])","p[1].rsplit('_',1)[0], int(p[2][1:])")
 subprocess.run([sys.executable,'-I','-',str(states),target],input=code,text=True,check=True)
assert json.load(open('table.json'))==json.load((U/'ij_margin28/table.json').open())
assert sha(P('hist.json'))==sha(U/'ij_margin28/hist.json')
pool=U/'transfer_c1228/pool.csv'
check=[states,orig,pool,U/'ij_margin28/hist.json',U/'ij_margin28/table.json',U.parent/'c_env.sh',*sorted((U/'vpg_cl_c1224').glob('*.py'))]
def keys(files):
 assert files
 check.extend(files)
 return set(key(x) for f in files for x in read(f))
ex=keys([K/'extra_excluded.csv',U/'ij_seed29/cal.csv'])
for d in ['ij_motion28','ij_residual28','ij_margin28']:ex.update(keys(list((U/d).glob('jobs*.csv'))))
supervised=keys([K/'jobs_known.csv',K/'jobs_new.csv'])
rot=keys(list((U/'ij_rotation29').glob('jobs*plain.csv')))
old=keys(list((U/'transfer_c1228').glob('jobs*plain.csv')))
print('test sets',len(ex),len(supervised),len(old),len(rot))
def kind(k):return 3 if k in supervised else (2 if k in old else (1 if k in rot else 0))
groups=collections.defaultdict(list)
for r in read(pool):
 if not r['branch_data_with_this_init_state'] and key(r) not in ex: groups[key(r)[:2]].append(r)
assert len(groups)==160
jobs=collections.defaultdict(list)
ledger={};counts=collections.Counter()
for pair in sorted(groups):
 arr=sorted(groups[pair],key=lambda r:(kind(key(r)),rank(key(r))))
 assert len(arr)>=8,(pair,len(arr))
 for r in arr[:8]:
  suite,t,i=key(r);tag='pilot' if int(r['heldout_task']) else 'train'
  group=(suite.split('_')[1],t)
  uid=f'input29|{suite}|t{t}|s{i}|e{1300+i}'
  assert uid not in ledger
  ledger[uid]=kind(key(r))
  jobs[tag,group].append(dict(id=uid,suite=suite,task=t,init_state=i,env_seed=1300+i,max_steps=r['max_steps']))
assert len(ledger)==1280 and len(jobs)==40
P('overlap.json').write_text(json.dumps(ledger,sort_keys=True))
print('overlap strata',collections.Counter(ledger.values()))
for tag in ('pilot','train'):
 blocks=[v for (b,k),v in sorted(jobs.items(),key=lambda a:rank(a[0])) if b==tag]
 for i in range(3):
  rows=sorted([r for z in blocks[i::3] for r in z],key=lambda r:rank(r['id']))
  with open('jobs_'+tag+'_'+str(i)+'.csv','w') as h:
   w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  print(tag,i,len(rows))
for k in ('logs','submit','runs'):(Q/k).mkdir(exist_ok=True)
check.extend(x for x in Q.iterdir() if x.is_file() and x.name!='SHA256SUMS')
P('SHA256SUMS').write_text(''.join(sha(f)+'  '+str(f)+'\n' for f in sorted(set(check))))
