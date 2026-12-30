import csv,hashlib,json,collections,shutil,re
from pathlib import Path as P
Q=P.cwd()
U=Q.parent
P0=U.parent
K=U/'old_task_cl_c1226/kn2_c1226'
A=P0/'sup/runs/lpv2_image_1224c'
assert Q.name=='ij_seed29'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return list(csv.DictReader(f.open()))
def key(r):return r['suite'],int(r['task']),int(r['init_state'])
def rank(r):return hashlib.sha256(('neutral29'+str(key(r))).encode()).digest()
check=[U/'transfer_c1228/pool.csv',K/'extra_excluded.csv',K/'jobs_known.csv',K/'jobs_new.csv']
exclude=set(key(r) for f in check[1:] for r in read(f))
for directory,pattern in (('transfer_c1228','jobs*plain.csv'),('ij_rotation29','jobs*plain.csv'),('ij_motion28','jobs*.csv'),('ij_residual28','jobs*.csv'),('ij_margin28','jobs*.csv')):
 files=list((U/directory).glob(pattern));assert files
 check+=files
 exclude.update(key(r) for f in files for r in read(f))
pool=collections.defaultdict(list)
for r in read(check[0]):
 if r['heldout_task']=='0' and not r['branch_data_with_this_init_state'] and key(r) not in exclude:pool[key(r)[:2]].append(r)
assert len(pool)==128,len(pool)
jobs=[]
for group in sorted(pool):
 x=min(pool[group],key=rank)
 s,t,i=key(x)
 jobs.append(dict(id=f'cal29|{s}|t{t}|s{i}|e{1100+i}',suite=s,task=t,init_state=i,env_seed=1100+i,max_steps=x['max_steps']))
with open('cal.csv','w')as h:
 w=csv.DictWriter(h,fieldnames=list(jobs[0]));w.writeheader();w.writerows(jobs)
for name,n in [('known',1024),('new',384)]:
 p=K/f'jobs_{name}.csv';assert len(read(p))==n
 shutil.copy(p,Q/p.name)
plain=list((K.parent/'input/plain').glob('out_*.jsonl'))
truth=[json.loads(l)['id'] for f in plain for l in f.open() if not json.loads(l).get('program_error')]
assert sorted(truth)==sorted(r['id']for p in Q.glob('jobs_*.csv')for r in read(p)),len(truth)
check.extend(plain)
old={}
for s in (A/'job.log').read_text().splitlines():
 m=re.fullmatch(r'([a-f0-9]{64})  (.+)',s)
 if m:
  f=P0/m[2]; assert sha(f)==m[1],str(f)
  check.append(f);old[f.name]=m[1]
assert all(f in old for f in ('train_sup.py','vis_sup_lpv.py','sup_tok.py','pairs_train.jsonl','groups_val.jsonl')),old.keys()
check.extend([A/'best_val/lora.pt',A/'best_val/lora_config.json',A/'train_meta.json',A/'best_val.json',P0/'c_env.sh',P0/'a_env.sh',P0/'uni_vis_1224/c_lpv2_train_1224.sh'])
check.extend(sorted((U/'vpg_cl_c1224').glob('*.py')))
nodes=(U/'transfer_c1228/node.sh').read_text()
assert 'uni_v1/transfer_c1228/runs' in nodes
(Q/'node.sh').write_text(nodes.replace('uni_v1/transfer_c1228/runs','uni_v1/ij_seed29/runs'))
orig=(P0/'uni_vis_1224/c_lpv2_train_1224.sh').read_text().split('GV="$D/groups_val.jsonl"')[0]
orig=re.sub('O="[^"]*lpv2_[^"]*"','O="$SEED_OUTPUT"',orig).replace('--loss dpo_sft','--seed "$SLOT" --loss dpo_sft')
assert 'O="$SEED_OUTPUT"' in orig and '--seed "$SLOT"' in orig
(Q/'train.sh').write_text(orig+'\n')
for k in ('logs','submit','runs'):(Q/k).mkdir(exist_ok=True)
check+=list(x for x in Q.iterdir() if x.is_file() and x.name!='SHA256SUMS')
(Q/'SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p)+'\n' for p in sorted(set(check))))
print(len(jobs),'calibration,',len(truth),'test starts. Training data and code match seed 0.')
