"""Form a fixed-point-free cyclic permutation of comparable multi-view windows."""
import json,csv,sys,hashlib,collections
from pathlib import Path as P
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rank(uid,j):return hashlib.sha256(('donor29/'+uid+'/'+str(j)).encode()).hexdigest()
def pair(observations):
 pool=collections.defaultdict(list)
 for uid,r in observations.items():
  for j in range(len(r['windows'])):pool[(r['suite'],int(r['task']),j)].append(uid)
 out={uid:{} for uid in observations}
 for (s,t,j),ids in sorted(pool.items()):
  if len(ids)<2:continue
  order=sorted(ids,key=lambda u:rank(u,j))
  for a,b in zip(order,order[1:]+order[:1]):
   assert a!=b and observations[a]['init_state']!=observations[b]['init_state']
   w=observations[b]['windows']
   assert w[j]['step']>(0 if j==0 else w[j-1]['step'])
   group=([w[j-1]['ext']] if j else [])+[w[j]['ext'],w[j]['wrist']]
   out[a][str(j)]=dict(donor=b,files=group)
  assert sorted(ids)==sorted(out[x][str(j)]['donor']for x in ids)
 return out
if __name__=='__main__':
 root=P(sys.argv[1]);arms=sys.argv[2:]
 jobs={r['id']:r for r in csv.DictReader((root/'jobs.csv').open())}
 for arm in arms:
  rr=[r for f in sorted((root/arm).glob('out_*.jsonl')) for r in map(json.loads,f.open()) if not r['program_error']]
  assert sorted(x['id']for x in rr)==sorted(jobs)
  if arm!='reference':continue
  obs={}
  for r in rr:
   uid=r['id'];windows=[]
   assert r['n_interventions']==0
   for j,q in enumerate(r['interventions']):
    row=q['raw']['saved'];assert row['step']==q['step']
    for c in ('ext','wrist'):
     path,digest=row[c];assert sha(P(path))==digest
    windows.append(row)
   obs[uid]=dict(jobs[uid],windows=windows)
  mapping=pair(obs)
  p=root/'windows.json'
  if p.exists():assert json.load(p.open())==mapping
  else:p.write_text(json.dumps(mapping,sort_keys=True))
  print('permutable windows',sum(map(len,mapping.values())),flush=True)
