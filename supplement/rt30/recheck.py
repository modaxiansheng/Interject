"""Serial recovery of a guarded expert-cache miss, with the same claim and guard as rollout workers."""
from pathlib import Path as P
import os,sys,json,subprocess as sp,time,hashlib,collections,re
E=os.environ
D=P(__file__).resolve().parent
Q=D.parent
V=P(E['V'])
sys.path[:0]=[str(Q),str(V)]
import node as N
from schedule import offset
root=Q/'runs'
claims=N.Claims(str(root),900)
targets=collections.Counter()
for f in (root/'nodes').glob('*/unit_plain.*.tail.log'):
 u=f.name[len('unit_'):-len('.tail.log')]
 logs=f.read_text(errors='ignore').splitlines()
 for i,l in enumerate(logs):
  if not l.startswith('c_loud.InfraError: InfraError in expert check: two different errors for one seed:'):continue
  keys=[s.split()[2]for s in logs[:i]if s.startswith('EXPERT_RETRY seed ')]
  if keys:targets[(u,int(keys[-1]))]+=1
print('SCREEN_EXCEPTION_SUMMARY',len(targets),flush=True)
def perform(u,seed,count):
 a,b,c,task=u.split('.')
 lo=offset(int(b))
 assert a=='plain' and c in ['rand','clean']and task in json.loads((Q/'tasks.json').read_text())
 f=root/'cache'/(u+'.jsonl')
 old=f.read_bytes()
 cache=list(map(json.loads,old.splitlines()))
 if any(int(k['key'].split('|')[-1])==seed for k in cache):return
 if seed!=lo+len(cache):
  print('SCREEN_REVIEW_REQUIRED',u,seed,len(cache),flush=True);return
 cfg={'rand':'demo_randomized','clean':'demo_clean'}[c]
 prefix=task+'|'+cfg+'|'
 assert [v['key']for v in cache]==[prefix+str(i)for i in range(lo,seed)] and old.endswith(b'\n') and sum(r['ok'] for r in cache)<10
 dest=D/(N.JN+'.'+u+'.'+str(seed)+'.candidate')
 assert not dest.exists() and claims.beat(u)
 cmd=[E['ERT']+'/bin/python','-u',E['H']+'/gx_worker.py',str(D/'screen.py'),task,c,str(lo),str(seed),str(dest)]
 p=sp.Popen(cmd,env=N.sim_env(0,RULE_SR=str(V/'sup_rt'),VPGCL_ALLOW_EVAL='1'),cwd=E['RT'])
 try:
  for _ in range(180):
   try:p.wait(timeout=10);break
   except sp.TimeoutExpired:assert claims.beat(u)
 finally:
  if p.poll() is None:p.kill();p.wait()
 if p.returncode:
  print('SCREEN_FAILED',u,p.returncode,flush=True);return
 new=dest.read_bytes()
 assert new.endswith(b'\n')and len(new.splitlines())==1
 rec=json.loads(new)
 assert rec['key']==prefix+str(seed) and type(rec['ok'])is bool
 assert claims.beat(u) and not (root/'done'/(u+'.json')).exists() and old==f.read_bytes()
 tmp=dest.with_suffix('.prepared')
 with tmp.open('xb')as fp:
  fp.write(old+new);fp.flush();os.fsync(fp.fileno())
 assert old==f.read_bytes() and claims.beat(u)
 tmp.replace(f)
 event=dict(unit=u,candidate=seed,interrupted=count,before=hashlib.sha256(old).hexdigest(),after=hashlib.sha256(old+new).hexdigest(),record=hashlib.sha256(new).hexdigest(),accepted=rec['ok'])
 with (D/'screen_log.jsonl').open('a')as out:out.write(json.dumps(event,sort_keys=True)+'\n')
 print('SCREEN_CACHED',u,seed,flush=True)
for (u,seed),count in sorted(targets.items()):
 if count<3 or not claims.take(u):continue
 try:perform(u,seed,count)
 finally:claims.release(u)
