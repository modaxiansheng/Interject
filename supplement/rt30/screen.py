"""Check only a single unresolved expert seed. No episode outcomes can be read here."""
from pathlib import Path as P
import sys,os,hashlib,json
E=os.environ
V=P(E['V']);SR=V/'sup_rt'
sys.path[:0]=[str(V.parent/'rule_c1225'),str(SR/'vpg_cl_c'),str(SR/'vpg_rt'),str(SR)]
import rule_rt as rule
from rule_rt import M,VA
import rt_sim as RS
import c_loud as CLD
task,cond,offset,target,dest=sys.argv[1:]
seed=int(target);low=int(offset)
assert low<=seed<low+100000 and not P(dest).exists()
M.RC.EVAL_SEED0=low
CLD.install(M.RC,RS,VA)
assert RS.RTEnv.expert_check.__name__=='check'
def env():return RS.RTEnv(task,M.RC.CONFIGS[cond],test_num=100)
def check(e,k,path):
 try:
  M.CL.expert_cached(e,k,path)
 except CLD.InfraError as exc:
  if 'two different errors for one seed' not in str(exc):raise
  return False
 return True
e=env()
for i in range(4):
 if check(e,seed,dest):
  print('VALID_SCREEN',seed,'pass',i+1,'warmup',0,flush=True);sys.exit(0)
 assert not P(dest).exists()
for n in [1,3,10]:
 if seed-low<n:break
 e=env()
 for k in range(seed-n,seed):check(e,k,None)
 if check(e,seed,dest):
  print('VALID_SCREEN',seed,'pass',1,'warmup',n,flush=True);sys.exit(0)
 assert not P(dest).exists()
print('UNRESOLVED',seed,flush=True)
sys.exit(9)
