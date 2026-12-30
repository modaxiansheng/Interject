"""Recompute each estimate from paired outcomes, then cross-check with an independent implementation."""
import sys,json,hashlib,math,subprocess
from pathlib import Path
from analyze import all_tests,read
D=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError("Enable Python assertions.")
def same(x,y):
 if isinstance(x,dict):
  assert x.keys()==y.keys()
  for k,v in x.items():same(v,y[k])
 elif isinstance(x,list):
  assert len(x)==len(y)
  for u,v in zip(x,y):same(u,v)
 elif isinstance(x,float):assert math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-9),(x,y)
 else:assert x==y,(x,y)
def effect(x,y):
 for a,b in [('pp','est'),('lo','lo'),('hi','hi')]:
  same(x[a],y[b])
 for k in ('holm','n','wins','losses','action_diff','flips_same_action'):
  if k in x and k in y:same(x[k],y[k])
for line in (D/'receipts/auxiliary.sha256').read_text().splitlines():
 h,name=line.split('  ')
 assert hashlib.sha256((D/name).read_bytes()).hexdigest()==h
for name,count in [('rotation',2048),('seed',1408),('vision',1280),('repeat',1280)]:
 v=read(name)
 assert v['manifest']==(D/'receipts'/(name+'.pin')).read_text().strip()
 assert len(v['starts'])==count
 for r in v['starts'].values():
  for a in r['arms'].values():
   assert a['y'] in (0,1) and 0<a['s']<=int(r['cap'])
   assert len(a['q'])<=3 and sum(q['act']!='continue' for q in a['q'])<=1
meta=json.loads((D/'receipts/metadata.json').read_text())
for k,items in meta['calibration'].items():
 assert len(items)==128
 same(max(0.,sorted(-math.inf if x is None else x for x in items.values())[108]),read('seed')['meta'][k]['tau'])
for r in read('rotation')['starts'].values():
 f=r['fold']
 for k in range(2,6):assert (r['task'] in meta['rotation']['cfg'][str(k)]['source'])==(f!=k)
ref=json.loads((D/'results/summary.json').read_text())
x=json.loads(json.dumps(all_tests(),allow_nan=False))
same(x,ref)
y=json.loads(subprocess.check_output([sys.executable,str(D/'independent.py'),str(D/'results')]))
assert not y['missing']
v=x['inputs']
for q,j in zip(v['primary'],['image','lookup']):effect(q,y['vision']['primary'][j])
effect(v['eligible_cells'],y['vision']['reachable_cells'])
effect(v['excess_disagreement'],y['vision']['excess_disagreement'])
same(v['opportunity']['with_donor'],y['vision']['leverage']['with_donor'])
for z in x['rotation']['contrasts']:effect(z,y['rotation'][z['left']+'-'+z['right']])
for f in range(2,6):
 for k in ['fold_','omit_']:effect(x['rotation'][k+str(f)],y['rotation'][k+str(f)])
effect(x['rotation']['drop_object'],y['rotation']['no_object'])
for k,k2 in zip(('s0','s1','s2','gap','drop_object'),('s0','s1','s2','mean','no_object')):
 effect(x['training'][k],y['seed'][k2])
same(x['training']['spread'],y['seed']['sd_over_seeds'])
print('Verified camera, metadata, rotation and seed estimates against archived values and independent calculation.')
for k in [*v['primary'],x['rotation']['contrasts'][0],x['training']['gap']]:
 print('%+.2f pp [%.2f, %.2f]'%(k['pp'],k['lo'],k['hi']))

if (D/'rt30/formal.summary.json').exists():
 import tempfile,shutil
 with tempfile.TemporaryDirectory() as td:
  target=Path(td)/'audit'
  target.mkdir()
  for rel in ['rt30','results','receipts','analysis']:
   shutil.copytree(D/rel,target/rel)
  for rel in ['analyze.py','report_absent.py','pilot_check.py']:
   shutil.copyfile(D/rel,target/rel)
  for args in [['report_absent.py'],['pilot_check.py'],['rt30/report.py','--formal'],['rt30/check.py']]:
   subprocess.run([sys.executable,*args],cwd=target,stdout=subprocess.DEVNULL,check=True)
  for f in ['results/absent.summary.json','rt30/pilot.summary.json','rt30/formal.summary.json']:
   same(json.loads((target/f).read_text()),json.loads((D/f).read_text()))
  print('Isolated no-image rerun and prospective first-stall study verified.')
