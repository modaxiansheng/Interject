"""Reconstruct the first-stall coverage and matched comparisons without using any pilot outcomes."""
import json,gzip,sys,numpy as np,collections,hashlib
from pathlib import Path as P
from scipy.stats import t
d=P(__file__).resolve().parent
def intervals(v):
 n=len(v);assert n==10
 h=float(t.ppf(.975,n-1)*np.std(v,ddof=1)/np.sqrt(n))
 z=float(np.mean(v))
 return dict(pp=z,lo=z-h,hi=z+h)
def counts(z):
 a=[r['arms']['reach']for r in z]
 return dict(n=len(z),stall=sum(v['first'] is not None for v in a),phrase=sum(v['phrase']for v in a),go=sum(v['go']for v in a),executed=sum(v['act']=='pregrasp' for v in a),reset=sum(r['arms']['rule']['act']=='retry'for r in z),active_tasks=len(set(r['task']for r in z if r['arms']['reach']['act']=='pregrasp')))
def detail(z):
 a=counts(z)
 a.update(success={k:sum(r['arms'][k]['y']for r in z) for k in ['plain','rule','reach']})
 return a
def compare(z,p,q):
 def by(task):return [r for r in z if r['task']==task]
 def diff(r):return r['arms'][p]['y']-r['arms'][q]['y']
 tasks=sorted({r['task']for r in z})
 v=[100.*np.mean([diff(r)for r in by(k)]) for k in tasks]
 def noact(r):return all(r['arms'][k]['act']=='continue'for k in [p,q])
 j=dict(gains=sum(diff(r)>0 for r in z),losses=sum(diff(r)<0 for r in z),idle_gains=sum(diff(r)>0 and noact(r) for r in z),idle_losses=sum(diff(r)<0 and noact(r)for r in z),**intervals(v))
 if q=='plain':
  rows=[np.mean([r['arms'][p]['act']!='continue' for r in by(k)])for k in tasks]
  j['forecast']={str(x):dict(predicted=float(np.mean(rows)*x),error=intervals(np.array(v)-np.array(rows)*x)) for x in ([46.6,27.9] if p=='reach' else [15.2])}
 return j
def read(k,n):
 x=json.load(gzip.open(d/(k+'.json.gz')))
 assert len(x['starts'])==n and x['manifest']==(d/k/'runlog/rt.pin').read_text().strip()
 assert {r['seed']//100000 for r in x['starts'].values()}==({70} if k=='pilot'else set(range(71,81)))
 assert set(collections.Counter((r['task'],r['condition']) for r in x['starts'].values()).values())=={n//20}
 return list(x['starts'].values())
def tables(z,live):
 out={}
 for subset in ['both','clean','rand']:
  rows=z if subset=='both' else [r for r in z if r['condition']==subset]
  u=out[subset]=(detail if live else counts)(rows)
  if live:u['contrasts']={p+'-'+q:compare(rows,p,q)for p,q in [('reach','plain'),('reach','rule'),('rule','plain')]}
 out['tasks']={k:(detail if live else counts)([r for r in z if r['task']==k])for k in sorted({r['task']for r in z})}
 return out
if __name__=='__main__':
 z=read('pilot',200)
 assert not any('y'in a for r in z for a in r['arms'].values())
 pilot=tables(z,False)
 print('Blind pilot',pilot['both'])
 (d/'pilot.summary.json').write_text(json.dumps(pilot,indent=2,sort_keys=True)+'\n')
 if '--formal' in sys.argv:
  assert pilot['both']['executed']>0
  report=tables(read('formal',2000),True)
  print(report['both'])
  (d/'formal.summary.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
