"""Independent paired task check of the first-stall study. Never read pilot terminal fields."""
from pathlib import Path
import numpy as np, json, gzip, hashlib
from scipy import stats
from collections import Counter
root=Path(__file__).resolve().parent
for tag in ['pilot','formal']:
 doc=json.load(gzip.open(root/(tag+'.json.gz')))
 units=root/tag/'code/rt'
 fn=units/'SHA256SUMS'
 assert hashlib.sha256(fn.read_bytes()).hexdigest()==doc['manifest']
 for line in fn.read_text().splitlines():
  digest,name=line.split()
  if name in ['q_node.py','run.sh','submit.py']:continue
  assert hashlib.sha256((units/name).read_bytes()).hexdigest()==digest
 starts=list(doc['starts'].values())
 out=json.loads((root/(tag+'.summary.json')).read_text())
 tasks=sorted(json.loads((units/'tasks.json').read_text()))
 assert sorted(set(r['task'] for r in starts))==tasks and len(tasks)==10
 blocks=[70] if tag=='pilot' else range(71,81)
 arms=['plain','rule','reach']
 assert Counter((r['task'],r['condition'],r['seed']//100000) for r in starts)==Counter({(t,c,i):10 for i in blocks for t in tasks for c in ['clean','rand']})
 assert all(set(r['arms'])==set(arms) for r in starts)
 if tag=='pilot':
  assert all('y' not in a for r in starts for a in r['arms'].values())
  continue
 for label in ['both','clean','rand']:
  x=out[label]
  data=sorted([r for r in starts if label=='both' or r['condition']==label],key=lambda r:r['task'])
  z=np.array([[r['arms'][k]['y'] for k in arms]for r in data],int).reshape(10,-1,3)
  h=np.array([[r['arms'][k]['act']!='continue'for k in arms] for r in data],bool).reshape(z.shape)
  assert z.shape[1] in (100,200) and np.isin(z,[0,1]).all() and not h[:,:,0].any()
  assert list(z.sum(axis=(0,1)))==[x['success'][a]for a in arms]
  assert h[:,:,1].sum()==x['reset'] and h[:,:,2].sum()==x['executed']
  def same(v,s):
   m=np.mean(v)
   lo,hi=stats.ttest_1samp(v,0).confidence_interval() if np.ptp(v)>0 else (m,m)
   np.testing.assert_allclose([m,lo,hi],[s[k]for k in ['pp','lo','hi']],atol=1e-9)
  for i,j in [(2,0),(2,1),(1,0)]:
   r=x['contrasts'][arms[i]+'-'+arms[j]]
   change=z[:,:,i]-z[:,:,j]
   for sign,name in [(1,'gains'),(-1,'losses')]:
    assert (change==sign).sum()==r[name]
    assert ((change==sign)&~h[:,:,i]&~h[:,:,j]).sum()==r['idle_'+name]
   same(change.mean(axis=1)*100,r)
   if j==0:
    for a in ([46.6,27.9] if i==2 else [15.2]):
     f=r['forecast'][str(a)]
     same((100*change-a*h[:,:,i]).mean(axis=1),f['error'])
     np.testing.assert_allclose(f['predicted'],h[:,:,i].mean()*a,atol=1e-9)
print('RoboTwin paired task checks passed.')
