from analyze import read, rates, contrast, task_effects
from pathlib import Path as P
import json,hashlib
p=P(__file__).resolve().parent
v=read('vision')['starts']
for file,arm,alias in [('repeat','actual','rerun'),('absent','absent','isolated')]:
 w=read(file)
 assert w['manifest']==(p/'receipts'/(file+'.pin')).read_text().strip()
 assert set(v)==set(w['starts'])
 for k,r in w['starts'].items():
  assert {j:x for j,x in v[k].items()if j!='arms'}=={j:x for j,x in r.items()if j!='arms'}
  v[k]['arms'][alias]=r['arms'][arm]
out={}
for key in ['all','perfect_history']:
 r=[z for z in v.values() if key=='all' or z['history']['y']==5]
 a=rates(r);assert len(r)==(1280 if key=='all'else 632)
 if key!='all':
  assert all(a[k]['judged']==a[k]['acted']==0 for k in ['actual','absent','isolated','rerun','shuffle'])
 h=out[key]=dict(rates=a,contrasts=[])
 print(key,[(k,a[k]['solved'])for k in ['reference','actual','absent','isolated','rerun','shuffle']])
 for left,right in [('isolated','absent'),('actual','isolated'),('absent','reference')]:
  c=contrast(r,left,right)
  h['contrasts'].append(c)
  print(left,right,c['tasks'],c['wins'],c['losses'],round(c['pp'],3),round(c['lo'],3),round(c['hi'],3))
(p/'results/absent.summary.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
