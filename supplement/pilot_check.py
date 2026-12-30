"""Recalculate the supervisor's validation estimate. Sampled tasks are bootstrap clusters."""
import numpy as np,json
from pathlib import Path
X=json.loads((Path(__file__).parent/'receipts/pilot.json').read_text())
assert len(X)==174 and sum(map(len,X))==376
assert sum(v[-1] is not None for r in X for v in r)==154
def one(rows):
 for ck,t,success,acts in rows:
  if acts is None:continue
  scores=[a-b for arm,y,a,b in acts]
  c,=[i for i,a in enumerate(acts) if a[0]=='cont']
  h=max((i for i in range(len(scores))if i!=c),key=scores.__getitem__)
  if scores[h]-scores[c]>11.346365502802655:return float(acts[h][1]-acts[c][1]),1
 return 0.,0
def recompute(data):
 val,act=map(np.array,zip(*map(one,data)))
 status=np.array([row[0][2]for row in data],bool)
 weights=np.where(status,.52/status.sum(),.48/(len(data)-status.sum()))
 tasks,ix=np.unique([row[0][1]for row in data],return_inverse=True)
 v=np.bincount(ix,weights*val);w=np.bincount(ix,weights)
 rng=np.random.default_rng(20261229);n=len(tasks);draw=[]
 for i in range(40):
  m=rng.multinomial(n,[1./n]*n,5000)
  draw.extend((m@v)/(m@w))
 print(len(data),status.sum(),n,act.sum(),val.sum(),100*v.sum(),np.percentile(100*np.array(draw),[2.5,97.5]))
recompute([r for r in X if any(q[-1]is not None for q in r)])
recompute(X)
