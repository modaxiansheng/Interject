"""Sensitivity of paired gains to tasks. Use all matched starts, including abstentions."""
from analyze import *
from collections import Counter
import itertools
def sensitivity(rows,a,b):
 n=len(rows);counts=Counter()
 for r in rows:counts[r['task']]+=r['arms'][a]['y']-r['arms'][b]['y']
 net=sum(counts.values()); m=len(counts)
 # Sign reversal at the task level is a symmetry diagnostic. It is not an episode i.i.d. test.
 mass={0:1}
 for delta in counts.values():
  new=Counter()
  for k,v in mass.items():new[k-delta]+=v;new[k+delta]+=v
  mass=new
 assert sum(mass.values())==2**m
 leave=[100*(net-j)/(n-n/m)for j in counts.values()]
 return dict(net=net,minimum=min(leave),maximum=max(leave),positive=sum(j>0 for j in counts.values()),tied=sum(j==0 for j in counts.values()),negative=sum(j<0 for j in counts.values()),sign_p=sum(v for k,v in mass.items()if abs(k)>=abs(net))/2**m)
def gates(rows,b):
 h=[j for r in rows for j in r['arms']['interject']['votes']]
 v={a:sum(act(r,'interject')==a for r in rows)for a in ('retry','pregrasp','subgoal')}
 v.update(queries=len(h),agree=sum(t in ('AB','BA')for t in h),keep=h.count('AB'),miss=h.count('BA'),cue=sum(r['arms']['interject'].get('cues',0)for r in rows),called=sum(bool(r['arms']['interject']['votes'])for r in rows))
 if b=='rc':
  v['forks']=sum(len({r['arms'][a]['path']for a in A})-1 for r in rows)
  v['badframes']=sum(r['bad']for r in rows)
 if b=='rt':
  v['prefix']={}
  for a in A[1:]:
   pairs=[]
   for r in rows:
    y=r['arms'][a];k=y['q'][-1][0] if act(r,a)!='continue'else r['cap']
    main={j[0]:j[1:]for j in r['arms']['plain']['prefix']if j[0]<=k}
    test={j[0]:j[1:]for j in y['prefix'] if j[0]<=k}
    if main or test:pairs.append(main==test)
   v['prefix'][a]=[sum(pairs),len(pairs)]
 return v
def diagnostic(x):
 # Partition only after computing the primary effects. No post-treatment subgroups in the estimand.
 failure=Counter()
 groups={}
 def flips(v,other):
  ds=[r['arms']['interject']['y']-r['arms'][other]['y']for r in v]
  return dict(n=len(v),gain=ds.count(1),loss=ds.count(-1),net=sum(ds))
 for y in (0,1):
  v=[r for r in x if r['arms']['plain']['y']==y]
  for r in v:
   h=r['arms']['interject']
   viewed=bool(h['votes'])
   did=act(r,'interject')!='continue'
   key='no_check' if not h['q'] else ('view_act'if did else 'view_hold') if viewed else ('hist_act'if did else 'hist_hold')
   assert h['q']or not did
   failure[str(y),key]+=1
  keys=['no_check','hist_hold','hist_act','view_hold','view_act']
  assert sum(failure[str(y),key]for key in keys)==len(v)
 for other in ['clock','lookup','rule']:
  m={}
  for what,i,j in [('neither',0,0),('baseline',0,1),('ours',1,0),('both',1,1)]:
   z=[r for r in x if (act(r,'interject')!='continue')==i and (act(r,other)!='continue')==j]
   m[what]=flips(z,other)
  for k,v in flips(x,other).items():assert v==sum(h[k]for h in m.values())
  groups[other]=m
 lat=sorted(z for r in x for z in r['arms']['interject']['elapsed'])
 assert all(v>=0 and math.isfinite(v) for v in lat)
 assert len(lat)==sum(len(r['arms']['interject']['votes']) for r in x)
 return dict(reference={c:[failure[c,k] for k in keys]for c in ['0','1']},groups=groups,
             timed=len(lat),p50=st.median(lat)if lat else 0,p95=lat[math.ceil(.95*len(lat))-1]if lat else 0)

def run():
 report={}
 for b in B:
  x=read(b)
  report[b]={a:sensitivity(x,'interject',a)for a in A[:-1]}
  report[b]['decisions']=gates(x,b)
  report[b]['coverage']=diagnostic(x)
 (D/'robust.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
 for b in B:print(b,report[b]['decisions'])
if __name__=='__main__':run()
