"""Reconstruct the closed-loop comparison from audited anonymous episodes (Python 3 + SciPy)."""
import csv,collections,json,math,statistics as st
from pathlib import Path
from scipy.stats import t
D=Path(__file__).resolve().parent
A=('plain','rule','lookup','clock','interject')
B={'lp':('LIBERO-PRO',960,40),'rc':('RoboCasa365',900,50),'rt':('RoboTwin 2.0',400,10)}
C={'lp':['lan','object','swap','task'],'rc':['atomic_seen','composite_seen','composite_unseen'],'rt':['clean','rand']}
def read(b):
 data=json.loads((D/(b+'.json')).read_text())[b]
 x=list(data['starts'].values())
 _,n,k=B[b];assert len(x)==n and len({r['task'] for r in x})==k and set(C[b])=={r['condition']for r in x}
 assert len(set(collections.Counter(r['task']for r in x).values()))==1
 for r in x:
  assert set(r['arms'])==set(A)
  for a,s in r['arms'].items():
   assert 0<s['s']<=r['cap'] and s['y'] in (0,1) and len(s['q'])<=3
   assert sum(j[-1]!='continue'for j in s['q'])<=1
   if a=='plain':assert not s['q']
 if b=='rc':
  for row in x:
   paths={}
   for h in row['arms'].values():
    key=h['path']
    assert paths.setdefault(key,(h['y'],h['s'],h['digest']))==(h['y'],h['s'],h['digest'])
    assert bool(key=='trunk')==all(i[-1]=='continue'for i in h['q'])
 if b=='lp':assert len({(r['task'],r['condition'],r['state'])for r in x})==n
 if b=='rt':assert len({(r['task'],r['condition'],r['seed'])for r in x})==n
 return x
def act(r,a):
 return next((j[-1]for j in r['arms'][a]['q'] if j[-1]!='continue'),'continue')
def compare(rows,a,b='plain'):
 g=collections.defaultdict(list);win=loss=0
 for r in rows:
  d=r['arms'][a]['y']-r['arms'][b]['y'];g[r['task']].append(d)
  win+=d==1;loss+=d==-1
 n=len(rows);v=[st.mean(z)*100 for z in g.values()]
 lo=hi=None
 if len(g)>1:
  w=float(t.ppf(.975,len(g)-1))*st.stdev(v)/math.sqrt(len(g));lo=st.mean(v)-w;hi=st.mean(v)+w
 if len(set(map(len,g.values())))==1:assert abs(st.mean(v)-100*(win-loss)/n)<1e-8
 return dict(comparator=b,gains=win,losses=loss,net=win-loss,delta=100*(win-loss)/n,task_delta=st.mean(v),lower=lo,upper=hi,improved=sum(k>0 for k in v),worse=sum(k<0 for k in v),tied=v.count(0))
def summarize(x,a):
 n=len(x);calls=[q for r in x for q in r['arms'][a]['q']];v=[r for r in x if act(r,a)!='continue']
 correct=sum(r['arms'][a]['y']for r in x);w=sum(r['arms'][a]['y']-r['arms']['plain']['y']==1 for r in v);l=sum(r['arms'][a]['y']-r['arms']['plain']['y']==-1 for r in v)
 z=dict(n=n,tasks=len(set(r['task']for r in x)),success=correct,rate=100*correct/n,triggers=len(calls),judgments=sum(q[2]is not None for q in calls),actions=dict(collections.Counter(act(r,a)for r in x)),act=len(v),acted_gain=w,acted_loss=l)
 for b in A[:-1]:z[b]=compare(x,a,b)
 return z
def report(b):
 x=read(b); f=lambda rr:{a:summarize(rr,a) for a in A}
 g={'all':f(x)}
 for c in C[b]:g[c]=f([r for r in x if r['condition']==c])
 if b=='lp':
  for k in ('pilot','train'):g[k]=f([r for r in x if r['set']==k])
 v=[r for r in x if len({a['language']for a in r['arms'].values()})==1]
 g['language_match']=f(v)
 g['judgments']=dict(collections.Counter(q[2]for r in x for q in r['arms']['interject']['q'] if q[2]is not None))
 return g
if __name__=='__main__':
 rows=[];results={}
 for b in B:
  results[b]=rep=report(b)
  for k,y in rep.items():
   if k=='judgments':continue
   for a in A:
    s=y[a];z={p:v for p,v in s.items() if p not in A and p!='actions'}
    for comparator in A[:-1]:
     rows.append(dict(benchmark=B[b][0],group=k,controller=a,**z,**s[comparator]))
  print(B[b][0],[(a,rep['all'][a]['success'],rep['all'][a]['act'])for a in A])
 with (D/'paired.csv').open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 (D/'estimates.json').write_text(json.dumps(results,sort_keys=True,indent=2)+'\n')
