"""Offline analysis of matched records. Requires Python 3.10+, SciPy. Run after collect.py."""
import sys,math,csv,json,statistics as s,collections,gzip
from pathlib import Path as P
from scipy.stats import t
D=P(__file__).resolve().parent
def read(k):
 v=json.loads(gzip.decompress((D/'results'/(k+'.json.gz')).read_bytes()))
 assert v['study']==k
 return v
def summary(xs):
 n=len(xs);assert n>1
 a=s.mean(xs);se=s.stdev(xs)/math.sqrt(n)
 w=t.ppf(.975,n-1)*se
 return dict(tasks=n,pp=a,lo=a-w,hi=a+w,p=2*t.sf(abs(a/se),n-1) if se else float(a==0))
def task_effects(data,fn):
 groups=collections.defaultdict(list)
 for r in data:groups[r['task']].append(100.*fn(r['arms']))
 return {k:s.mean(v) for k,v in groups.items()}
def contrast(data,left,right):
 d=task_effects(data,lambda a:a[left]['y']-a[right]['y'])
 gain=loss=unchanged=both_idle=changed=left_changed=right_changed=0
 for r in data:
  a,b=(r['arms'][k] for k in (left,right))
  x,y=[[(q['step'],q['act'],q['obj'],q['cue']) for q in v['q'] if q['act']!='continue'] for v in (a,b)]
  z=a['y']-b['y'];gain+=z==1;loss+=z==-1;changed+=x!=y
  if x!=y:left_changed+=a['y'];right_changed+=b['y']
  unchanged+=(z!=0 and x==y);both_idle+=(z!=0 and not x and not y)
 return dict(n=len(data),left=left,right=right,wins=gain,losses=loss,action_diff=changed,solved_if_changed_left=left_changed,solved_if_changed_right=right_changed,flips_same_action=unchanged,flips_both_idle=both_idle,**summary(list(d.values())))
def welch(x,y):
 a,b=[s.variance(g)/len(g)for g in (x,y)]
 se=math.sqrt(a+b)
 df=(a+b)**2/(a*a/(len(x)-1)+b*b/(len(y)-1)) if se else len(x)+len(y)-2
 gap=s.mean(x)-s.mean(y);width=t.ppf(.975,df)*se
 return dict(pp=gap,lo=gap-width,hi=gap+width,df=df,known=s.mean(x),new=s.mean(y))
def compare_seed(z,arms):
 g=[]
 for subset in ['known','new']:
  d=task_effects([r for r in z if r['split']==subset],lambda a:s.mean(a[k]['y']for k in arms)-a['plain']['y'])
  assert len(d)==(32 if subset=='known' else 8)
  g.append(list(d.values()))
 return welch(*g)
def rates(z):
 def row(a):
  rows=[r['arms'][a]for r in z]
  logs=[q for r in rows for q in r['q']]
  return dict(n=len(z),solved=sum(x['y']for x in rows),queried=sum(bool(x['q'])for x in rows),
   acted=sum(any(q['act']!='continue' for q in x['q']) for x in rows),checks=len(logs),
   matched=sum(bool(q['match'])for q in logs),judged=sum(bool(q['label'])for q in logs),
   labels=dict(collections.Counter(q['label']for q in logs if q['label'])))
 return {k:row(k)for k in z[0]['arms']}
def opportunity(r,require_donor=True):
 h=r['history'];risk=h['y']<=2
 positive=r['entry']=='pregrasp' and r['cond'] in ('swap','task')
 for j,q in enumerate(r['arms']['absent']['q']):
  keep_entry=j==0 and positive and h['q']>0
  eligible=(j==0 and risk) or (q['stall'] and h['y']<=4) or (j>0 and risk and q['step']>=h['end'])
  if not keep_entry and eligible and (q['match'] or not require_donor):
   default=bool(risk or positive)
   if q['closed'] or not default:return True
  if q['act']!='continue':break
 return False
def all_tests():
 res={}
 rot=read('rotation');z=list(rot['starts'].values())
 assert len(z)==2048 and set(collections.Counter(r['task']for r in z).values())=={64}
 o=res['rotation']=dict(rates=rates(z),contrasts=[contrast(z,a,b) for a,b in [('seen','held'),('seen','plain'),('held','plain')]])
 o['drop_object']=contrast([r for r in z if r['cond']!='object'],'seen','held')
 for f in range(2,6):
  for omit in (False,True):
   sub=[r for r in z if (r['fold']==f)!=omit]
   o[('omit_' if omit else 'fold_')+str(f)]=contrast(sub,'seen','held')
 seed=read('seed')
 z=list(seed['starts'].values());assert len(z)==1408
 keys=['s0','s1','s2']
 o=res['training']=dict(calibration=seed['meta'],gap=compare_seed(z,keys))
 for k in keys:o[k]=compare_seed(z,[k])
 o['spread']=s.stdev(o[k]['pp'] for k in keys)
 o['drop_object']=compare_seed([r for r in z if r['cond']!='object'],keys)
 for sub in ['known','new']:
  u=[r for r in z if r['split']==sub]
  o[sub]=dict(rates=rates(u),contrasts=[contrast(u,k,'plain')for k in keys])
 vis=read('vision')['starts'];rep=read('repeat')['starts']
 assert len(vis)==1280 and set(rep)==set(vis)
 for uid,r in vis.items():
  assert all(rep[uid][k]==v for k,v in r.items() if k!='arms')
  r['arms']['repeat']=rep[uid]['arms']['actual']
 z=list(vis.values());assert set(collections.Counter(r['task']for r in z).values())=={32}
 train=[r for r in z if r['split']=='train'];assert len(train)==1024
 o=res['inputs']=dict(rates=rates(z),familiar_rates=rates(train),overlap=dict(collections.Counter(r['overlap'] for r in z)))
 primary=[contrast(z,'actual','shuffle'),contrast(train,'taskonly','lookup')]
 a,b=sorted(primary,key=lambda x:x['p']);a['holm']=min(1.,a['p']*2);b['holm']=max(a['holm'],b['p'])
 o['primary']=primary
 o['other']=[contrast(z,a,b)for a,b in [('actual','absent'),('shuffle','absent'),('actual','repeat'),('taskonly','lookup')]+[(a,'reference')for a in ('actual','shuffle','absent','lookup','taskonly')]]
 o['familiar_vs_reference']=[contrast(train,a,'reference')for a in ['taskonly','lookup']]
 for sub in ('lan','object','task','swap'):
  group=[r for r in z if r['cond']==sub]
  o[sub]=[contrast(group,'actual',x)for x in ('absent','shuffle','repeat')]
 eligible=labels=0
 for r in z:
  for q,v in zip(r['arms']['actual']['q'],r['arms']['shuffle']['q']):
   if q['label'] and v['label']:
    eligible+=1;labels+=q['label']!=v['label']
 enabled=[r for r in z if r['history']['y']<=4]
 assert len(enabled)==648 and len(set(r['task']for r in enabled))==37
 o['eligible_cells']=contrast(enabled,'actual','shuffle')
 o['opportunity']={k:sum(opportunity(r,d) for r in z) for k,d in [('with_donor',True),('before_availability',False)]}
 def discord(a):return int(a['actual']['y']!=a['shuffle']['y'])-int(a['actual']['y']!=a['repeat']['y'])
 o['excess_disagreement']=summary(list(task_effects(z,discord).values()))
 o['paired_judgments']=dict(comparable=eligible,disagree=labels)
 return res
if __name__=='__main__':
 result=all_tests()
 (D/'results/summary.json').write_text(json.dumps(result,indent=2,allow_nan=False,sort_keys=True)+'\n')
 print('Rotation',result['rotation']['contrasts'][0])
 print('Seed sensitivity',result['training']['gap'])
 print('Input contrasts',result['inputs']['primary'])
