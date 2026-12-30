"""Check the separate instruction-preserving RoboTwin experiment and rebuild its table."""
from analyze import A,compare,summarize,act,D
from decimal import Decimal, ROUND_HALF_UP
import json,collections
def table():
 record=json.loads((D/'fixed/rt.json').read_text())['rt']
 d=record['starts']
 assert len(d)==1200 and not record['void'] and len(record['files'])==600
 assert len(record['selection'])==120 and sum(t[2] for t in record['selection'])==1200
 ref=json.loads((D/'timing/calibration.json').read_text())
 original=set(json.loads((D/'rt.json').read_text())['rt']['starts'])
 original.update(json.loads((D/'followups/recovery.json').read_text())['rt']['starts'])
 assert original.isdisjoint(d)
 recorded={(v['task'],v['condition'],v['seed'])for v in d.values()}
 assert len(recorded)==1200 and recorded.isdisjoint({(t,c,z)for t,l in ref.items()for c,z,*_ in l})
 by_cell=collections.Counter()
 x=list(d.values())
 for v in x:
  b=v['seed']//100000
  assert v['condition']in ('clean','rand') and 61<=b<=66 and v['task']in ref
  by_cell[v['task'],b,v['condition']]+=1
  assert len({y['language'] for y in v['arms'].values()})==1
  for a in A:
   y=v['arms'][a];assert y['s']<=v['cap'] and len(y['q'])<=3 and not y['err'] and not y['cues']
   assert sum(k[-1]!='continue' for k in y['q'])<=1 and act(v,a)in ('continue','retry')
 assert set(by_cell.values())=={10} and len(by_cell)==120
 def fmt(y,plus=False):
  z=Decimal(str(y)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
  return '$'+('+' if plus and z>0 else '')+str(z)+'$'
 def row(*vals):return ' & '.join(map(str,vals))+r'\\'+'\n'
 s=r'''\begin{table}[!ht]
\caption{\textbf{When to reset with one common action.} On 1{,}200 independent RoboTwin starts the instruction stays fixed. Each controller can execute a single reset. We report successes by condition out of 600, total acts, and paired differences in success rate from each control to Visual gate. Intervals use ten task means.}
\centering\small\label{tab:singleaction}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l|rr|rrr|rrrr@{}}
\ijRule
Controller & Clean & Random & Act & Solved & Rate (\%) & Gain & Loss & $\Delta$ (pp) & 95\% interval\\\ijLine
'''
 z={a:summarize(x,a)for a in A}
 names=['VLA alone','Stall rule','Task lookup','History gate',r'\textbf{Visual gate}']
 for a,name in zip(A,names):
  y=z[a]
  counts=[sum(v['arms'][a]['y']for v in x if v['condition']==k)for k in ('clean','rand')]
  if a=='interject':s+=r'\ijLine'+'\n';k=['--']*4
  else:
   c=z['interject'][a]
   k=[c['gains'],c['losses'],fmt(c['delta'],True),r'$[%.2f,%.2f]$'%(c['lower'],c['upper'])]
  s+=row(name,*counts,y['act'],y['success'],fmt(y['rate']),*k)
 s+=r'''\ijRule\end{tabular*}\end{table}
'''
 from robust import sensitivity
 s+=r"""\begin{table}[!ht]
\caption{\textbf{Does the task mix matter?} A and B pool three independent seed streams apiece. The signed columns summarize ten task contrasts with Visual gate. The range shows the mean difference in points after deleting any one task. The final column gives the sign-flip diagnostic.}
\label{tab:fixedrobust}
\centering\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l|rr|rrr|rrr@{}}
\ijRule
Control & A & B & Positive & Tied & Negative & Min & Max & Symmetry $p$\\\ijLine
"""
 for a,name in zip(A,names):
  c=sensitivity(x,'interject',a)
  g=[sum(v['arms'][a]['y']for v in x if (v['seed']//100000>=64)==b) for b in (0,1)]
  s+=row(name,*g,*([c['positive'],c['tied'],c['negative'],fmt(c['minimum'],True),fmt(c['maximum'],True),'%.3f'%c['sign_p']]if a!='interject' else ['--']*6))
 s+=r"""\ijRule\end{tabular*}\end{table}"""
 return s,z
if __name__=='__main__':
 s,z=table()
 print(s,end='')
