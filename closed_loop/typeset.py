"""Rebuild the main comparison from terminal results. --layout contains no measured values."""
import json,sys,statistics as st
from pathlib import Path as P
from decimal import Decimal,ROUND_HALF_UP
from analyze import B,A,C,read,compare,summarize
D=P(__file__).parent
draft=sys.argv[1:]==['--layout']
if not draft:rep=json.loads((D/'estimates.json').read_text())
labels=dict(clock='History gate',plain=r'\ijBase{VLA alone}',rule='Stall rule',lookup='Task lookup',interject=r'\textcolor{ijred}{Visual gate}')
names=dict(lp=r'$\pi_{0.5}$',rc='Xiaomi-Robotics-1',rt='LingBot-VLA')
def rounded(v,sign=False):
 d=Decimal(str(v)).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP)
 return ('+' if d>0 and sign else '')+str(d)
def ci(k):return '$['+rounded(k['lower'])+', '+rounded(k['upper'])+']$'
def bold(k,v):return r'\textbf{'+v+'}' if k else v
def pm(v):return '$%+d$'%v if v else '0'
def line(*cols):return ' & '.join(map(str,cols))+r'\\'+'\n'
s=r'''\begin{table*}[t!]
\caption{\textbf{Interject evaluation of five controllers on 2,260 matched starts.} Gain and Loss count outcome flips against the unaided VLA. Shaded rows subtract each comparator from the visual gate. The last column block gives 95\% paired $t$ intervals over tasks for the overall difference in percentage points. Bold marks the highest observed rate.}
\label{tab:live}
\centering\small
\setlength{\tabcolsep}{2.45pt}
\renewcommand{\arraystretch}{0.985}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l|rrrrr|rrr|rrr@{}}
\ijRule
& \multicolumn{5}{c|}{Success rate (\%)} & \multicolumn{3}{c|}{Episode counts} & \multicolumn{3}{c}{Paired outcomes}\\
\ijLine
'''
heads={'lp':['Wording','Object','Position','Task'],'rc':['Atomic','Seen','Unseen','Comp.'],'rt':['Clean','Random','Set A','Set B']}
for b,(title,n,t) in B.items():
 s+=r'\ijGroup{12}{'+title+r'\quad\rmfamily\mdseries\small '+names[b]+r' $\cdot$ '+str(t)+r' tasks $\cdot$ '+str(n)+r' starts}'+'\n'
 s+=line('Controller',*heads[b],r'\ijActive{All}','Solved','Query','Act','Gain','Loss','Net')
 if not draft:
  x=read(b)
  sub=[rep[b][c] for c in C[b]]
  if b=='rc':sub.append({a:summarize([v for v in x if 'composite' in v['condition']],a)for a in A})
  if b=='rt':sub.extend([{a:summarize([v for v in x if v['seed']//100000==k],a)for a in A}for k in (53,54)])
  sub.append(rep[b]['all'])
  for r in sub:r.update({a:dict(r[a],query=sum(bool(y['arms'][a]['q'])for y in x))for a in A})
 for a in ('plain','rule','lookup','clock','interject'):
  if draft:cols=['--']*11
  else:
   r=sub[-1][a];c=r['plain']
   cols=[bold(g[a]['success']==max(g[o]['success']for o in A ),rounded(g[a]['rate'])) for g in sub]+[r['success'],r['query'],r['act']]+([c['gains'],c['losses'],pm(c['net'])] if a!='plain' else ['--']*3)
  s+=line(labels[a],*cols)
 for a,nm in [('plain','VLA'),('rule','rule'),('lookup','lookup'),('clock','history')]:
  if draft:cols=['--']*8+[r'\multicolumn{3}{c@{}}{---}']
  else:
   r=sub[-1]['interject'];k=sub[-1][a];c=r[a]
   cols=['$'+rounded(g['interject'][a]['delta'],True)+'$'for g in sub]+[pm(c['net']),pm(r['query']-k['query']),pm(r['act']-k['act']),r'\multicolumn{3}{c@{}}{'+ci(c)+'}']
  s+=line(r'\rowcolor{ijwash}$\Delta$ vs. '+nm,*cols)
 s+=r'\ijLine'+'\n' if b!='rt'else r'\ijRule'+'\n'
s+=r'''\end{tabular*}\par
\smallskip
\begin{minipage}{\textwidth}\footnotesize
Query counts episodes with a decision opportunity and Act counts those with a correction. On RoboCasa365, Seen and Unseen partition composite tasks and Comp.\ pools them. RoboTwin sets A and B each have 100 clean and 100 randomized starts.
\end{minipage}
\end{table*}
'''
sys.stdout.write(s)
