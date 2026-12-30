"""Typeset benchmark-specific plots and mechanism checks with shared task identifiers."""
from analyze import *
import re,sys
from decimal import Decimal,ROUND_HALF_UP
rep=json.loads((D/'estimates.json').read_text())
ext=json.loads((D/'robust.json').read_text())
def num(x):
 v=Decimal(str(abs(x))).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
 return ('$-' if x<0 else '$+' if x>0 else '$')+str(v)+'$'
def interval(s):return '$[%.2f, %.2f]$'%(s['lower'],s['upper'])
def line(*v):print(' & '.join(map(str,v))+r'\\')
def bars(v,scale=9):
 # All lengths are in printer points. Each within-panel scale is constant across rows.
 return r'\makebox[114pt][r]{\textcolor{ijred}{\rule{%.2fpt}{7pt}}}\textcolor{black}{\rule{.45pt}{8pt}}\makebox[114pt][l]{\textcolor{ijbase}{\rule{%.2fpt}{7pt}}}'%(v['losses']*scale,v['gains']*scale)
def ident(k):return dict(plain='VLA',clock='History gate',rule='Stall rule',lookup='Task lookup',interject=r'\textbf{Visual gate}',sensor='Jaw signal',contact='Jaw + vision')[k]
print(r'''\clearpage
\subsection{Which outcomes change?}
\label{app:pairedchanges}
\begin{figure}[!ht]
\centering\small
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.11}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrcrr@{}}
\ijRule
Benchmark & Controller & Lost & \textcolor{ijred}{\textbf{Success to failure}}\qquad\textcolor{ijbase}{\textbf{Failure to success}} & Gained & Net\\
\ijLine''')
mx=max(s['plain'][p]for b in B for s in rep[b]['all'].values()for p in ['gains','losses'])
for b,(title,n,nt) in B.items():
 for a in A[1:]:
  s=rep[b]['all'][a]['plain']
  line(title if a=='rule'else '',ident(a),s['losses'],bars(s,110/mx),s['gains'],'$%+d$'%s['net'])
 if b!='rt':print(r'\ijLine')
print(r'''\ijRule
\end{tabular*}
\caption{\textbf{What the net change hides.} Each bar counts outcome flips relative to the same VLA. The two sides use one common scale in episodes. The difference between the right and left bars gives the change in the number of successful starts.}
\label{fig:liveflips}
\end{figure}
\begin{table}[!ht]
\caption{\textbf{Did the controller actually change the action?} The four outcome columns distinguish paired changes with and without an executed action. A call to the visual gate can end in a decision to continue. The last column counts tasks with higher, tied or lower success than the VLA, with ties defined by equal counts.}
\label{tab:liveflip}
\centering\small
\renewcommand{\arraystretch}{1.13}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrr|rr|rr|c@{}}
\ijRule
& & \multicolumn{2}{c|}{Decisions} & \multicolumn{2}{c|}{Acted} & \multicolumn{2}{c|}{No action} & Tasks\\
Benchmark & Controller & Checks & Act & Gain & Loss & Gain & Loss & $+\,/\,=\,/-$\\
\ijLine''')
for b,(title,n,nt) in B.items():
 for a in A[1:]:
  z=rep[b]['all'][a];k=z['plain']
  line(title if a=='rule'else '',ident(a),z['triggers'],z['act'],z['acted_gain'],z['acted_loss'],k['gains']-z['acted_gain'],k['losses']-z['acted_loss'],f"{k['improved']} / {k['tied']} / {k['worse']}")
 if b!='rt':print(r'\ijLine')
print(r'''\ijRule
\end{tabular*}
\end{table}
\paragraph{Opportunity and execution.}
The unit in the Query column of \cref{tab:live} is an episode. The Checks column of \cref{tab:liveflip} counts individual decisions, including repeated decisions to continue. We count a motion only after the runner accepts it for execution. A rejected grounding on LIBERO-PRO can leave the VLA in control. RoboCasa365 shares identical paths up to the first different action.

\paragraph{Repeatability.}''')
for b in B:
 s=rep[b]['all']['interject'];k=s['plain']
 print(f"On {B[b][0]}, {k['gains']-s['acted_gain']} of {k['gains']} gains and {k['losses']-s['acted_loss']} of {k['losses']} losses occur without intervention." if min(k['gains'],k['losses'])>0 else f"On {B[b][0]}, {k['gains']+k['losses']-s['acted_gain']-s['acted_loss']} flips occur without intervention.")
print(r'''We retain every matched start when estimating the effect of deployment. Conditioning on an action selects trajectories using the controller's own decisions.
\clearpage
\subsection{Task-level effects}
\label{app:taskmatrix}
''')
def cell(z,n):
 if z==0:return r'\cellcolor[gray]{.96}0'
 u=min(1,abs(z)/max(1,n*.25))
 target=(.59,.09,.14) if z<0 else (.13,.28,.43)
 c=[1-(.18+.64*u)*(1-v)for v in target]
 return r'\cellcolor[rgb]{%.3f,%.3f,%.3f}'%tuple(c)+(r'\color{white}' if u>.62 else '')+'$%+d$'%z
def mat(b):
 title,n,t=B[b];rows=read(b)
 tasknames=sorted(set(r['task']for r in rows))
 den=n//t
 print(r'\begin{figure}[!ht]\centering\small')
 for j in range(2):
  print(r'\begin{minipage}[t]{.488\textwidth}\centering\footnotesize\setlength{\tabcolsep}{1.5pt}\renewcommand{\arraystretch}{1.08}')
  print(r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lr|rrr@{}}\ijRule')
  line('Task','VLA','Rule','Lookup',r'\textbf{Ours}');print(r'\ijLine')
  for label in tasknames[j*(t//2):(j+1)*(t//2)]:
   rs=[r for r in rows if r['task']==label];assert len(rs)==den
   vals=[sum(r['arms'][a]['y']for r in rs)for a in A if a!='clock']
   name=label.replace('_',' ').replace(':',' ').replace('a2b','A to B')
   if b=='rc':name=name.replace('PickPlace','Move').replace('Counter','Ctr').replace('Toaster','Tstr').replace('Cabinet','Cab.')
   if b=='lp':name=name.replace('10 ','Long ').title()
   line(name,vals[0],*[cell(z-vals[0],den)for z in vals[1:]])
  print(r'\ijRule\end{tabular*}\end{minipage}'+(r'\hfill%'if j==0 else ''))
 print(r'\caption{\textbf{'+title+r'.} The VLA column counts successes out of '+str(den)+r' starts per task. Each colored cell gives the change in successes relative to that count. Blue denotes gains and red denotes losses. '+dict(lp='The suite name and zero-based task number identify each row. Long denotes LIBERO-10.',rc='Move abbreviates PickPlace, Ctr denotes counter, Tstr denotes toaster and Cab. denotes cabinet.',rt='Each row pools clean and randomized scenes across both seed blocks.')[b]+r'}\label{fig:matrix'+b+r'}\end{figure}')
mat('lp');mat('rt')
print(r'''\begin{table}[!ht]
\caption{\textbf{Which starts have a prior action?} We stratify LIBERO-PRO by the task entry available before execution. Counts under each method indicate successes. The last columns compare Visual gate and lookup on the same starts.}
\label{tab:priorbreak}
\centering\small\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lr|rrrrr|rrr@{}}
\ijRule
Entry & Starts & VLA & Rule & Lookup & History & \textbf{Visual gate} & Gains & Losses & Net\\\ijLine''')
rows=read('lp')
for v in [None,'pregrasp','retry']:
 rs=[r for r in rows if r['prior']==v]
 k=compare(rs,'interject','lookup')
 line({None:'Absent','pregrasp':'Approach','retry':'Reset'}[v],len(rs),*[sum(r['arms'][a]['y']for r in rs)for a in A],k['gains'],k['losses'],'$%+d$'%k['net'])
print(r'''\ijRule\end{tabular*}\end{table}
\clearpage''')
mat('rc')
print(r'''\begin{table}[!ht]
\caption{\textbf{Which decisions reach the robot?} Checks count paired visual prompts, with their descriptions in opposite order. Keep and Miss require agreement. Other includes inconsistent or unparsed answers. The right block counts actual actions, which also depend on history and feasibility.}
\label{tab:livejudgment}
\centering\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrr|rrr|rrr@{}}
\ijRule
Benchmark & Episodes queried & Checks & Keep & Miss & Other & Reset & Approach & Subgoal\\
\ijLine''')
for b,(title,n,t) in B.items():
 e=ext[b]['decisions']
 line(title,e['called'],e['queries'],e['keep'],e['miss'],e['queries']-e['agree'],e['retry'],e['pregrasp'],e['subgoal'])
print(r'''\ijRule\end{tabular*}\end{table}
\paragraph{What the robot sees.}
A query asks the same contact question with the two options exchanged. Agreement tests sensitivity to the answer order. Both answers come from the same model and images. Neither the answer nor the time trigger is a failure label.''')
print('On RoboTwin, %d resets also carry a temporary language cue. This cue uses the same VLA budget as the reset.'%ext['rt']['decisions']['cue'])
print(r'''\paragraph{What the evaluator shares.}''')
print('For 900 RoboCasa365 starts the evaluator executes 900 uninterrupted trajectories and %d distinct intervention suffixes. The five policies share the entire outcome whenever their actions coincide. The other two environments execute every assigned policy independently.'%ext['rc']['decisions']['forks'])
print(r'''\clearpage
\subsection{Does visual supervision add value beyond the task history?}
\label{app:ablation}
\begin{table}[!ht]
\caption{\textbf{A history gate without visual judgment.} Both policies receive the same task history. The history gate uses time and motion for selection. Visual gate also judges progress and can change the correction. The contrast measures the joint contribution of visual selection and the resulting actions.}
\label{tab:livecontrol}
\centering\small\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrr|rrrr@{}}
\ijRule
Benchmark & Controller & Act & Solved & Rate (\%) & Gain & Loss & $\Delta$ (pp) & 95\% interval\\
\ijLine''')
for b,(title,n,t) in B.items():
 for a in ('clock','interject'):
  y=rep[b]['all'][a];k=y['clock']
  line(title if a=='clock'else'',ident(a),y['act'],y['success'],'%.2f'%y['rate'],*([k['gains'],k['losses'],num(k['delta']),interval(k)]if a!='clock'else ['--']*4))
 if b!='rt':print(r'\ijLine')
print(r'''\ijRule\end{tabular*}\end{table}
\begin{table}[!ht]
\caption{\textbf{Sensitivity to individual tasks.} Each row subtracts a comparator from the visual gate. We omit one task at a time and report the range of mean changes in percentage points. The last column is a two-sided sign-flip diagnostic under symmetry of the paired task effects.}
\label{tab:taskrobust}
\centering\small\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrr|rrrc@{}}
\ijRule
Benchmark & Comparator & Better & Tied & Worse & All & Min & Max & Symmetry $p$\\\ijLine''')
for b,(title,n,t) in B.items():
 for a in A[:-1]:
  z=ext[b][a];p=z['sign_p']
  line(title if a=='plain'else '',ident(a),z['positive'],z['tied'],z['negative'],num(100*z['net']/n),num(z['minimum']),num(z['maximum']),'%.3f'%p if p>=.001 else '$<0.001$')
 if b!='rt':print(r'\ijLine')
print(r'''\ijRule\end{tabular*}\end{table}
\paragraph{Uncertainty over tasks.}
Let $d_i$ be the difference in mean success on task $i$. All tasks within a benchmark have the same number of starts. We report $\bar d \pm t_{.975,T-1}\,s(d)/\sqrt{T}$ over $T$ tasks. We also compute the exact fraction of sign assignments with $|\sum_i \sigma_i d_i|\geq|\sum_i d_i|$ using an integer recurrence on success counts. Dependence among tasks can limit both summaries. RoboTwin contributes only ten tasks.

\paragraph{A joint claim.}
Each contrast subtracts a primary control from the visual gate. The joint criterion requires all nine effects to be positive. A reliable joint gain requires nine positive lower limits. The timing study informed the RoboTwin design (\cref{app:timingdesign}), so the three suites have distinct test histories. The intervals are marginal. The sign calculation measures sensitivity to the task mix.

\paragraph{Prefix agreement.}''')
parts=[]
for a,(hit,n) in ext['rt']['decisions']['prefix'].items():parts.append('%s for %s'%('%d/%d'%(hit,n),ident(a)))
print('For RoboTwin we compare action-prefix hashes and stall flags up to and including the first intervention boundary. Among starts with an eligible boundary in either run, agreement with the VLA is '+', '.join(parts)+'.')
print(r'''\clearpage
\subsection{From a query to a correction}
\label{app:coverage}
\begin{table}[!ht]
\caption{\textbf{Where does the controller spend a check?} Each row partitions starts by the unaided outcome. No check means that the controller never reaches a decision opportunity. At other starts it either uses its history and motion signals alone, or requests at least one visual contact judgment. Hold means that the VLA finishes without a correction.}
\label{tab:coverage}
\centering\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llr|r|rr|rr@{}}
\ijRule
& & & & \multicolumn{2}{c|}{No contact judgment} & \multicolumn{2}{c}{Contact judgment}\\
Benchmark & VLA outcome & Starts & No check & Hold & Act & Hold & Act\\
\ijLine''')
for b,(title,n,t) in B.items():
 for k in '01':
  vals=ext[b]['coverage']['reference'][k]
  line(title if k=='0'else '',('Failure','Success')[int(k)],sum(vals),*vals)
 if b!='rt':print(r'\ijLine')
print(r'''\ijRule\end{tabular*}\end{table}
\paragraph{What a missed failure means.}
A baseline failure can go uncorrected because the robot finishes without reaching a check, because the history favors continuing, or because visual evidence protects its motion. A failed attempt to localize an object can also prevent a chosen approach. A contact judgment is a visual comparison between useful contact and a miss. A camera call to locate an object for an approach is a separate operation.

\begin{table}[!ht]
\caption{\textbf{Which interventions explain the gap?} For each control we group starts according to which robot executed a correction. Each block reports the number of starts and the net change in successes for Visual gate. Summing the four changes recovers the paired difference in counts.}
\label{tab:jointact}
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ll|rr|rr|rr|rr|r@{}}
\ijRule
& & \multicolumn{2}{c|}{Neither} & \multicolumn{2}{c|}{Control only} & \multicolumn{2}{c|}{Visual gate only} & \multicolumn{2}{c|}{Both} & All\\
Benchmark & Control & $n$ & Net & $n$ & Net & $n$ & Net & $n$ & Net & Net\\\ijLine''')
for b,(title,n,t) in B.items():
 for a in ('rule','lookup','clock'):
  g=ext[b]['coverage']['groups'][a]
  def sign(k):return '$%+d$'%k if k else '0'
  line(title if a=='rule' else '',ident(a),*[v for k in ('neither','baseline','ours','both')for v in (g[k]['n'],sign(g[k]['net']))],sign(sum(y['net'] for y in g.values())))
 if b!='rt':print(r'\ijLine')
print(r'''\ijRule\end{tabular*}\end{table}
\paragraph{Reading the decomposition.}
When the control alone acts, a positive count favors leaving the robot in control. When Visual gate alone acts, the count measures how many more successes occur on starts where it supplies an extra correction. Both controllers can act at different times or issue different instructions. These groups depend on the trajectories each robot visits. They describe where the difference arises, while the all-start contrast estimates the effect of deploying the policy.

\paragraph{Cost of asking.}
For each contact check we time both answer orders at the model server, including any follow-up generation of a cue. The median and 95th percentile in seconds are''')
print(', '.join('%.2f and %.2f on %s'%(ext[b]['coverage']['p50'],ext[b]['coverage']['p95'],B[b][0])for b in B)+'.')
print('This timing excludes client queues, object localization and motion. The simulator pauses during a query. The action budget charges physical steps, so performance with a moving target may also depend on the wall time of the query.')
print(r'\paragraph{Camera check.}')
eligible=[r for r in read('rc') if not r['bad']]
assert len(eligible)==898
f=dict(n=len(eligible),delta=[compare(eligible,'interject',a)['delta'] for a in A[:-1]])
print('The RoboCasa365 camera monitor flagged a uniform image at one policy call on each of two starts. We retain both. Omitting them leaves %d starts. The pooled gains over the VLA, rule, lookup and history gate are %.2f, %.2f, %.2f and %.2f points, respectively.'%(f['n'],*f['delta']))

from fixed_action import table
print((D/'fixed/design.tex').read_text())
print(table()[0])
print((D/'fixed/discussion.tex').read_text())
