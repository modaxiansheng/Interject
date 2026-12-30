"""Set the complete first-stall results from the paired summary. Requires the manuscript style."""
from pathlib import Path as P
import json
d=P(__file__).resolve().parent
x=json.loads((d/'formal.summary.json').read_text())
p=json.loads((d/'pilot.summary.json').read_text())
a=x['both'];b=a['contrasts']
def interval(z):
 return f"${z['pp']:+.2f}$ [${z['lo']:.2f}$, ${z['hi']:.2f}$]"
def line(label,z):
 v=[z['n'],z['stall'],z['executed'],*[z['success'][k]for k in ['plain','rule','reach']]]
 return label+' & '+' & '.join(str(j)for j in v)+r' \\'
o=[r"""\clearpage
\section{Can checkpoint gains predict the value of reaching at a stall?}
\label{app:firstreach}
In the checkpoint study, moving the gripper toward an object increased success by 46.6 points at RoboTwin stalls. How much of that gain survives when the robot must decide during execution? We fixed a test on ten tasks outside that estimate. Earlier trials on these tasks informed its design. The 2,000 starts here are fresh.

\paragraph{One opportunity per episode.}
We pair the frozen LingBot policy with two alternatives. At the first stall with at least 100 steps elapsed and 100 left, one policy resets the arm. The other asks for an object phrase from the head camera and instruction, locates the object, and attempts a pregrasp. If it cannot plan the approach, it continues. Neither policy gets a second attempt. Each spends the motion steps from the original budget. The three arms share starts, language and deadlines. We kept all assigned starts.

\begin{table}[!htbp]
\caption{\textbf{First-stall decisions on RoboTwin 2.0.} Each task contributes 100 clean and 100 randomized starts. Stalls and executions count episodes in the pregrasp arm. The last three columns count successes, including episodes with no correction.}
\label{tab:firstreach}
\centering \small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrr|rrr@{}}
\ijRule
Task & Starts & Stalls & Executions & VLA alone & Reset & Pregrasp\\
\ijLine"""]
for task,z in x['tasks'].items():
 o.append(line(task.replace('_',' ').capitalize(),z))
o.extend([r'\ijLine',line('Clean',x['clean']),line('Randomized',x['rand']),line(r'\textbf{All starts}',a),r"""\ijRule
\end{tabular*}
\end{table}
\begin{table}[!htbp]
\caption{\textbf{Paired changes and forecast errors in percentage points.} The first row is the planned primary comparison. The forecast multiplies the checkpoint gain by the execution fraction. The last row excludes the bell task from the source estimate only.}
\label{tab:reachforecast}
\centering\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrr@{}}
\ijRule
Comparison & Gains & Losses & Change [95\% CI]\\
\ijLine"""])
for k,label in [('reach-plain','Pregrasp minus VLA'),('rule-plain','Reset minus VLA'),('reach-rule','Pregrasp minus reset')]:
 z=b[k]
 o.append(f"{label} & {z['gains']} & {z['losses']} & {interval(z)}"+r'\\')
o.extend([r'\ijLine',r'Forecast & Source & Predicted & Observed minus predicted [95\% CI]\\',r'\ijLine'])
for k,label,w in [('reach','Pregrasp','46.6'),('rule','Reset','15.2'),('reach','Pregrasp without bell','27.9')]:
 z=b[k+'-plain']['forecast'][w]
 o.append(f"{label} & {w} & ${z['predicted']:+.2f}$ & {interval(z['error'])}"+r'\\')
o.append(r"""\ijRule
\end{tabular*}
\end{table}

\paragraph{The checkpoint forecast overstates the gain.}
The robot executed 173 pregrasps in 2,000 starts. At this coverage the predicted gain was 4.03 points. The policy gained 21 episodes and lost 15, or 0.30 points. The sign of the net effect remains uncertain. Excluding the bell task from the checkpoint estimate reduces the prediction error and its interval includes zero. No paired outcome changed when both arms left the policy uninterrupted. The microwave task accounts for 11 net losses from pregrasp and 19 net gains from reset.

\paragraph{What the intervals cover.}
We average paired changes within task, then report the mean and two-sided 95\% Student intervals over ten tasks. Forecast errors use the same calculation after subtracting the source effect times execution frequency within each task. These intervals hold the source estimates fixed. They omit uncertainty in those estimates. The first eligible stalls in these tasks can differ from the stalls available for branching.

\paragraph{Screening.}
A disjoint feasibility run used 200 starts. We inspected only coverage, finding 14 executions at 33 stalls, and excluded that run. The formal test used ten new blocks per condition and task. Two candidate scenes for placing an object in a cabinet produced conflicting expert errors. Before assigning either scene we repeated the same guarded screen in isolation. Both failed the expert check. We continued in seed order.""")
(d/'first_stall.tex').write_text('\n'.join(o)+'\n')
