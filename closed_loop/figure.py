"""Rebuild Figure 1 from the matched results and the fixed checkpoint panels."""
import sys,json
from pathlib import Path as P
from decimal import Decimal as D,ROUND_HALF_UP
from analyze import B
draft=sys.argv[1:]==['--layout']
if not draft:stats=json.loads((P(__file__).parent/'estimates.json').read_text())
def out(s):print(s)
def put(x,y,txt,width=0,align='c'):
 out(r'\put(%s,%s){\makebox(%s,0)[%s]{%s}}%%'%(x,y,width,align,txt))
def label(s,size=8,clr='ijink',bold=False,serif=False):
 return r'{\color{'+clr+r'}\fontsize{%s}{%s}\selectfont '%(size,size)+('' if serif else r'\sffamily ')+(r'\bfseries ' if bold else '')+s+'}'
out(r'''\begin{figure*}[t]
\centering
\begingroup
\definecolor{ijink}{HTML}{0F1C34}
\definecolor{ijnight}{HTML}{3E5777}
\definecolor{ijstone}{HTML}{E9EEF3}
\definecolor{ijsky}{HTML}{8EA8C0}
\definecolor{ijclay}{HTML}{A80004}
\setlength{\unitlength}{1bp}
\resizebox{\textwidth}{!}{%
\begin{picture}(486,91)''')
for x in (162,324):put(x,40,r'\textcolor{ijsky}{\rule{.45bp}{73bp}}')
for x in (0,312):put(x,85,r'\textcolor{ijsky}{\rule{174bp}{.45bp}}',174)
put(243,85,label('Closed-loop task success',9.6,'ijclay',True))
for i,(b,(title,n,t)) in enumerate(B.items()):
 x=162*i
 put(x+81,71,label('('+chr(97+i)+')  '+title,10.1,'ijink',True,True))
 put(x+81,60,label([r'$\pi_{0.5}$','Xiaomi-Robotics-1','LingBot-VLA'][i]+r' $\cdot$ '+str(n)+' starts',8,'ijnight'))
 for j,(a,name,clr) in enumerate([('plain','VLA alone','ijnight'),('rule','Stall rule','ijsky'),('lookup','Lookup','ijsky'),('clock','History gate','ijnight'),('interject','Visual gate','ijclay')]):
  y=47-j*10.5
  put(x+51,y,label(name,7.75,'ijclay' if j==4 else 'ijink',j==4),0,'r')
  put(x+56,y,r'\textcolor{ijstone}{\rule{67bp}{5.35bp}}',0,'l')
  if draft:display='--'
  else:
   row=stats[b]['all'][a];assert row['n']==n
   v=D(row['success'])/D(n);display=str((100*v).quantize(D('.01'),rounding=ROUND_HALF_UP))+r'\%'
   put(x+56,y,r'\textcolor{%s}{\rule{%.4fbp}{5.35bp}}'%(clr,67*v),0,'l')
  put(x+156,y,label(display,7.8,'ijclay' if j==4 else 'ijink',j in [3,4]),0,'r')
out(r'''\end{picture}}\\%
\includegraphics[width=\textwidth,trim=0bp 0bp 0bp 90bp,clip]{performance.pdf}%
\endgroup
\caption{\textbf{What does intervention add?}
(a--c) Success of five controllers on the prespecified starts at a fixed step budget (\cref{tab:live}). Bars run from 0 to 100\%.
(d) At likely failures, each full bar gives reset success. The red segment measures the gain over a fresh continuation.
(e) On held-out tasks, Qwen ranks corrections at the first opportunity in replay. Each point compares the same choice with a different alternative. Whiskers give 95\% intervals over tasks (\cref{tab:choice}).}
\label{fig:performance}
\end{figure*}''')
