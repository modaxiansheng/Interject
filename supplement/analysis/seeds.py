"""Three training seeds on the 1,408 familiar and held-out LIBERO-PRO starts: writes tables/seeds.tex and analysis/seeds.json.
Records: results/seed.json.gz."""
import gzip, json, os, sys
import numpy as np
from scipy import stats
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, 'analysis'))
from inputs_core import act, interval, pair, per_task
D = json.load(gzip.open(os.path.join(R, 'results/seed.json.gz'), 'rt'))
X = list(D['starts'].values()); assert len(X) == 1408
A = ('s0', 's1', 's2'); K, N = ([r for r in X if r['split'] == s] for s in ('known', 'new')); assert (len(K), len(N)) == (1024, 384)
y = lambda r, a: r['arms'][a]['y']; on = lambda r, a: bool(act(r, a))


def gap(k, n, arms):
    g = [per_task(z, lambda r: np.mean([y(r, a) for a in arms]) - y(r, 'plain'))[1] for z in (k, n)]
    t = stats.ttest_ind(*g, equal_var=False); c = t.confidence_interval(.95)
    return dict(known=interval(g[0]), new=interval(g[1]), gap=dict(est=float(g[0].mean() - g[1].mean()), lo=float(c.low), hi=float(c.high)))


J = {a: gap(K, N, (a,)) for a in A}
J['mean'] = gap(K, N, A)
no = lambda z: [r for r in z if not r['task'].startswith('object')]
J['no_object_suite'] = gap(no(K), no(N), A)
J['no_object_condition'] = gap(*[[r for r in z if r['cond'] != 'object'] for z in (K, N)], A)
for a in A:
    for s, z in (('known', K), ('new', N)):
        q = [r for r in z if on(r, a)]; p = pair(z, a, 'plain')
        J[a][s].update(act=len(q), wins=p['wins'], losses=p['losses'], solved=sum(y(r, a) for r in z), plain_on_act=sum(y(r, 'plain') for r in q), kinds=sorted({act(r, a)[0][1] for r in q}),
                       act_gain=sum(y(r, a) > y(r, 'plain') for r in q), act_loss=sum(y(r, a) < y(r, 'plain') for r in q))
    J[a]['tau'] = D['meta'][a[1]]['tau']
J['sd'] = float(np.std([J[a]['gap']['est'] for a in A], ddof=1))
J['between'] = {}
for a, b in (('s0', 's1'), ('s0', 's2'), ('s1', 's2')):  # post hoc: does the gap differ between two seeds?
    g = [per_task(z, lambda r: y(r, a) - y(r, b))[1] for z in (K, N)]
    t = stats.ttest_ind(*g, equal_var=False); q = t.confidence_interval(.95)
    J['between'][a + b] = dict(est=float(g[0].mean() - g[1].mean()), lo=float(q.low), hi=float(q.high))
J['acted_by_all'] = {s: [sum(sum(on(r, a) for a in A) == k for r in z) for k in range(4)] for s, z in (('known', K), ('new', N))}
n = lambda v: '%+.2f' % (v + (1e-9 if v > 0 else -1e-9))
c = lambda q: '$%s$ [$%.2f$, $%.2f$]' % (n(q['est']), q['lo'], q['hi'])
o = [r'\begin{table}[!htbp]', r'\caption{\textbf{Three training seeds.} Every adapter runs on the 1{,}024 familiar and 384 held-out starts of \cref{tab:supervisors}. Gains and losses count outcome flips against the archived run of the VLA alone, which solves 618 and 206. Changes are in points with 95\% intervals over tasks, Welch for the gap. The gap averaged over seeds is the primary estimate. The protocol fixed the first exclusion, and we added the second to match \cref{sec:closedloop}.}',
     r'\label{tab:seeds}', r'\centering\footnotesize', r'\setlength{\tabcolsep}{2.5pt}', r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lr|rrc|rrc|c@{}}', r'\ijRule',
     r'& & \multicolumn{3}{c|}{Familiar tasks} & \multicolumn{3}{c|}{Held-out tasks} & Familiar\\', r'Adapter & $\tau$ & Act & Gain/loss & $\Delta$ & Act & Gain/loss & $\Delta$ & $-$ held out\\', r'\ijLine']
for a in A:
    k, h = J[a]['known'], J[a]['new']
    o.append('Seed %s & %.1f & %d & %d/%d & %s & %d & %d/%d & %s & %s' % (a[1], J[a]['tau'], k['act'], k['wins'], k['losses'], c(k), h['act'], h['wins'], h['losses'], c(h), c(J[a]['gap'])) + r'\\')
o.append(r'\ijLine')
for name, q in (('Mean of the seeds', 'mean'), (r'\quad no object perturbation', 'no_object_condition'), (r'\quad no \textsc{Object} suite', 'no_object_suite')):
    o.append('%s & & & & %s & & & %s & %s' % (name, c(J[q]['known']), c(J[q]['new']), c(J[q]['gap'])) + r'\\')
o += [r'\ijRule', r'\end{tabular*}', r'\end{table}']
open(os.path.join(R, 'tables/seeds.tex'), 'w').write('\n'.join(o) + '\n')
json.dump(J, open(os.path.join(R, 'analysis/seeds.json'), 'w'), indent=1, sort_keys=True)
print('\n'.join(o[9:-3])); print(json.dumps({k: v for k, v in J.items()}, indent=0)[:6000])
