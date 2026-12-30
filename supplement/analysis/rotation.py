"""Rotation on 2,048 LIBERO-PRO starts: writes tables/rotation.tex and analysis/rotation.json. Records: results/rotation.json.gz."""
import collections, gzip, json, os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, 'analysis'))
from inputs_core import act, interval, pair, per_task
X = list(json.load(gzip.open(os.path.join(R, 'results/rotation.json.gz'), 'rt'))['starts'].values())
assert len(X) == 2048
G = {2: 'A', 3: 'B', 4: 'C', 5: 'D'}; COND = {'lan': 'Rewording', 'object': 'Object attributes', 'swap': 'Object positions', 'task': 'Task change'}
y = lambda r, a: r['arms'][a]['y']; on = lambda r, a: bool(act(r, a))
sets = [('All tasks', X), (r'\quad without \textsc{Object}', [r for r in X if not r['task'].startswith('object')])] + [('Group ' + G[f], [r for r in X if r['fold'] == f]) for f in G] + [(COND[c], [r for r in X if r['cond'] == c]) for c in COND]
n = lambda v: ('+' if v > 0 else '') + '%.2f' % (v + (1e-9 if v > 0 else -1e-9))  # ties away from zero
o = [r'\begin{table}[!htbp]', r'\caption{\textbf{A rotation on 2{,}048 starts.} The same start is run by the VLA alone, by an adapter trained without the task (held out) and by one trained with it (familiar). Hits are successful episodes, Act counts interventions. Changes are in points with 95\% task $t$ intervals. The last column of the first row is the primary contrast, fixed before launch.}',
     r'\label{tab:rotation}', r'\centering\footnotesize', r'\setlength{\tabcolsep}{2pt}', r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lr|rrr|rr|cc|c@{}}', r'\ijRule',
     r'& & \multicolumn{3}{c|}{Hits} & \multicolumn{2}{c|}{Act} & \multicolumn{2}{c|}{Minus VLA} & Familiar\\', r'Split & Starts & VLA & Held & Fam. & Held & Fam. & Held out & Familiar & $-$ held out\\', r'\ijLine']
J = {}
for k, (name, z) in enumerate(sets):
    if k in (2, 6): o.append(r'\ijLine')
    p = {a + b: pair(z, a, b) for a, b in (('held', 'plain'), ('seen', 'plain'), ('seen', 'held'))}; J[name] = p
    c = lambda q: '$%s$ [$%.1f$, $%.1f$]' % (n(q['est']), q['lo'], q['hi'])
    o.append(' & '.join([name, '{:,}'.format(len(z)).replace(',', '{,}')] + [str(sum(y(r, a) for r in z)) for a in ('plain', 'held', 'seen')] + [str(sum(on(r, a) for r in z)) for a in ('held', 'seen')] + [c(p['heldplain']), c(p['seenplain']), c(p['seenheld'])]) + r'\\')
o += [r'\ijRule', r'\end{tabular*}', r'\end{table}']
open(os.path.join(R, 'tables/rotation.tex'), 'w').write('\n'.join(o) + '\n')
# Where does each adapter act? Success of the VLA alone on the interrupted starts, and the part explained by the task-perturbation cell.
C = collections.defaultdict(list)
for r in X: C[r['task'], r['cond']].append(y(r, 'plain'))
other = lambda r: (sum(C[r['task'], r['cond']]) - y(r, 'plain')) / 15
tasks = sorted({r['task'] for r in X}); idx = {t: [r for r in X if r['task'] == t] for t in tasks}
S = {a: np.array([[sum(on(r, a) for r in idx[t]), sum(y(r, 'plain') for r in idx[t] if on(r, a)), sum(other(r) for r in idx[t] if on(r, a))] for t in tasks], float) for a in ('held', 'seen')}
draw = np.random.default_rng(0).integers(0, 32, (20000, 32)); W = {}
f = lambda s: np.stack([100 * s[..., 1] / s[..., 0], 100 * s[..., 2] / s[..., 0], 100 * (s[..., 1] - s[..., 2]) / s[..., 0]], -1)
for a in S:
    b = f(S[a][draw].sum(1)); W[a] = dict(zip(('alone', 'cell', 'within'), [[float(v), *map(float, q)] for v, q in zip(f(S[a].sum(0)), np.percentile(b, [2.5, 97.5], 0).T)]))
gap = f(S['held'][draw].sum(1))[:, 0] - f(S['seen'][draw].sum(1))[:, 0]
W['gap'] = [W['held']['alone'][0] - W['seen']['alone'][0], *map(float, np.percentile(gap, [2.5, 97.5]))]
W['all'] = 100 * np.mean([y(r, 'plain') for r in X])
for a in ('held', 'seen'):
    q = [r for r in X if on(r, a)]; W[a].update(acts=len(q), rescued=[sum(y(r, a) for r in q if not y(r, 'plain')), sum(1 - y(r, 'plain') for r in q)], broken=[sum(1 - y(r, a) for r in q if y(r, 'plain')), sum(y(r, 'plain') for r in q)],
                                          mixed=sum(0 < sum(C[r['task'], r['cond']]) < 16 for r in q), idle=[sum(y(r, a) > y(r, 'plain') for r in X if not on(r, a)), sum(y(r, a) < y(r, 'plain') for r in X if not on(r, a))])
W['mixed_cells'] = sum(0 < sum(v) < 16 for v in C.values()); J['where'] = W
_, d = per_task(X, lambda r: y(r, 'seen') - y(r, 'held')); J['tasks'] = dict(up=int((d > 0).sum()), down=int((d < 0).sum()), same=int((d == 0).sum()), without_largest=interval(np.delete(d, d.argmax())))
J['omit'] = {G[g]: pair([r for r in X if r['fold'] != g], 'seen', 'held') for g in G}
json.dump(J, open(os.path.join(R, 'analysis/rotation.json'), 'w'), indent=1, sort_keys=True)
print('\n'.join(o[10:-3])); print(json.dumps(W)); print(J['tasks']); print({k: (round(v['est'], 2), round(v['lo'], 2), round(v['hi'], 2)) for k, v in J['omit'].items()})
