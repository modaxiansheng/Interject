"""Image and lookup-key interventions on LIBERO-PRO (1,280 starts): writes tables/live_inputs.tex and analysis/inputs.json."""
import gzip, json, os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, 'analysis'))
from inputs_core import pair, act, interval, per_task
load = lambda k: json.load(gzip.open(os.path.join(R, 'results/%s.json.gz' % k), 'rt'))['starts']
S, Q = load('vision'), load('repeat'); assert set(S) == set(Q)
for u in S:  # 'again' reruns the current-image arm with equal seeds, in a separate batch
    assert all(S[u][k] == Q[u][k] for k in ('env', 'seed', 'state', 'task', 'cond', 'cap')); S[u]['arms']['again'] = Q[u]['arms']['actual']
X = list(S.values())
F = [r for r in X if r['split'] == 'train']; E = [r for r in X if r['history']['y'] <= 4]
def n(x, d=2): return ('+' if x > 0 else '-' if x < 0 else '') + '%.*f' % (d, abs(x))
def row(name, p): return r'%s & %s & %d & %d & %d & %d & $%s$ & [$%s$, $%s$]\\' % (name, '{:,}'.format(p['n']).replace(',', '{,}'), p['wins'], p['losses'], p['action_diff'], p['flips_same_action'], n(p['est']), n(p['lo']).lstrip('+'), n(p['hi']).lstrip('+'))
C = dict(image=pair(X, 'actual', 'shuffle'), image_reach=pair(E, 'actual', 'shuffle'), image_none=pair(X, 'actual', 'absent'), other_none=pair(X, 'shuffle', 'absent'),
         key=pair(F, 'taskonly', 'lookup'), key_all=pair(X, 'taskonly', 'lookup'), look_fam=pair(F, 'lookup', 'reference'), task_fam=pair(F, 'taskonly', 'reference'),
         image_vla=pair(X, 'actual', 'reference'), other_vla=pair(X, 'shuffle', 'reference'), none_vla=pair(X, 'absent', 'reference'),
         rerun=pair(X, 'actual', 'again'), again_other=pair(X, 'again', 'shuffle'), again_other_reach=pair(E, 'again', 'shuffle'), again_none=pair(X, 'again', 'absent'))
o = [r'\begin{table}[!htbp]', r'\caption{\textbf{Changing one input at a time on LIBERO-PRO.} Differences in success in points with 95\% $t$ intervals over tasks. Act: starts on which the two arms execute a different intervention. Same: outcome flips on starts where they execute the same one or none. Starts marked $\dagger$ are the two primary comparisons, fixed before launch. Rerun minus other episode and rerun minus no image were chosen after the outcomes. No interval is adjusted.}',
     r'\label{tab:inputs}', r'\centering\small', r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrl@{}}', r'\ijRule',
     r'Comparison & Starts & Gain & Loss & Act & Same & $\Delta$ & 95\% CI\\', r'\ijLine', r'\ijGroup{8}{Images given to the contact judge}',
     row(r'Current $-$ other episode$^\dagger$', C['image']), row(r'\quad cells where the judge can be asked', C['image_reach']), row(r'Current $-$ no image', C['image_none']), row(r'Other episode $-$ no image', C['other_none']),
     r'\ijGroup{8}{Rerun of the current-image arm with equal seeds}',
     row('Current $-$ rerun', C['rerun']), row('Rerun $-$ other episode', C['again_other']), row(r'\quad cells where the judge can be asked', C['again_other_reach']), row('Rerun $-$ no image', C['again_none']),
     r'\ijGroup{8}{Key of the task lookup}', row(r'Task $-$ task and perturbation$^\dagger$', C['key']), row(r'\quad all 40 tasks', C['key_all']),
     r'\ijGroup{8}{Against the VLA alone}', row('Gate, current images', C['image_vla']), row('Gate, images of another episode', C['other_vla']), row('Gate, no image', C['none_vla']),
     row('Lookup by task and perturbation, 32 tasks', C['look_fam']), row('Lookup by task, 32 tasks', C['task_fam']), r'\ijRule', r'\end{tabular*}', r'\end{table}']
open(os.path.join(R, 'tables/live_inputs.tex'), 'w').write('\n'.join(o).replace('Starts marked $\\dagger$', 'Rows marked $\\dagger$') + '\n')
C['solved'] = {a: sum(r['arms'][a]['y'] for r in X) for a in X[0]['arms']}
C['solved_familiar'] = {a: sum(r['arms'][a]['y'] for r in F) for a in X[0]['arms']}
flip = lambda r, a, b: abs(r['arms'][a]['y'] - r['arms'][b]['y'])
C['excess_flips'] = {b: interval(per_task(X, lambda r: flip(r, 'actual', b) - flip(r, 'actual', 'again'))[1]) for b in ('shuffle', 'absent')}
def labels(a, b):
    z = [(q['label'], w['label']) for r in X for q, w in zip(r['arms'][a]['q'], r['arms'][b]['q']) if q['label'] and w['label']]
    return dict(comparable=len(z), differ=sum(q != w for q, w in z))
C['labels'] = {b: labels('actual', b) for b in ('again', 'shuffle')}
C['excess_from_rerun'] = interval(per_task(X, lambda r: flip(r, 'again', 'shuffle') - flip(r, 'again', 'actual'))[1])
U = [r for r in X if r['history']['y'] == 5]; C['never_asked'] = {a + '-absent': pair(U, a, 'absent') for a in ('actual', 'again', 'shuffle')}; C['never_asked_solved'] = {a: sum(r['arms'][a]['y'] for r in U) for a in X[0]['arms']}
json.dump(C, open(os.path.join(R, 'analysis/inputs.json'), 'w'), indent=1, sort_keys=True)
print('\n'.join(o[9:-3])); print(C['solved_familiar'])
