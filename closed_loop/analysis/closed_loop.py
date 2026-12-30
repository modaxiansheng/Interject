"""Closed-loop controller comparison, both rounds, from the per-episode records.

Reads development/ and the root (lp.json, rc.json, rt.json) and followups/ (two later
RoboTwin runs, reported separately) and writes
  tables/live_main.tex    compact main-text table (second round, five controllers)
  tables/live_rounds.tex  appendix tables with per-condition detail for both rounds
  tables/live_followup.tex  appendix table for the two RoboTwin follow-ups
  analysis/closed_loop.json  every number used in the text
Intervals: mean of within-task paired differences, Student t over tasks (95%).
Run: python3 analysis/closed_loop.py   (needs SciPy)
"""
import json, math, collections, statistics as st
from pathlib import Path
from scipy.stats import t as student

ROOT = Path(__file__).resolve().parents[1]
BENCH = {'lp': ('LIBERO-PRO', r'$\pi_{0.5}$'), 'rc': ('RoboCasa365', 'Xiaomi-Robotics-1'), 'rt': ('RoboTwin 2.0', 'LingBot-VLA')}
ARMS = ['plain', 'rule', 'lookup', 'history', 'visual']
NAME = {'plain': 'VLA alone', 'rule': 'Stall rule', 'lookup': 'Task lookup', 'history': 'History gate', 'visual': 'Visual gate'}
USES = {'plain': '--', 'rule': 'M', 'lookup': 'H', 'history': 'H+M', 'visual': 'H+M+I'}
# The raw records name the two gates by their working names; they are renamed on load.
RAW = {'clock': 'history', 'interject': 'visual'}


def load(rd, b):
    if rd == 'round1':
        f = ROOT / 'development' / (b + '.json')
    elif rd == 'round2':
        f = ROOT / (b + '.json')
    else:
        f = ROOT / 'followups' / {'800':'recovery.json','1200':'fixed.json'}[rd]
    j = json.loads(f.read_text())
    j = j.get(b, j)
    X = list(j['starts'].values())
    for r in X:
        r['arms'] = {RAW.get(k, k): v for k, v in r['arms'].items()}
    return X


def act(r, a):
    return next(((q[0], q[-1]) for q in r['arms'][a]['q'] if q[-1] != 'continue'), None)


def groups(b, r):
    c = r['condition']
    if b == 'lp':
        return [{'lan': 'Wording', 'object': 'Object', 'swap': 'Position', 'task': 'Task'}[c]]
    if b == 'rc':
        return [{'atomic_seen': 'Atomic', 'composite_seen': 'Seen', 'composite_unseen': 'Unseen'}[c]] + (['Comp.'] if c != 'atomic_seen' else [])
    block = 'Set A' if (int(r['seed']) // 100000) % 2 == 1 else 'Set B'
    return [{'clean': 'Clean', 'rand': 'Random'}[c], block]


COLS = {'lp': ['Wording', 'Object', 'Position', 'Task'], 'rc': ['Atomic', 'Seen', 'Unseen', 'Comp.'], 'rt': ['Clean', 'Random', 'Set A', 'Set B']}


def contrast(X, a, c):
    g = collections.defaultdict(list)
    for r in X:
        g[r['task']].append(r['arms'][a]['y'] - r['arms'][c]['y'])
    v = [100 * st.mean(z) for z in g.values()]
    m = st.mean(v)
    h = float(student.ppf(.975, len(v) - 1)) * st.stdev(v) / math.sqrt(len(v))
    w = sum(r['arms'][a]['y'] > r['arms'][c]['y'] for r in X)
    l = sum(r['arms'][a]['y'] < r['arms'][c]['y'] for r in X)
    assert abs(m - 100 * (w - l) / len(X)) < 1e-9  # equal starts per task
    flipped = len({r['task'] for r in X if r['arms'][a]['y'] != r['arms'][c]['y']})
    n, k = w + l, min(w, l)  # exact two-sided sign test on flipped starts
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return dict(delta=m, lo=m - h, hi=m + h, gain=w, loss=l, tasks_up=sum(x > 0 for x in v), tasks_down=sum(x < 0 for x in v),
                tasks_flipped=flipped, sign_p=p)


def summarize(rd, b):
    X = load(rd, b)
    arms = [a for a in ARMS if a in X[0]['arms']]
    out = dict(n=len(X), tasks=len({r['task'] for r in X}), arms={})
    for a in arms:
        acted = [r for r in X if act(r, a)]
        idle = [r for r in X if not act(r, a)]
        fl = lambda R: [sum(r['arms'][a]['y'] > r['arms']['plain']['y'] for r in R), sum(r['arms'][a]['y'] < r['arms']['plain']['y'] for r in R)]
        d = dict(solved=sum(r['arms'][a]['y'] for r in X), rate=100 * st.mean(r['arms'][a]['y'] for r in X),
                 query=sum(bool(r['arms'][a]['q']) for r in X), act=len(acted),
                 actions=dict(collections.Counter(act(r, a)[1] for r in acted)),
                 acted_flips=fl(acted), idle_flips=fl(idle), cond={})
        for col in COLS[b]:
            R = [r for r in X if col in groups(b, r)]
            d['cond'][col] = 100 * st.mean(r['arms'][a]['y'] for r in R)
        if a != 'plain':
            d['vs_plain'] = contrast(X, a, 'plain')
        out['arms'][a] = d
    out['visual_minus'] = {c: contrast(X, 'visual', c) for c in arms if c not in ('visual',)}
    out['minus_lookup'] = {c: contrast(X, c, 'lookup') for c in arms if c not in ('plain', 'lookup')}
    votes = collections.Counter(q[2] for r in X for q in r['arms']['visual']['q'] if q[2] is not None)
    out['visual_judgments'] = dict(votes)
    if 'history' in arms:
        diff = [r for r in X if act(r, 'visual') != act(r, 'history')]
        out['differs_from_history'] = dict(n=len(diff), visual_solved=sum(r['arms']['visual']['y'] for r in diff),
                                           history_solved=sum(r['arms']['history']['y'] for r in diff),
                                           plain_solved=sum(r['arms']['plain']['y'] for r in diff))
        tdiff = [r for r in diff if (act(r, 'visual') or (0, 0))[1] != (act(r, 'history') or (0, 0))[1]]
        out['differs_in_action_type'] = dict(n=len(tdiff), visual_solved=sum(r['arms']['visual']['y'] for r in tdiff),
                                             history_solved=sum(r['arms']['history']['y'] for r in tdiff))
    if b == 'rc' and 'control' in X[0]['arms']['visual']:
        out['same_state_control'] = {}
        for a in arms:
            if a == 'plain':
                continue
            g = collections.defaultdict(list)
            for r in X:
                c = r['arms'][a]['control']
                c = r['arms'][a]['y'] if c is None else c
                g[r['task']].append(r['arms'][a]['y'] - c)
            v = [100 * st.mean(z) for z in g.values()]
            m = st.mean(v)
            h = float(student.ppf(.975, len(v) - 1)) * st.stdev(v) / math.sqrt(len(v))
            out['same_state_control'][a] = dict(delta=m, lo=m - h, hi=m + h)
    return out


def sg(x, d=2):
    return ('$+' if x > 0 else '$-' if x < 0 else '$') + f'{abs(x):.{d}f}$'


def ci(c):
    f = lambda x: ('-' if x < 0 else '') + f'{abs(x):.2f}'
    return f'[${f(c["lo"])}$, ${f(c["hi"])}$]'


def main_table(R):
    L = [r'\begin{table*}[t!]',
         r'\caption{\textbf{Five controllers on matched starts (second round).} On RoboCasa365 the arms share one rollout until their decisions differ; elsewhere each arm is a separate run. Inputs: M, the robot\textquotesingle s own motion; H, outcomes of earlier episodes on the same task and, on LIBERO-PRO, perturbation type; I, image judgments by an untrained Qwen3.5-4B. $^\dagger$On RoboCasa365 and RoboTwin the lookup acts only at a stall. The two gates also differ in triggers and actions (\cref{app:roundtwo}). Act counts episodes with a correction. $\Delta$ is the paired change in success over the VLA alone in percentage points, with a 95\% $t$ interval over tasks. \Cref{tab:rounds,tab:roundone} give the two rounds by condition.}',
         r'\label{tab:live}', r'\centering\footnotesize', r'\setlength{\tabcolsep}{2pt}',
         r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l|rrl|rrl|rrl@{}}', r'\ijRule',
         ' & ' + ' & '.join(r'\multicolumn{3}{c%s}{\sffamily\bfseries %s\enspace\rmfamily\mdseries %s starts}' % ('|' if b != 'rt' else '', BENCH[b][0], f"{R[b]['n']:,}".replace(',', '{,}')) for b in BENCH) + r'\\',
         'Controller (inputs) & ' + ' & '.join(r'Succ. & Act & \ijActive{$\Delta$} [95\% CI]' for _ in BENCH) + r'\\', r'\ijLine']
    best = {b: max(R[b]['arms'][a]['rate'] for a in ARMS) for b in BENCH}
    for a in ARMS:
        row = [(r'\ijBase{%s}' % NAME[a]) if a == 'plain' else '%s (%s)%s' % (NAME[a], USES[a], r'$^\dagger$' if a == 'lookup' else '')]
        for b in BENCH:
            d = R[b]['arms'][a]
            rate = f'{d["rate"]:.2f}'
            row += [rate, str(d['act']), '--' if a == 'plain' else r'\ijDelta{%s %s}' % (sg(d['vs_plain']['delta']), ci(d['vs_plain']))]
        L.append(' & '.join(row) + r'\\')
    L.append(r'\ijLine')
    for c, lab in (('history', 'Visual $-$ history gate'), ('lookup', 'Visual $-$ task lookup'), (None, 'History $-$ task lookup')):
        row = [lab]
        for b in BENCH:
            v = R[b]['visual_minus'][c] if c else R[b]['minus_lookup']['history']
            row.append(r'\multicolumn{3}{c%s}{%s %s}' % ('|' if b != 'rt' else '', sg(v['delta']), ci(v)))
        L.append(' & '.join(row) + r'\\')
    L += [r'\ijRule', r'\end{tabular*}', r'\end{table*}']
    return '\n'.join(L) + '\n'


def round_table(R, rd, label, caption):
    arms = [a for a in ARMS if a in R['lp']['arms']]
    L = [r'\begin{table}[!htbp]', r'\caption{%s}' % caption, r'\label{%s}' % label, r'\centering\small', r'\setlength{\tabcolsep}{2.6pt}',
         r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l|rrrrr|rrr|rrr|l@{}}', r'\ijRule',
         r'& \multicolumn{5}{c|}{Success rate (\%)} & \multicolumn{3}{c|}{Episodes} & \multicolumn{3}{c|}{Flips from the VLA} & Change (points)\\']
    for b in BENCH:
        L.append(r'\ijLine')
        L.append(r'\ijGroup{13}{%s\quad\rmfamily\mdseries\small %s $\cdot$ %d tasks $\cdot$ %d starts}' % (BENCH[b][0], BENCH[b][1], R[b]['tasks'], R[b]['n']))
        L.append('Controller & ' + ' & '.join(COLS[b]) + r' & \ijActive{All} & Solved & Query & Act & Gain & Loss & Net & $\Delta$ vs.\ VLA [95\% CI]\\')
        for a in arms:
            d = R[b]['arms'][a]
            row = [(r'\ijBase{%s}' % NAME[a]) if a == 'plain' else NAME[a]] + [f'{d["cond"][c]:.2f}' for c in COLS[b]] + [f'{d["rate"]:.2f}', str(d['solved']), str(d['query']), str(d['act'])]
            if a == 'plain':
                row += ['--', '--', '--', '--']
            else:
                v = d['vs_plain']
                row += [str(v['gain']), str(v['loss']), sg(v['gain'] - v['loss'], 0), r'\ijDelta{%s %s}' % (sg(v['delta']), ci(v))]
            L.append(' & '.join(row) + r'\\')
        for c in arms:
            if c in ('plain', 'visual'):
                continue
            v = R[b]['visual_minus'][c]
            L.append(r'\rowcolor{ijwash}\multicolumn{9}{@{}l|}{Visual gate $-$ %s} & %d & %d & %s & %s %s\\' % (NAME[c].lower(), v['gain'], v['loss'], sg(v['gain'] - v['loss'], 0), sg(v['delta']), ci(v)))
        for c in arms:
            if c in ('plain', 'lookup', 'visual'):
                continue
            v = R[b]['minus_lookup'][c]
            L.append(r'\rowcolor{ijwash}\multicolumn{9}{@{}l|}{%s $-$ task lookup} & %d & %d & %s & %s %s\\' % (NAME[c], v['gain'], v['loss'], sg(v['gain'] - v['loss'], 0), sg(v['delta']), ci(v)))
    L += [r'\ijRule', r'\end{tabular*}', r'\end{table}']
    return '\n'.join(L) + '\n'


def followup_table(F):
    L = [r'\begin{table}[!htbp]',
         r'\caption{\textbf{RoboTwin 2.0 follow-ups after the second round.} Both were designed after the outcomes of the 400 second-round starts in \cref{tab:rounds} and are not confirmatory. Columns as in \cref{tab:rounds}. In the second follow-up the only action of every controller is a reset under the original instruction.}',
         r'\label{tab:followup}', r'\centering\small', r'\setlength{\tabcolsep}{4pt}',
         r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l|rrr|rrr|l@{}}', r'\ijRule',
         r'Controller & Success (\%) & Solved & Act & Gain & Loss & Net & $\Delta$ vs.\ VLA [95\% CI]\\']
    for k, lab in (('800', 'First follow-up'), ('1200', 'Second follow-up, one action')):
        R = F[k]
        L.append(r'\ijLine')
        L.append(r'\ijGroup{8}{%s\quad\rmfamily\mdseries\small %d tasks $\cdot$ %s starts}' % (lab, R['tasks'], f"{R['n']:,}".replace(',', '{,}')))
        for a in ARMS:
            d = R['arms'][a]
            row = [(r'\ijBase{%s}' % NAME[a]) if a == 'plain' else NAME[a], f'{d["rate"]:.2f}', str(d['solved']), str(d['act'])]
            if a == 'plain':
                row += ['--', '--', '--', '--']
            else:
                v = d['vs_plain']
                row += [str(v['gain']), str(v['loss']), sg(v['gain'] - v['loss'], 0), r'\ijDelta{%s %s}' % (sg(v['delta'], 3), ci(v))]
            L.append(' & '.join(row) + r'\\')
        for c in ('rule', 'lookup', 'history'):
            v = R['visual_minus'][c]
            L.append(r'\rowcolor{ijwash}\multicolumn{4}{@{}l|}{Visual gate $-$ %s} & %d & %d & %s & %s %s\\' % (NAME[c].lower(), v['gain'], v['loss'], sg(v['gain'] - v['loss'], 0), sg(v['delta'], 3), ci(v)))
        v = R['minus_lookup']['history']
        L.append(r'\rowcolor{ijwash}\multicolumn{4}{@{}l|}{History gate $-$ task lookup} & %d & %d & %s & %s %s\\' % (v['gain'], v['loss'], sg(v['gain'] - v['loss'], 0), sg(v['delta'], 3), ci(v)))
    L += [r'\ijRule', r'\end{tabular*}', r'\end{table}']
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    R = {rd: {b: summarize(rd, b) for b in BENCH} for rd in ('round1', 'round2')}
    (ROOT / 'tables').mkdir(exist_ok=True)
    (ROOT / 'tables' / 'live_main.tex').write_text(main_table(R['round2']))
    cap2 = r'\textbf{Second round by condition.} The same 2{,}260 starts as \cref{tab:live}. Query counts episodes with a decision opportunity. Gain and Loss count outcome flips from the VLA alone, including flips in episodes where the controller did not act. On RoboCasa365, Seen and Unseen partition composite tasks and Comp.\ pools them. On RoboTwin, sets A and B are disjoint seed blocks.'
    cap1 = r'\textbf{First round by condition.} The first design of the visual gate on 1{,}180 matched starts, with the stall rule and task lookup. This round has no history gate. Columns as in \cref{tab:rounds}.'
    (ROOT / 'tables' / 'live_rounds.tex').write_text(round_table(R['round2'], 'round2', 'tab:rounds', cap2) + '\n' + round_table(R['round1'], 'round1', 'tab:roundone', cap1))
    F = {k: summarize(k, 'rt') for k in ('800', '1200')}
    for k in F:
        X = load(k, 'rt')
        mw = [r for r in X if 'microwave' in r['task']]
        net = lambda Z: sum(r['arms']['visual']['y'] - r['arms']['plain']['y'] for r in Z)
        F[k]['microwave_net_visual'] = [net(mw), net(X)]
    (ROOT / 'tables' / 'live_followup.tex').write_text(followup_table(F))
    R['followup'] = {'rt_' + k: v for k, v in F.items()}
    (ROOT / 'analysis' / 'closed_loop.json').write_text(json.dumps(R, indent=1, sort_keys=True) + '\n')
    del R['followup']
    for k in F:
        print('follow-up', k, F[k]['n'], {a: (d['solved'], d['act']) for a, d in F[k]['arms'].items()}, 'microwave net', F[k]['microwave_net_visual'])
        print('   visual minus', {c: '%+.3f [%.3f, %.3f] %d/%d' % (v['delta'], v['lo'], v['hi'], v['gain'], v['loss']) for c, v in F[k]['visual_minus'].items()})
    for rd in R:
        for b in BENCH:
            x = R[rd][b]
            print(rd, b, x['n'], {a: (d['solved'], d['act']) for a, d in x['arms'].items()})
            print('   visual minus', {c: '%+.2f [%.2f, %.2f] %d/%d' % (v['delta'], v['lo'], v['hi'], v['gain'], v['loss']) for c, v in x['visual_minus'].items()})
            print('   minus lookup', {c: '%+.2f [%.2f, %.2f] %d/%d' % (v['delta'], v['lo'], v['hi'], v['gain'], v['loss']) for c, v in x['minus_lookup'].items()})
            if 'history' in x['visual_minus']:
                v = x['visual_minus']['history']
                print('   visual vs history: flipped starts %d in %d tasks, sign test p = %.3f' % (v['gain'] + v['loss'], v['tasks_flipped'], v['sign_p']))
            print('   judgments', x['visual_judgments'], 'acted/idle flips', {a: (d['acted_flips'], d['idle_flips']) for a, d in x['arms'].items() if a != 'plain'})
            for k in ('differs_from_history', 'differs_in_action_type', 'same_state_control'):
                if k in x:
                    print('  ', k, x[k])
