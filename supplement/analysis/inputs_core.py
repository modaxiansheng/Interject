"""Independent recomputation of the four 29 December experiments (written before any outcome was available).
Usage: python3 recompute.py RESULTS_DIR   -> JSON on stdout. Studies whose file is absent are skipped and named.
Shares no code with supplement_1229/analyze.py. Every interval: two-sided 95% t over equally weighted tasks."""
import gzip, json, os, sys
import numpy as np
from scipy import stats


def load(d, name):
    f = os.path.join(d, name + '.json.gz')
    if not os.path.exists(f):
        return None
    with gzip.open(f, 'rt') as h:
        return json.load(h)['starts']


def per_task(rows, value):
    tasks = sorted({r['task'] for r in rows})
    t = np.array([r['task'] for r in rows]); v = np.array([value(r) for r in rows], float)
    return tasks, np.array([100 * v[t == k].mean() for k in tasks])


def interval(x):
    r = stats.ttest_1samp(x, 0.0)
    ci = r.confidence_interval(.95)
    return dict(est=float(x.mean()), lo=float(ci.low), hi=float(ci.high), p=float(r.pvalue), tasks=len(x))


def act(r, a):
    return tuple((q['step'], q['act'], q['obj'], q['cue']) for q in r['arms'][a]['q'] if q['act'] != 'continue')


def pair(rows, a, b):
    ya = np.array([r['arms'][a]['y'] for r in rows]); yb = np.array([r['arms'][b]['y'] for r in rows])
    assert set(np.unique(np.r_[ya, yb])) <= {0, 1}
    diff = np.array([act(r, a) != act(r, b) for r in rows])
    o = interval(per_task(rows, lambda r: r['arms'][a]['y'] - r['arms'][b]['y'])[1])
    o.update(n=len(rows), wins=int((ya > yb).sum()), losses=int((ya < yb).sum()), action_diff=int(diff.sum()),
             solved_a_if_diff=int(ya[diff].sum()), solved_b_if_diff=int(yb[diff].sum()), flips_same_action=int((ya != yb)[~diff].sum()))
    return o


def verdict(p, name_a, name_b):
    if p['holm'] < .05:
        return name_a + ' better' if p['est'] > 0 else name_b + ' better'
    return 'no detected difference; largest gain compatible with the interval %.2f points' % p['hi']


def leverage(r, donor):
    """Could any contact label change the requested action on the no-image trajectory, up to its first correction?"""
    h = r['history']; hard = h['y'] <= 2; favoured = r['entry'] == 'pregrasp' and r['cond'] in ('swap', 'task')
    for k, q in enumerate(r['arms']['absent']['q']):
        fixed = k == 0 and favoured and h['q'] > 0
        asks = (hard and k == 0) or (q['stall'] and h['y'] < 5) or (hard and k > 0 and q['step'] >= h['end'])
        if asks and not fixed and (q['match'] or not donor) and (q['closed'] or not (hard or favoured)):
            return 1
        if q['act'] != 'continue':
            return 0
    return 0


def vision(V, R):
    X = list(V.values())
    assert len(X) == 1280 and set(np.unique([r['task'] for r in X], return_counts=True)[1]) == {32}
    cells = {}
    for r in X: cells[r['task'], r['cond']] = cells.get((r['task'], r['cond']), 0) + 1
    assert len(cells) == 160 and set(cells.values()) == {8}
    F = [r for r in X if r['split'] == 'train']; assert len(F) == 1024 and len({r['task'] for r in F}) == 32
    p1, p2 = pair(X, 'actual', 'shuffle'), pair(F, 'taskonly', 'lookup')
    lo, hi = sorted((p1, p2), key=lambda z: z['p'])
    lo['holm'] = min(1, 2 * lo['p']); hi['holm'] = max(lo['holm'], hi['p'])
    p1['verdict'] = verdict(p1, 'current image', 'permuted image'); p2['verdict'] = verdict(p2, 'task-only', 'labelled')
    E = [r for r in X if r['history']['y'] <= 4]; assert len(E) == 648 and len({r['task'] for r in E}) == 37
    out = dict(solved={a: sum(r['arms'][a]['y'] for r in X) for a in sorted(X[0]['arms'])},
               primary=dict(image=p1, lookup=p2), reachable_cells=pair(E, 'actual', 'shuffle'),
               other={a + '-' + b: pair(X, a, b) for a, b in (('actual', 'absent'), ('shuffle', 'absent'), ('taskonly', 'lookup'), ('actual', 'reference'),
                      ('shuffle', 'reference'), ('absent', 'reference'), ('lookup', 'reference'), ('taskonly', 'reference'))},
               leverage=dict(with_donor=sum(leverage(r, True) for r in X), any=sum(leverage(r, False) for r in X)),
               overlap={k: sum(r['overlap'] == k for r in X) for k in sorted({r['overlap'] for r in X}, key=str)},
               primary_without_shared_scenes=None)
    both = [(q, w) for r in X for q, w in zip(r['arms']['actual']['q'], r['arms']['shuffle']['q']) if q['label'] and w['label']]
    out['judgments'] = dict(comparable=len(both), disagree=sum(q['label'] != w['label'] for q, w in both))
    donors = [q['donor'] for r in X for q in r['arms']['shuffle']['q'] if q['donor']]
    assert all(q['donor'] != u for u, r in V.items() for q in r['arms']['shuffle']['q'] if q['donor'])
    out['donor_calls'] = len(donors)
    del out['primary_without_shared_scenes']
    if R:
        assert set(R) == set(V)
        for u, r in V.items():
            r['arms']['again'] = R[u]['arms']['actual']
        out['rerun'] = pair(X, 'actual', 'again')
        d = lambda r: abs(r['arms']['actual']['y'] - r['arms']['shuffle']['y']) - abs(r['arms']['actual']['y'] - r['arms']['again']['y'])
        out['excess_disagreement'] = interval(per_task(X, d)[1])
    return out


def rotation(S):
    X = list(S.values()); assert len(X) == 2048 and set(np.unique([r['task'] for r in X], return_counts=True)[1]) == {64}
    folds = {r['task']: r['fold'] for r in X}; assert len(folds) == 32 and all(folds[r['task']] == r['fold'] for r in X)
    o = {a + '-' + b: pair(X, a, b) for a, b in (('seen', 'held'), ('seen', 'plain'), ('held', 'plain'))}
    o['solved'] = {a: sum(r['arms'][a]['y'] for r in X) for a in ('plain', 'seen', 'held')}
    o['no_object'] = pair([r for r in X if r['cond'] != 'object'], 'seen', 'held')
    for f in sorted(set(folds.values())):
        o['fold_%s' % f] = pair([r for r in X if r['fold'] == f], 'seen', 'held')
        o['omit_%s' % f] = pair([r for r in X if r['fold'] != f], 'seen', 'held')
    return o


def seeds(S):
    X = list(S.values()); assert len(X) == 1408
    K, N = ([r for r in X if r['split'] == s] for s in ('known', 'new')); assert (len(K), len(N)) == (1024, 384)
    def gap(k, n, arms):
        g = [per_task(z, lambda r: np.mean([r['arms'][a]['y'] for a in arms]) - r['arms']['plain']['y'])[1] for z in (k, n)]
        assert (len(g[0]), len(g[1])) == (32, 8)
        r = stats.ttest_ind(*g, equal_var=False); c = r.confidence_interval(.95)
        return dict(est=float(g[0].mean() - g[1].mean()), lo=float(c.low), hi=float(c.high), known=interval(g[0]), new=interval(g[1]))
    A = ('s0', 's1', 's2')
    o = {a: gap(K, N, (a,)) for a in A}
    o['sd_over_seeds'] = float(np.std([o[a]['est'] for a in A], ddof=1))
    o['mean'] = gap(K, N, A)
    o['no_object'] = gap(*[[r for r in z if r['cond'] != 'object'] for z in (K, N)], A)
    for a in A:
        o[a]['vs_plain'] = dict(known=pair(K, a, 'plain'), new=pair(N, a, 'plain'))
    return o


if __name__ == '__main__':
    d = sys.argv[1]; out = {}
    V, R, T, S = (load(d, k) for k in ('vision', 'repeat', 'rotation', 'seed'))
    out['missing'] = [k for k, v in zip(('vision', 'repeat', 'rotation', 'seed'), (V, R, T, S)) if v is None]
    if V: out['vision'] = vision(V, R)
    if T: out['rotation'] = rotation(T)
    if S: out['seed'] = seeds(S)
    print(json.dumps(out, indent=1, sort_keys=True))
