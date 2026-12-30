"""Count recorded checks, decisions, and episode transitions without individual predictions."""
import json
from pathlib import Path
from collections import Counter
def summary(groups):
    hits=Counter();a=Counter();counts=Counter();flips=Counter()
    for g in groups:
        for grid,flag,hint,first,act,n in g['checks']:
            assert grid or flag
            assert not flag or hint
            kind='both' if grid and flag else 'grid' if grid else 'off_grid'
            a[kind,act]+=n
            hits['queries']+=n;hits['flags']+=n*flag;hits['hints']+=n*hint
            hits['hint_only']+=n*(hint-flag)
            hits['hint_only_interrupts']+=n*(hint-flag)*(act!='continue')
            hits['stalled_interventions']+=n*flag*(act!='continue')
            hits['step60_actions']+=n*first*(act!='continue')
        for size,lang,fallback,digits,n in g['lengths']:
            assert 0<=digits<=lang and 0<=fallback<=lang and 2<=size-lang<=3
            hits['language']+=lang*n;hits['templates']+=fallback*n;hits['stored_scores']+=size*n;hits['digits']+=digits*n
        for q,seen,n in g['visits']:
            assert 0<=int(q)<=3
            counts[int(q)]+=n;hits['episodes_with_stall']+=seen*n
        for group,cells in g['joint'].items():
            for i,n in enumerate(cells):flips[group,i]+=n
    def summarize(groups):
        ff,fs,sf,ss=[sum(flips[g,i] for g in groups) for i in range(4)]
        return [ff+fs+sf+ss,sf+ss,fs+ss,fs,sf,fs-sf]
    why=['regular','stall','none']
    joint={w:summarize([w]) for w in why}
    joint['all']=summarize(why);joint['intervention']=summarize(why[:2])
    actions={k:[a[k,s] for s in ('continue','retry','pregrasp','rephrase','subgoal')] for k in ('grid','both','off_grid')}
    assert joint['all'][0]==sum(counts.values())
    assert hits['queries']==sum(k*counts[k] for k in counts)==sum(sum(row) for row in actions.values())
    assert hits['queries']==sum(row[-1] for g in groups for row in g['lengths'])
    assert joint['stall'][0]==hits['stalled_interventions']==sum(actions['both'][1:])+sum(actions['off_grid'][1:])
    assert joint['regular'][0]==sum(actions['grid'][1:])
    hits['regular_share']=100*joint['regular'][0]/joint['intervention'][0]
    hits['flag_acted_pct']=100*joint['stall'][0]/hits['flags']
    hits['no_flag_acted_pct']=100*joint['regular'][0]/(hits['queries']-hits['flags'])
    return dict(totals=dict(hits),queries_per_episode=[counts[i] for i in range(4)],actions=actions,changes=joint)
def run(x,episodes,clock):
    out={k:summary([z]) for k,z in x.items()}
    out['all']=summary(x.values())
    for k in ('known','new'):
        for a,b in [('all','all'),('none','silent'),('intervention','intervention')]:
            assert out[k]['changes'][a]==episodes['by_intervention'][k+'|sup'][b]
        assert out[k]['totals']['queries']==clock[k]['wall_s'][0]
    for why in ['all','regular','stall','none']:
        out['gap_'+why]=100*sum(m*out[k]['changes'][why][-1]/out[k]['changes']['all'][0] for k,m in [('known',1),('new',-1)])
    assert abs(out['gap_all']-sum(out['gap_'+w] for w in ['regular','stall','none']))<1e-9
    return out
if __name__=='__main__':
    p=Path(__file__).resolve().parents[1]/'evidence'
    r=run(*(json.loads((p/(k+'.json')).read_text()) for k in ['dispatch_bins','episodes_expected','query_cost_expected']))
    (p/'dispatch_results.json').write_text(json.dumps(r,allow_nan=False,indent=1)+'\n')
