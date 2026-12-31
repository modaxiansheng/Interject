"""Summarize independent rollouts; never conflate a changed outcome with a causal rescue."""
from pathlib import Path as P
import sys,csv,collections,json,hashlib,gzip,math,statistics
from scipy.stats import t
D=P(__file__).resolve().parent/'results'
def load(k):
    return json.loads(gzip.decompress((D/(k+'.json.gz')).read_bytes()))
def view(pairs):
    group=collections.defaultdict(list);events=collections.Counter();reasons=collections.Counter()
    for a,b in pairs:
        group[a['task']].append(int(b['success'])-int(a['success']))
        events.update(x['event']for x in b['checks'])
        reasons.update(x.get('reason',x['choice'])for x in b['checks'])
    def wins(act,cond=lambda x: True):
        block=[(int(a['success']),int(b['success'])) for a,b in pairs if b['intervened']==act and cond(b)]
        return dict(n=len(block),gain=block.count((0,1)),loss=block.count((1,0)),both=block.count((1,1)),neither=block.count((0,0)))
    delta=[statistics.mean(v)*100 for v in group.values()];m=statistics.mean(delta);n=len(delta)
    q=float(t.ppf(.975,n-1))*statistics.stdev(delta)/n**.5 if n>=2 else None
    return dict(n=len(pairs),tasks=len(group),plain=sum(int(a['success'])for a,b in pairs),
        interject=sum(int(b['success'])for a,b in pairs),task_delta=m,ci_task=[m-q,m+q]if q is not None else None,
        total_queries=sum(len(b['checks'])for a,b in pairs),queried=sum(bool(b['checks'])for a,b in pairs),
        events=events,reasons=reasons,acted=wins(True),untouched=wins(False),
        persistent_empty=wins(True,lambda b:b['checks'][-1].get('reason')=='persistent_empty'),
        same_digest_without_action=sum(not b['intervened']and a['action_sha']==b['action_sha']for a,b in pairs),
        instruction_equal=sum(a['instruction']==b['instruction'] for a,b in pairs))
def report(phase):
    if phase=='official':
        rows=load('rc_base')+load('rc_rank')
    else:rows=load('rc_'+phase)
    expected={'pilot':12,'practice':204,'official':2500}[phase]
    plain={r['id']:r for r in rows if r['policy']=='plain'}
    agent={r['id']:r for r in rows if r['policy']=='interject'}
    assert len(plain)==len(agent)==expected and 2*expected==len(rows) and set(plain)==set(agent)
    assert len({r['xr_sha'] for r in rows})==1 and all(r['phase']==phase for r in rows)
    pairs=[(plain[x],agent[x])for x in sorted(plain)]
    assert all(all(a[k]==b[k]for k in ['id','task','category','ep_seed','task_index','noise','attention'])for a,b in pairs)
    ans={'all':view(pairs)}
    def sub(k):
        return {v:view([(a,b)for a,b in pairs if a[k]==v]) for v in sorted({a[k]for a,b in pairs})}
    ans['category']=sub('category');ans['task']=sub('task')
    if phase=='official':
        assert len(ans['task'])==50 and all(v['n']==50 for v in ans['task'].values())
        assert {k:v['n']for k,v in ans['category'].items()}=={'atomic_seen':900,'composite_seen':800,'composite_unseen':800}
    (D/('rc_'+phase+'_summary.json')).write_text(json.dumps(ans,indent=1,ensure_ascii=False,allow_nan=False))
    with (D/('rc_'+phase+'_table.csv')).open('w',newline='')as f:
        w=csv.writer(f);w.writerow(['group','n','VLA','Interject','VLA_pct','Interject_pct','d_pp','low_pp','high_pp','queried','acted','up_acted','down_acted','up_no_action','down_no_action','instructions_same'])
        for tag,v in [('all',ans['all']),*ans['category'].items(),*ans['task'].items()]:
            w.writerow([tag,v['n'],v['plain'],v['interject'],round(100*v['plain']/v['n'],4),round(100*v['interject']/v['n'],4),round(v['task_delta'],4),
                *(map(lambda x:round(x,4),v['ci_task'])if v['ci_task'] else ('','')),v['queried'],v['acted']['n'],v['acted']['gain'],v['acted']['loss'],v['untouched']['gain'],v['untouched']['loss'],v['instruction_equal']])
    print(phase,json.dumps(ans['all'],ensure_ascii=False))
    return ans
if __name__=='__main__':report(sys.argv[1])
