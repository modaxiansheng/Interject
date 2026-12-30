"""Exploratory time coverage. Run two fixed clocks on the same unmodified development paths."""
from pathlib import Path
from collections import defaultdict,Counter
from math import isclose
import json
def walk(H,end,candidates,reserve):
    """Replay on the observed prefix. Only eligibility, the public cap and the current flag are used."""
    used=0
    screens=0
    for t in range(100,min(H-99,end),50):
        if used==3:break
        screens+=1
        flag=candidates.get(t,0)
        grid=t%100==0
        assert (t in candidates)==(grid or bool(flag))
        if not grid and not flag:continue
        if reserve and used==2 and t<(H-100)//100*100 and not flag:continue
        used+=1
        if flag:return t,used,screens
    return 0,used,screens

def summarize(rows,timing):
    by=defaultdict(list)
    totals=Counter()
    source=defaultdict(lambda:[0.,0.,0.,0.])
    ids=sorted({r[0] for r in rows if r[6]})
    assert len(ids)==39 and {r[0] for r in rows}==set(range(40))
    for t,H,y,end,seq,w,obs,aband in rows:
        q=dict(seq)
        assert len(q)==len(seq) and sorted(q)==list(q)
        assert 0<end<=H and H%100==0 and y in [0,1]
        assert all(100<=s<=H-100 and s%50==0 and s<end and f in [0,1] and (f or s%100==0) for s,f in seq)
        assert all(s in q for s in range(100,min(H-99,end),100))
        assert bool(w)==bool(obs) and (not obs or (1<=len(obs)+len(aband)<=3 and w>=1))
        matched={}
        for step,c,r in obs:
            assert step not in matched and c in (0,1,2) and r in (0,1,2)
            matched[step]=(w,c,r)
            cell=source[ids.index(t),H,step,int(step%100==0),q[step]]
            for j,x in enumerate((1,w,w*c/2,w*r/2)):cell[j]+=x
        a,b,c=walk(H,end,q,False)
        i,j,k=walk(H,end,q,True)
        hits=[s for s,z in seq if z]
        first=hits[0] if hits else 0
        assert i==first and a==(first if first<=300 else 0)
        assert not a or a==i
        assert 0<=b<=3 and 0<=j<=3 and k>=c
        group='early' if a else 'extra' if i else 'no_flag'
        m=matched.get(first)
        if first and not m:assert not obs or first in aband
        by[group].append((t,y,m,bool(obs)))
        totals.update(rollouts=1,flags=int(bool(first)),no_candidates=int(not seq),ordinary_queries=b,
                      reserve_queries=j,ordinary_screens=c,reserve_screens=k,
                      more_queries=int(j>b),fewer_queries=int(j<b),extra_screens=k-c,
                      first_matched=int(m is not None),all_stalled_branches=sum(q[s] for s in matched))
    assert len(source)==len(timing)
    for z in timing:
        assert all(isclose(a,b,abs_tol=1e-8) for a,b in zip(source[tuple(z[:5])],z[5:]))
    def group(items):
        sol=[m for t,y,m,v in items if m]
        ret=dict(trajectories=len(items),tasks=len({t for t,_,_,_ in items}),plain_success=sum(y for t,y,_,_ in items),
                 plain_failure=sum(1-y for t,y,_,_ in items),with_branches=len(sol),
                 matched_tasks=len({t for t,y,m,v in items if m}),matched_plain_success=sum(y for t,y,m,v in items if m),
                 quota_omitted=sum(not v for _,_,_,v in items),abandoned=sum(v and m is None for _,_,m,v in items))
        if sol:
            scores=defaultdict(int)
            for task,plain,m,v in items:
                if m:scores[task]+=m[2]-m[1]
            ret['branch_counts']=[sum(x[i] for x in sol) for i in [1,2]]+[2*len(sol)]
            ret['task_signs']=[sum(((v>0)-(v<0))==sign for v in scores.values()) for sign in (1,0,-1)]
            assert sum(ret['task_signs'])==ret['matched_tasks']
            for label,quota in [('quota',True),('uniform',False)]:
                w=[r[0] if quota else 1 for r in sol]
                C,R=[50*sum(r[k]*z for z,r in zip(w,sol))/sum(w) for k in [1,2]]
                ret[label]=dict(weight=sum(w),continue_pct=C,reset_pct=R,change=R-C)
        return ret
    assert totals['flags']==len(by['early'])+len(by['extra'])
    none=by.pop('no_flag')
    out=dict(counts=dict(totals),no_flag={'trajectories':len(none),'plain_success':sum(x[1] for x in none)})
    for key in ('early','extra'):out[key]=group(by[key])
    out['all_first']=group(by['early']+by['extra'])
    assert out['all_first']['with_branches']==totals['first_matched']
    return out
if __name__=='__main__':
    p=Path(__file__).resolve().parents[1]/'evidence'
    z=summarize(json.loads((p/'window_bins.json').read_text()),json.loads((p/'timing_bins.json').read_text())['RT'])
    (p/'window_results.json').write_text(json.dumps(z,indent=2)+'\n')
