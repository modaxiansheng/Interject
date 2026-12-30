"""Reconstruct the observation window of the program, then compare checkpoint times."""
import json
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'evidence'
def get(name):
    return json.loads((p/(name+'.json')).read_text())
def audit(rows,paired):
    assert len(rows)==len(paired)
    flat=[]
    for cell,gold in zip(rows,paired):
        counts=[0]*8
        for tag,plain,rule,acted,cap,after,full,*clock in cell:
            units=clock.pop()
            assert tag in ('all','bottle') and plain in (0,1) and rule in (0,1) and acted in (0,1)
            assert units>0 and 0<cap and after in (0,1) and full in (0,1)
            assert acted<=len(clock)<=3 and sorted(set(clock))==clock
            assert all(0<v<=cap for v in clock)
            if not clock:assert not after
            if full and clock and clock[-1]<cap:assert after
            counts[4*acted+2*plain+rule]+=units
            flat.extend([(tag,plain,rule,acted,cap,after,full,tuple(clock))]*units)
        assert counts==gold
    return flat
def missed(rows):
    q=[sum(len(x[-1])==i for x in rows) for i in range(4)]
    exhausted=[r for r in rows if len(r[-1])==3]
    assert sum(q)==len(rows)
    return dict(starts=len(rows),checks=q,third_by_midpoint=sum(2*r[-1][-1]<=r[4] for r in exhausted),
                lasts_beyond_third=sum(r[5] for r in exhausted),full_after_third=sum(r[6] for r in exhausted))
def rt_branches(stop):
    # The time cut comes from the online query window, without consulting the branch effects.
    out={}
    rows=get('timing_bins')['RT']
    for bit,name in enumerate(('regular','stall')):
        sub=[r for r in rows if r[4]==bit]
        mass=sum(r[6] for r in sub)
        portions={}
        for which in ('through_last','later'):
            group=[r for r in sub if (r[2]>stop)==(which=='later')]
            n,w,c,y=(sum(r[j] for r in group) for j in range(5,9))
            assert n>0 and 0<=c<=w and 0<=y<=w
            portions[which]=dict(checks=n,tasks=len({r[0] for r in group}),weight_pct=100*w/mass,
                                 plain_pct=100*c/w,retry_pct=100*y/w,difference=100*(y-c)/w)
        ref=get('stalls_results')['quota|'+name+'|retry']
        assert sum(r['checks'] for r in portions.values())==ref['checkpoints']
        assert abs(sum(r['weight_pct']*r['difference']/100 for r in portions.values())-ref['pp'][0])<1e-8
        out[name]=portions
    return out
def analyze(b,arm):
    flat=audit(get('budget_'+b+'_bins'),get('paired_'+b+'_bins')['fresh_to_'+arm])
    m=[r for r in flat if not r[1] and not r[3]]
    d=dict(starts=len(flat),checks=sum(len(r[-1]) for r in flat),resets=sum(r[3] for r in flat),
           unreached=missed(m),both_fail_unreached=missed([r for r in m if not r[2]]))
    if b=='RT':
        last=max(t for r in flat for t in r[-1])
        assert last==300 and all(r[-1]==(100,200,300) for r in m)
        bottles=[r for r in flat if r[0]=='bottle']
        gap=[r for r in m if r[0]=='bottle']
        assert bottles and gap and {r[4] for r in bottles}=={1700}
        d.update(last=last,missed_at_grid=len(m),bottle=dict(starts=len(bottles),
                 plain=sum(r[1] for r in bottles),rule=sum(r[2] for r in bottles),
                 acted=sum(r[3] for r in bottles),flips=sum(r[1]!=r[2] for r in bottles),
                 missed=len(gap),reached_limit=sum(r[6] for r in gap),unexamined_steps=1700-last))
        d['branches']=rt_branches(last)
    return d
if __name__=='__main__':
    for b,arm in dict(LP='stall_retry',RC='stall_retry_any',RT='stall').items():
        d=analyze(b,arm)
        (p/('budget_'+b+'_results.json')).write_text(json.dumps(d,indent=2)+'\n')
