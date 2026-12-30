"""Audit calibration and the held-out timing population without accessing the simulator."""
from pathlib import Path
import json,collections,math
D=Path(__file__).resolve().parent
def read(p):return json.loads((D/p).read_text())
def verify():
    ref=read('timing/calibration.json')
    t=read('policy/rt/time.json')
    known=read('policy/rt/recovery.json')
    prior=read('timing/rt.json')['rt']['starts']
    final=read('followups/recovery.json')['rt']['starts']
    assert len(prior)==400 and len(final)==800
    assert set(prior).isdisjoint(final)
    retry=read('fixed/reset_outcomes.json')
    recorded=read('fixed/policy/support.json')
    for task in retry:
        effects=[r-x[3]for x,r in zip(ref[task],retry[task],strict=True)]
        assert len(effects)==400
        assert [[z.count(1),z.count(-1)]for z in [effects[:200],effects[200:]]]==recorded[task]
    ids={(name,c,seed) for name,rows in ref.items() for c,seed,*_ in rows}
    assert len(ids)==4000
    for group in (prior,final):
        assert ids.isdisjoint((x['task'],x['condition'],x['seed']) for x in group.values())
    for task,rows in ref.items():
        assert len(rows)==400
        steps=sorted(end for _,_,end,y,_ in rows if y)
        cut=100*math.ceil(steps[math.ceil(.85*len(steps))-1]/100)
        rest=[y for _,_,end,y,ticks in rows if any(h==cut for h,_ in ticks)and not any(s and h<=cut for h,s in ticks)]
        assert cut==t[task] and [sum(rest),len(rest)]==known[task]
    for name in ('plain','rule','lookup','clock','interject'):
        print('Primary study',name,sum(v['arms'][name]['y']for v in prior.values()),'of',len(prior))
    cases=collections.Counter()
    for row in prior.values():
        a=row['arms']
        d=a['clock']['y']-a['interject']['y']
        if not d:continue
        assert a['clock']['q'][0][:2]==a['interject']['q'][0][:2]
        cases[(row['task'],a['clock']['q'][0][0],d)]+=1
    print('Effect of resetting at the elapsed-time check in the primary study',dict(cases))
    print('Verified disjoint starts for timing calibration, the primary study and follow-up')
if __name__=='__main__':verify()
