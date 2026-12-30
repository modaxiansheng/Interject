"""Recompute the two fixed schedules without reading completion labels. All paths are passive."""
from collections import Counter
from pathlib import Path
from runpy import run_path

def closed_form(ticks,limit,which):
    # For these horizons the last legal grid point equals H-100.
    assert limit>=400 and limit%100==0
    last=300 if which=='first' else limit-100
    flags=[t for t,f,_ in ticks if f and t<=last]
    stop=flags[0] if flags else 0
    steps=[t for t,f,_ in ticks if t<=last and (not stop or t<=stop)]
    queries=[t for t in steps if t in (100,200,last,stop)]
    return stop,queries,len(steps)

def deployed(ticks,limit,which,decide):
    asked=[];n=0
    for j,hit,_ in ticks:
        n+=1
        raw='grid' if j%100==0 else 'stall' if hit else None
        if decide(which,len(asked),j,hit,limit,raw) is None:continue
        asked.append(j)
        if hit:return j,asked,n
        if len(asked)==3:break
    return 0,asked,n

def verify_clock(record,decide):
    keys=('first','reserve')
    counts={k:Counter(tests=0,queries=0,resets=0,reset_mismatches=0,query_mismatches=0,
                      test_count_mismatches=0) for k in keys}
    together=Counter(extra_test_paths=0,save_one=0,added_resets=0,observed_late_set_differences=0,
                     any_history_difference=0,unchanged_400_clocks=0)
    for z in record['starts']:
        ticks=z['plain']['ticks'];H=z['limit']
        late=next((t for t,f,_ in ticks if f),0)>300
        a,b=[closed_form(ticks,H,k)for k in keys]
        assert a[2]<=b[2] and 0<=len(a[1])-len(b[1])<=1
        assert (a[0]!=b[0])==late
        assert (a[0]==b[0])or(a[0]==0 and b[0]>300)
        if H==400:assert a==b
        together['save_one']+=len(a[1])-len(b[1])
        together['extra_test_paths']+=int(a[2]<b[2])
        together['added_resets']+=late
        together['observed_late_set_differences']+=late!=(not z['first']['reset'] and bool(z['reserve']['reset']))
        together['unchanged_400_clocks']+=int(H==400 and all(z['first'][k]==z['reserve'][k]for k in ('ticks','queries','reset')))
        diff=False
        for k,h in zip(keys,(a,b)):
            assert h==deployed(ticks,H,k,decide)
            x=z[k];p=counts[k];reset,asked,n=h
            assert deployed(x['ticks'],H,k,decide)==(x['reset'],x['queries'],len(x['ticks']))
            p['resets']+=int(bool(reset));p['queries']+=len(asked);p['tests']+=n
            p['reset_mismatches']+=int(reset!=x['reset'])
            p['query_mismatches']+=int(asked!=x['queries'])
            p['test_count_mismatches']+=int(n!=len(x['ticks']))
            diff|=x['reset']!=reset or asked!=x['queries'] or len(x['ticks'])!=n
        together['any_history_difference']+=int(diff)
    assert counts['first']['queries']-counts['reserve']['queries']==together['save_one']
    assert counts['reserve']['resets']-counts['first']['resets']==together['added_resets']
    return {k:dict(v) for k,v in dict(counts,paired=together).items()}

def exhaust(limits,decide):
    # At most the first flag can affect the two programs. Enumerate all possible
    # first flags for each eligible prefix including one empty prefix.
    n=0
    for H in sorted(set(limits)):
        grid=list(range(100,H-99,50))
        for end in range(len(grid)+1):
            for t0 in [0]+grid[:end]:
                ticks=[[t,int(t==t0),0]for t in grid[:end]]
                a,b=[closed_form(ticks,H,k)for k in ('first','reserve')]
                assert a==deployed(ticks,H,'first',decide) and b==deployed(ticks,H,'reserve',decide)
                assert (a[0]!=b[0])==(t0>300)
                assert len(a[1])-len(b[1]) in (0,1) and 0<=a[2]<=b[2]<=end
                if H==400:assert a==b
                n+=1
    return n
if __name__=='__main__':
    import json
    folder=Path(__file__).resolve().parent
    gate=run_path(str(folder/'query_schedule.py'))['decide']
    e=folder.parent/'evidence'
    data=json.loads((e/'independent_bins.json').read_text())
    results=verify_clock(data,gate)
    results['distinct_prefixes']=exhaust([z['limit']for z in data['starts']],gate)
    (e/'path_clock_results.json').write_text(json.dumps(results,indent=1)+'\n')
