"""Verify the published schedule test on CPU using the anonymized paired records."""
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
from itertools import product
from statistics import mean,stdev
from hashlib import sha256
from math import sqrt,comb
import csv,io,json
if __package__:
    from .query_schedule import decide,offset
else:
    from query_schedule import decide,offset

def replay(arm,trial,H):
    calls=[]
    for j,flag,called in trial['ticks']:
        raw='grid' if j%100==0 else 'stall' if flag else None
        ask=decide(arm,len(calls),j,flag,H,raw)
        if ask:
            calls.append(j)
            if flag:return j,calls
            if len(calls)==3:break
    return 0,calls

def main():
    if not __debug__:raise RuntimeError('run without -O to enable checks')
    here=Path(__file__).resolve().parent
    docs=here.parents[1]/'docs'
    with ZipFile(docs/'analysis.zip')as package:
        assert package.testzip() is None
        manifest={y:x for x,y in [l.split('  ',1) for l in package.read('SHA256SUMS').decode().splitlines()]}
        def read(key):
            data=package.read(key)
            assert sha256(data).hexdigest()==manifest[key]
            return data
        assert read('control/query_schedule.py')==(here/'query_schedule.py').read_bytes()
        raw=json.loads(read('evidence/independent_bins.json'))
        expected=json.loads(read('evidence/independent_expected.json'))
    names=raw['tasks']
    assert len(set(names))==len(names)==10
    seen=set()
    for task,c,b,verdicts in raw['expert']:
        seeds=[offset(b)+i for i,v in enumerate(verdicts) if v=='accepted']
        assert len(seeds)==10 and verdicts[-1]=='accepted'
        for j,seed in enumerate(seeds):seen.add((task,c,b,j,seed))
    assert len(seen)==2000
    stats={}
    for z in raw['starts']:
        t,c,b,j=[z[k] for k in ('task','condition','block','index')]
        seen.remove((t,c,b,j,z['seed']))
        cell=stats.setdefault((names[t],c),Counter())
        cell['starts']+=1
        cell['plain']+=z['plain']['y']
        for arm in ('first','reserve'):
            reset,calls=replay(arm,z[arm],z['limit'])
            assert z[arm]['reset']==reset and z[arm]['queries']==calls
            cell[arm]+=z[arm]['y']
            cell[arm+'_resets']+=int(bool(reset))
            cell[arm+'_queries']+=len(calls)
            cell[arm+'_screens']+=len(z[arm]['ticks'])
        change=z['reserve']['y']-z['first']['y']
        cell['gains']+=int(change>0)
        cell['losses']+=int(change<0)
        cell['net']+=change
    assert not seen and len(stats)==20
    with (docs/'robotwin-query.csv').open(encoding='utf-8',newline='')as f:published=list(csv.DictReader(f))
    assert len(published)==len(set((z['task'],z['condition'])for z in published))==20
    for r in published:
        cnt=stats[r['task'],r['condition']]
        assert cnt['starts']==100
        assert all(int(r[k])==v for k,v in cnt.items())
    effects=[sum(stats[k,c]['net'] for c in ('clean','rand'))*.5 for k in names]
    mid=mean(effects);half=2.2621571628540993*stdev(effects)/sqrt(10)
    ref=expected['all']['reserve_minus_first']
    assert all(abs(x-y)<1e-8 for x,y in zip([mid,mid-half,mid+half],ref['interval']))
    swaps=sum(abs(sum(s*x for s,x in zip(p,effects)))>=abs(sum(effects)) for p in product([1,-1],repeat=10))
    total=sum(stats.values(),Counter())
    assert total['gains']==ref['up'] and total['losses']==ref['down']
    assert abs(swaps/1024-ref['p_swap'])<1e-12
    up,down=total['gains'],total['losses']
    p_exact=min(1,2*sum(comb(up+down,k) for k in range(1+min(up,down)))/2**(up+down))
    assert abs(p_exact-ref['p_episode'])<1e-10
    print('Verified 2,000 triplets, 20 task-condition rows, both schedules and both sensitivity checks.')
    print('Successes (Plain, First-three, Reserve):',*[total[x]for x in ['plain','first','reserve']])
    print(f"Reserve minus First-three: {up} gains, {down} losses, {mid:+.2f} points [{mid-half:.2f}, {mid+half:.2f}]")
if __name__=='__main__':main()
