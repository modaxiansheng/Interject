"""Frozen fresh-start comparison of two query schedules on RoboTwin 2.0."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
from math import sqrt
from statistics import stdev
import json
from scipy.stats import binomtest,t
ARMS=('plain','first','reserve')
CFG=('clean','rand')
LIMITS={'move_stapler_pad':400,'open_microwave':1500,'place_a2b_left':400,'place_a2b_right':400,'place_burger_fries':500,'place_empty_cup':500,'place_mouse_pad':400,'place_phone_stand':400,'put_bottles_dustbin':1700,'put_object_cabinet':700}

def verify(record):
    names=record['tasks'];rows=record['starts']
    assert len(names)==10 and set(names)==set(LIMITS)
    assert len(rows)==2000
    seats=set(); starts={}; gcounts=Counter()
    for z in rows:
        t0,c,b,i=z['task'],z['condition'],z['block'],z['index']
        assert c in CFG and t0 in range(10) and b in range(10) and i in range(10)
        assert (t0,c,b,i) not in seats and (t0,c,z['seed']) not in starts
        seats.add((t0,c,b,i)); starts[t0,c,z['seed']]=i
        assert 100000*(2+b)<=z['seed']<100000*(3+b)
        H=z['limit'];assert H==LIMITS[names[t0]]
        for a in ARMS:
            x=z[a]
            assert x['y'] in (0,1) and 0<x['end']<=H and x['n']>0 and x['charged']>=0
            # Reconstruct the schedule from observed motion, independently of the model log.
            fact=dict((j,f) for j,f,k in x['ticks'])
            assert all(f in (0,1) and k in (0,1) for _,f,k in x['ticks'])
            steps=[];queries=[];reset=0
            for j in range(100,min(H-99,x['end']),50):
                steps.append(j)
                assert j in fact,(j,a)
                if a=='plain':continue
                if fact[j]:
                    queries.append(j);reset=j
                    break
                due=(j%100==0)
                if due and (len(queries)<2 or a=='first' or j==H-100):
                    queries.append(j)
                    if len(queries)==3:break
            assert steps==[j for j,_,_ in x['ticks']]
            assert queries==[j for j,_,k in x['ticks'] if k]==x['queries']
            assert x['reset']==reset and len(queries)<=3
            if not reset:assert x['charged']==0
        for x,y,k in [('plain','first','pf'),('plain','reserve','pr'),('first','reserve','fr')]:
            overlap=list(zip(z[x]['ticks'],z[y]['ticks']))
            assert z[k]['overlap']==len(overlap)
            assert z[k]['same_flags']==int(all(px[:2]==py[:2] for px,py in overlap))
            assert all(z[k][key] in (0,1) for key in ('same_prefix','same_digest'))
    seen=set()
    for task,c,b,screen in record['expert']:
        assert (task,c,b) not in seen and task in range(10) and c in CFG and 0<=b<10
        seen.add((task,c,b))
        assert len(screen)<=100000 and screen.count('accepted')==10 and screen[-1]=='accepted'
        pos=[j for j,v in enumerate(screen) if v=='accepted']
        assert all(starts[task,c,100000*(2+b)+j]==i for i,j in enumerate(pos))
        gcounts.update(screen)
    assert len(seen)==200 and gcounts['accepted']==2000
    assert set(gcounts)<={'accepted','expert_failure','planner_exception','unstable','other_error','postcheck_skip'}
    return dict(candidates=sum(gcounts.values()),**gcounts)

def phase(z):
    first=next((j for j,f,_ in z['plain']['ticks'] if f),None)
    return 'no_flag' if first is None else ('early' if first<=300 else 'late')

def rate(rows,a):
    sims=[z[a] for z in rows]
    return dict(starts=len(sims),success=sum(x['y'] for x in sims),attempts=sum(bool(x['reset']) for x in sims),
        queries=sum(len(x['queries']) for x in sims),screens=sum(len(x['ticks']) for x in sims),
        resets_early=sum(0<x['reset']<=300 for x in sims),resets_late=sum(x['reset']>300 for x in sims),
        reached=sum(bool(z[a]['reset']) and not z['plain']['y'] for z in rows),
        missed=sum(not z[a]['reset'] and not z['plain']['y'] for z in rows),
        changed_on_success=sum(bool(z[a]['reset']) and z['plain']['y'] for z in rows),
        resets_at_grid=sum(x['reset']>0 and x['reset']%100==0 for x in sims),
        queries_per_episode=[sum(len(x['queries'])==j for x in sims) for j in range(4)],
        charged=sum(x['charged'] for x in sims),errors=sum(x['error'] for x in sims))

def comparison(rows,a='first',b='reserve'):
    n=len(rows)
    u=sum(z[b]['y'] and not z[a]['y'] for z in rows)
    d=sum(z[a]['y'] and not z[b]['y'] for z in rows)
    x=sum(z[a]['y'] for z in rows); y=sum(z[b]['y'] for z in rows)
    assert u-d==y-x
    return dict(n=n,base=x,new=y,up=u,down=d,ties=n-u-d,net=u-d,points=100*(u-d)/n if n else None)

def infer(rows,a,b):
    pairs=comparison(rows,a,b)
    q=[]
    for i in range(10):
        s=[z for z in rows if z['task']==i]
        assert len(s)==200
        q.append(comparison(s,a,b)['net'])
    n=len(q)
    effect=sum(q)/20
    assert abs(effect-pairs['points'])<1e-10
    half=float(t.ppf(.975,n-1))*stdev(q)*.5/sqrt(n)
    p=sum(abs(sum(z*v for z,v in zip(q,signs)))>=abs(sum(q)) for signs in product([-1,1],repeat=n))/(2**n)
    k=pairs['up']+pairs['down']
    mc=float(binomtest(pairs['up'],k,.5).pvalue) if k else 1.
    omit=[.5*(sum(q)-y)/(n-1) for y in q]
    return dict(pairs,interval=[effect,effect-half,effect+half],task_count_changes=q,
        task_signs=[sum(y>0 for y in q),q.count(0),sum(y<0 for y in q)],leave_one_out=[min(omit),max(omit)],
        p_swap=p,p_episode=mc)

def summary(rows):
    return dict(clocks={a:rate(rows,a) for a in ARMS},reserve_minus_first=comparison(rows),
                first_minus_plain=comparison(rows,'plain','first'),reserve_minus_plain=comparison(rows,'plain','reserve'))
def diagnose(rows,k):
    p={'pf':('plain','first'),'pr':('plain','reserve'),'fr':('first','reserve')}[k]
    a,b=p
    same=[z for z in rows if z[a]['reset']==z[b]['reset']]
    changed=[z for z in rows if z[a]['reset']!=z[b]['reset']]
    return dict(different_flags=sum(1-z[k]['same_flags'] for z in rows),
        different_prefix=sum(1-z[k]['same_prefix'] for z in rows),
        different_digest=sum(1-z[k]['same_digest'] for z in rows),
        equal_reset_time=comparison(same,a,b),unequal_reset_time=comparison(changed,a,b),
        equal_action_digest_changes=sum(1-z[k]['same_digest'] for z in same),
        equal_action_duration_changes=sum(z[a]['end']!=z[b]['end'] for z in same),
        resets_only_in_second=sum(not z[a]['reset'] and bool(z[b]['reset'])for z in changed),
        resets_only_in_first=sum(not z[b]['reset'] and bool(z[a]['reset'])for z in changed))

def compute(record):
    screen=verify(record);r=record['starts'];names=record['tasks']
    out=dict(screen=screen,all=summary(r))
    for a,b in [('first','reserve'),('plain','reserve'),('plain','first')]:
        out['all'][b+'_minus_'+a]=infer(r,a,b)
    for var,key in [('condition',lambda x:x['condition']),('horizon',lambda x:'long' if x['limit']>600 else 'short'),
                    ('schedule_support',lambda x:'can_differ' if x['limit']>400 else 'identical'),
                    ('phase',phase),('task',lambda x:names[x['task']]),('block',lambda x:str(x['block']))]:
        vals=sorted(set(map(key,r)))
        if var=='phase':vals=['early','late','no_flag']
        out[var]={}
        for v in vals:
            sub=[x for x in r if key(x)==v]
            result=summary(sub)
            result['net_contribution']=result['reserve_minus_first']['net']/20
            out[var][v]=result
        assert abs(sum(d['net_contribution'] for d in out[var].values())-out['all']['reserve_minus_first']['points'])<1e-10
    out['task_conditions']={name:{c:summary([x for x in r if names[x['task']]==name and x['condition']==c]) for c in CFG} for name in names}
    delta=out['all']['reserve_minus_first']['task_count_changes']
    active=sum(x!=0 for x in delta)
    out['nonzero_tasks']=active
    out['minimum_sign_probability']=min(1.,2./2**active)
    assert out['all']['reserve_minus_first']['p_swap']>=out['minimum_sign_probability']
    out['agreement']={k:diagnose(r,k) for k in ['pf','pr','fr']}
    out['added_resets']=summary([x for x in r if not x['first']['reset'] and x['reserve']['reset']])
    groups=out['phase']
    lo=groups['late']['clocks']['plain'];n=lo['starts'];extra=groups['late']['reserve_minus_first']
    out['opportunity']=dict(late_starts=n,late_share_points=n/20,late_plain_failures=n-lo['success'],
        perfect_recovery_points=(n-lo['success'])/20,late_change_points=extra['net']/20,
        other_change_points=(out['all']['reserve_minus_first']['net']-extra['net'])/20,
        remaining_flips=sum(groups[g]['reserve_minus_first'][s] for s in ['up','down'] for g in ('early','no_flag')))
    out['cost_change']={k:out['all']['clocks']['reserve'][k]-out['all']['clocks']['first'][k] for k in ['attempts','queries','screens','charged','reached','changed_on_success']}
    out['joint']=[sum((4*x['plain']['y']+2*x['first']['y']+x['reserve']['y'])==i for x in r) for i in range(8)]
    return out
if __name__=='__main__':
    d=Path(__file__).resolve().parents[1]/'evidence'
    result=compute(json.loads((d/'independent_bins.json').read_text()))
    (d/'independent_results.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
