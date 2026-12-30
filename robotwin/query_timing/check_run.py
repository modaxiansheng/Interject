"""Read-only audit for new simulations. Emit a compact de-identified JSON on stdout."""
import collections
import hashlib
import json
import re
from identity import manifest, RT, WEIGHT_SHA
from query_schedule import offset

def sha_b(b):return hashlib.sha256(b).hexdigest()
def sha(p):return sha_b(p.read_bytes())
def fname(v):return '.'.join(map(str,v))
def one(p):return json.loads(p.read_bytes())
def records(p):
    raw=p.read_bytes()
    assert not raw or raw.endswith(b'\n'),p.name
    return [json.loads(q) for q in raw.splitlines() if q.strip()]
def flag_at(row):
    return next((t for t,flag,hit,_ in row['clock_audit']['eligible'] if flag),None)
def check_row(x,u,idx):
    s,b,c,t=u;g=x['clock_audit']
    assert (x['seed'],s,b)==(g['seed'],g['group'],g['block'])
    assert not x['rollout_error']
    assert x['task']==t and x['config']==c and x['idx']==idx and x['label']==s
    assert 100000*(2+b)<=x['seed']<100000*(3+b) and x['st_seed']==100000*(2+b)
    assert x['ident_sha']==idents[s,b]['ident_sha'] and x['identity']==idents[s,b]
    assert x['split']=='test_unseen' and not x['smoke'] and x['render']=='chunk' and x['n_target']==10
    assert x['arm']==('none' if s=='plain' else 'sup') and x['paired']==(s!='plain')
    assert x['sup_arms']==(None if s=='plain' else 'cont,retry') and x['n_calls']>0
    rg=x['render_guard']
    assert rg['name']=='nan_origin_miss' and rg['shader_sha']=='565c8989a8e28716' and rg['official_shader_sha']=='19f4f8cdd31ce35f'
    assert x['code_sha']=={name:sha(RT/'closed_loop'/name)[:16] for name in ('cl_vpg_rt.py','gate_vpg.py')}
    assert x['steps']>0 and x['cap']%100==0 and x['steps']<=x['cap']
    assert x['n_queries']==len(x['queries'])==g['used']<=x['max_queries']==3
    assert x['n_interv']==len(x['interventions'])==g['stalls']<=x['max_interv']==1
    seen=g['eligible']
    for step,f,w,h in seen:
        assert 100<=step<=x['cap']-100 and step%50==0
        assert f in (0,1) and w in (0,1) and re.fullmatch('[0-9a-f]{16}',h)
    first=flag_at(x)
    grid=list(range(100,x['cap']-99,100))
    if s=='reserve' and len(grid)>2:grid=grid[:2]+grid[-1:]
    # Independent order statistic. No calls to the experimental clock implementation.
    obs=sorted(set(t for t in grid if t<x['steps'] and (first is None or t<=first)) | ({first} if first else set()))[:3] if s!='plain' else []
    assert [t for t,f,w,h in seen if w]==obs==[z['step'] for z in x['queries']]
    stop=min(x['steps']-1,x['cap']-100)
    if len(obs)==3 or (obs and first):stop=min(stop,obs[-1])
    assert [t for t,f,w,h in seen]==list(range(100,stop+1,50))
    fired=first if first in obs else 0
    assert bool(x['n_interv'])==bool(fired)
    for i,z in enumerate(x['queries']):
        assert z['task']==t and z['config']==c and z['seed']==x['seed']
        step=obs[i];hit=step==fired
        assert z['trigger']==('grid' if step%100==0 else 'stall') and bool(z['stalled'])==hit
        assert z['scores']=={'rule':'stall_retry_det','query':i}
        assert z['action']==z['raw_action']=={'action':'retry' if hit else 'continue'}
        assert bool(z.get('intervention'))==hit and not z.get('error') and not z.get('aborted')
        assert [json.loads(m)['action'] for m in z['menu']]==['continue','retry']
        if hit:assert x['interventions']==[z['intervention']]
    if fired:
        iv=x['interventions'][0]
        assert iv['arm']=='retry' and iv['step']==fired and iv['prim']['charged_steps']==x['prim_charged']
    else:assert x['prim_charged']==0
def verify(u,complete=True):
    s,b,c,t=u;key=fname(u);p=D/'out'/(key+'.jsonl')
    rows=records(p)
    if complete:
        flag=one(D/'done'/(key+'.json'))
        assert flag['unit']==list(u) and flag['ident_sha']==idents[s,b]['ident_sha'] and flag['rows']==len(rows)==10 and flag['sha']==sha(p)
    assert sorted(set(x['seed']for x in rows))==[x['seed'] for x in rows] and len(rows)<=10
    for i,x in enumerate(rows):check_row(x,u,i)
    if s!='plain':
        ref=records(D/'out'/(fname(('plain',b,c,t))+'.jsonl'))
        assert len(ref)==10
        for x,y in zip(rows,ref):
            assert all(x[k]==y[k] for k in ('idx','seed','task','config','instruction','cap','render_guard','code_sha','max_interv','max_queries'))
    return rows

def check(root, subset):
    import rt_common as rc
    global D, idents
    D = root
    only_task, condition, block = subset
    TASKS = sorted(rc.holdout_tasks())
    configs = rc.CONFIGS
    groups = ('plain', 'first', 'reserve')
    idents = {}
    stamp = manifest()
    for b in range(10):
        if block is not None and block != b:
            continue
        for s in groups:
            identity = one(D/'ident'/f'{s}{b}.json')
            assert identity['schedule'] == s and identity['block'] == b
            assert identity['manifest'] == stamp and identity['policy_sha256'] == WEIGHT_SHA
            assert identity['seed0'] == offset(b) and identity['n'] == 10
            assert identity['ident_sha'] == sha_b(json.dumps({k:v for k,v in identity.items() if k != 'ident_sha'}, sort_keys=True).encode())[:16]
            if s != 'plain':
                assert identity['plain_ident'] == idents['plain',b]['ident_sha']
            idents[s,b] = identity

    def act(x):return x['interventions'][0]['step'] if x['n_interv'] else 0
    def code(x):
        return dict(y=int(x['success']),end=x['steps'],reset=act(x),n=x['n_calls'],ticks=[[z[0],z[1],z[2]]for z in x['clock_audit']['eligible']],
                    queries=[z['step'] for z in x['queries']],charged=x['prim_charged'],error=int(bool(x['rollout_error'])))
    def audit(x,y):
        # Compare motion histories and executed actions to the last boundary seen by both schedules.
        xq=x['clock_audit']['eligible'];yq=y['clock_audit']['eligible']
        pairs=list(zip(xq,yq))
        return dict(overlap=len(pairs),same_flags=int(all(a[:2]==b[:2] for a,b in pairs)),same_prefix=int(all(a[3]==b[3] for a,b in pairs)),same_digest=int(x['digest']==y['digest']))
    def zq(v):
        return (v['task'],v['config'],v['seed'],v['step'],v['trigger'],v['stalled'],v['action']['action'])
    seen=set();packing=[];checks=collections.Counter();logs=collections.Counter();roster=[]
    for b in range(10):
        if block is not None and b != block:
            continue
        for c in configs:
            if condition and c != condition:
                continue
            for t in TASKS:
                if only_task and t != only_task:
                    continue
                data=[]
                for s in groups:
                    u=(s,b,c,t);stem=fname(u)
                    source=D/'out'/(stem+'.jsonl')
                    rows=verify(u)
                    assert all(z['t_policy']>0 and z['t_rollout']>0 for z in rows)
                    qfile=D/'out'/(stem+'.queries.jsonl')
                    raw=records(qfile) if qfile.exists() else []
                    x=collections.Counter(map(zq,raw))
                    y=collections.Counter(zq(v)for z in rows for v in z['queries'])
                    assert not (y-x)
                    logs[s+'_recorded']+=len(raw);logs[s+'_included']+=sum(y.values())
                    logs[s+'_extra']+=sum((x-y).values())
                    logs[s+'_unmatched']+=sum(k for v,k in (x-y).items() if v not in y)
                    data.append(rows)
                assert len(data)==3
                cache=D/'cache'/(fname(('plain',b,c,t))+'.jsonl')
                entries=records(cache)
                valid=set();lower=100000*(2+b);trial=[]
                for j,e in enumerate(entries):
                    task,cf,seed=e['key'].split('|');seed=int(seed)
                    assert (task,cf,seed)==(t,configs[c],lower+j) and isinstance(e['ok'],bool)
                    k=(t,cf,seed);assert k not in seen
                    seen.add(k)
                    if e['ok']:
                        valid.add(seed);reason='accepted'
                    elif str(e['why']).startswith('expert_failed'):
                        reason='planner_exception' if 'planner_ex' in str(e['why']) else 'expert_failure'
                    elif e['why']=='unstable': reason='unstable'
                    else:reason='other_error'
                    trial.append(reason)
                    checks[reason]+=1
                tested={x['seed']for x in data[0]}
                assert len(tested)==10 and tested<=valid
                assert max(tested)==lower+len(entries)-1
                missing=valid-tested
                checks['skipped_after_screen']+=len(missing)
                for seed in missing:trial[seed-lower]='postcheck_skip'
                roster.append([TASKS.index(t),c,b,trial])
                for plain,first,reserve in zip(*data):
                    assert len({(v['idx'],v['seed'],v['instruction'],v['cap']) for v in [plain,first,reserve]})==1
                    packing.append(dict(task=TASKS.index(t),condition=c,block=b,index=plain['idx'],seed=plain['seed'],limit=plain['cap'],
                                plain=code(plain),first=code(first),reserve=code(reserve),
                                pf=audit(plain,first),pr=audit(plain,reserve),fr=audit(first,reserve)))
    assert len(packing) == 10*len(roster) > 0
    print(json.dumps(dict(tasks=TASKS, starts=packing, expert=roster), separators=(',',':')))
    return 0
