"""Verify the three local tables with Python 3.9+. Never executes nested archives."""
from pathlib import Path
import csv,io,hashlib,zipfile,json,tempfile,collections,sys

"""Recompute the public tables from a compact, unfiltered event ledger. Python 3.9+, no models."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,json,hashlib,sys,statistics,re
ROOT=Path(__file__).resolve().parent
FIELDS='group,task,case,episode,seed,success,queries,acted,steps,base_success,matched_instruction,uniform_alert'.split(',')
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def check(val,msg):
    if not val:raise ValueError(msg)
def split(rows,field):
    by=defaultdict(list)
    for v in rows:by[v[field]].append(v)
    return by
def rate(vals,field='success'):
    return 100*sum(v[field]for v in vals)/len(vals)
def total(vals):
    return dict(n=len(vals),succeeded=sum(v['success']for v in vals),pct=round(rate(vals),6),
                asked=sum(v['queries']>0 for v in vals),acted=sum(v['acted']for v in vals))
def tally(path,k):
    with path.open(newline='',encoding='utf-8') as f:
        data=csv.DictReader(f)
        check(data.fieldnames==FIELDS,'header')
        rows=list(data)
    counts=Counter()
    for r in rows:
        check(len(r)==len(FIELDS) and all(re.fullmatch('[a-zA-Z0-9_]+',r[n])for n in FIELDS[:2]),'unexpected label')
        for name in FIELDS[2:9]:r[name]=int(r[name])
        if k=='rc':
            for name in FIELDS[9:]:
                r[name]=int(r[name]);check(r[name] in (0,1),'control field')
        else:check(not any(r[f] for f in FIELDS[9:]),'unexpected control')
        check(r['success'] in (0,1) and r['steps']>0 and r['acted']in(0,1)and r['acted']<=r['queries']<=3,'episode')
        counts[r['group'],r['task']]+=1
    conditions,per={'lp':(200,50),'rc':(50,50),'rt':(100,100)}[k]
    check(len(counts)==conditions and set(counts.values())=={per},'coverage')
    bins=split(rows,'case')
    check(set(bins)==set(range(conditions)),'case IDs')
    for ix,rs in bins.items():
        check(len({(v['task'],v['group']) for v in rs})==1,'mixed cases')
        check(len(rs)==per and {v['episode']for v in rs}==set(range(per)),'duplicate or missing episode')
        pairs=sorted((v['episode'],v['seed'])for v in rs)
        seeds=[v for _,v in pairs]
        if k=='lp':check(seeds==list(range(per)),'initial state')
        if k=='rc':check(seeds==[7+50*ix+t for t in range(per)],'construction seed')
        if k=='rt':check(seeds[0]>=100000 and seeds==sorted(set(seeds)),'expert order')
    groups=split(rows,'group')
    out={'benchmark':k,'all':total(rows),'groups':{g:total(a) for g,a in sorted(groups.items())}}
    if k=='lp':
        axes=['object','swap','lan','task','env']
        suites=['goal','spatial','object','10']
        check(set(groups)=={'libero_'+n+'_'+a for a in axes for n in suites},'suite coverage')
        for n in suites:
            check(len({v['task']for a in axes for v in groups['libero_'+n+'_'+a]})==10,'task count')
        check(bins[117][0]['group']=='libero_10_object','mug repair')
        out['axes']={a:total([r for n in suites for r in groups['libero_'+n+'_'+a]])for a in axes}
        out['without_117']=total([v for v in rows if v['case']!=117])
    if k=='rt':
        check(set(groups)=={'demo_clean','demo_randomized'} and len(split(rows,'task'))==50,'two environments')
    if k=='rc':
        check({k:len(v)for k,v in groups.items()}=={'atomic_seen':900,'composite_seen':800,'composite_unseen':800},'split count')
        check(len(split(rows,'task'))==50,'task count')
        out['control_pct']=round(rate(rows,'base_success'),6)
        out['difference_pp']=round(rate(rows)-rate(rows,'base_success'),6)
        out['same_instruction']=sum(v['matched_instruction'] for v in rows)
        for act in (0,1):
            tab=Counter((v['base_success'],v['success'])for v in rows if v['acted']==act)
            out['acted' if act else 'no_action']={str(i)+str(j):tab[i,j]for i in(0,1)for j in (0,1)}
        keep=[v for v in rows if not v['uniform_alert']]
        clusters=split(keep,'task')
        check(len(clusters)==50,'insufficient observations')
        out['flagged']=len(rows)-len(keep)
        out['unflagged_task_mean_pct']={f:round(statistics.mean(rate(g,f) for g in clusters.values()),6)for f in ('success','base_success')}
    return out
def compare_seeds(path):
    # Ledger order matters. Each condition stops at the hundredth valid expert seed.
    conditions={};at=Counter();counts=Counter();next_id=Counter()
    with (path/'episodes.csv').open(newline='')as stream:
        for x in csv.DictReader(stream):
            key=int(x['case']),int(x['episode'])
            check(key not in conditions,'duplicate episode')
            conditions[key]=(x['task'],x['group'],int(x['seed']))
    with (path/'expert_candidates.csv').open(newline='')as stream:
        records=csv.DictReader(stream)
        check(records.fieldnames==['case','task','group','seed','status'],'admission fields')
        for v in records:
            ix=int(v['case']);seed=int(v['seed']);state=v['status']
            check(ix in range(100) and next_id[ix]<100,'admission overflow')
            check(seed==100000+at[ix],'discontinuous expert candidates')
            check(state in ('valid','unstable','expert_failed','expert_error'),'candidate status')
            expected=conditions[ix,next_id[ix]]
            check((v['task'],v['group'])==expected[:2],'admission condition')
            if state=='valid':
                check(seed==expected[2],'evaluation and expert seeds disagree')
                next_id[ix]+=1
            at[ix]+=1;counts[state]+=1
    check(len(conditions)==10000 and counts['valid']==10000,'incomplete expert ledger')
    return dict(counts)
def camera_summary(root):
    with (root/'episodes.csv').open(newline='')as f:
        outcomes={(int(v['case']),int(v['episode'])):int(v['success'])for v in csv.DictReader(f)}
    check(len(outcomes)==10000,'trial count')
    source={};n=0
    with (root/'episode_sources.csv').open(newline='')as f:
        for v in csv.DictReader(f):
            key=int(v['case']),int(v['episode'])
            check(key in outcomes and key not in source,'unexpected origin')
            check(v['mode']in ('primary','continuation')and v['renderer']in ('native','guarded'),'unknown execution class')
            check(re.fullmatch(r'[0-9a-f]{64}',v['manifest']),'source digest')
            n+=int(v['mode']=='continuation')
            source[key]=v['renderer']
    check(source.keys()==outcomes.keys(),'missing provenance')
    guarded=[i for i in source if source[i]=='guarded']
    guarded_ok=sum(outcomes[i]for i in guarded)
    ordinary=sum(outcomes.values())-guarded_ok
    return dict(continuation_rows=n,guard_count=len(guarded),guarded_successes=guarded_ok,
                sensitivity_pct=[ordinary/100,(ordinary+len(guarded))/100])
def validate_probes(root):
    rows={};all_sources={}
    with (root/'episodes.csv').open(newline='')as stream:
        success={(int(x['case']),int(x['episode'])):int(x['success'])for x in csv.DictReader(stream)}
    with (root/'episode_sources.csv').open(newline='') as f:
        for v in csv.DictReader(f):
            key=int(v['case']),int(v['episode'])
            check(key in success and key not in all_sources,'camera provenance')
            all_sources[key]=v
            if v['renderer']=='guarded':rows[key]=v
    check(all_sources.keys()==success.keys() and len(success)==10000,'complete case index')
    content=json.loads((root/'camera_audit.json').read_bytes())
    checks=content['probes'];entries=content['exceptions']
    check(len(rows)==len(entries) and set(rows)=={(r['case'],r['episode']) for r in entries},'guarded starts')
    expected={v['probe']for v in entries}|{v['document']['original_probe']for v in entries if 'original_probe'in v['document']}
    expected.update(v['document']['second_job']['original_probe']for v in entries if 'second_job'in v['document'])
    check(expected==set(checks),'missing or unused probe')
    def hashed(x):return bool(re.fullmatch(r'[0-9a-f]{64}',x))
    pairs=set();failures=Counter();prior_native=defaultdict(list)
    for event in content['retries']:
        key=event['case'],event['episode']
        check(all_sources[key]['manifest']==event['manifest']and hashed(event['proof']),'retry deployment')
        check(event['kind']in ('process','camera') and type(event['guard'])is bool,'retry class')
        check(not event['guard']or key in rows,'unknown guard')
        failures[key]+=1
        if not event['guard'] and event['kind']=='camera':prior_native[key].append(event['proof'])
    for ref,t in checks.items():
        check(ref==hashlib.sha256(json.dumps(t,sort_keys=True,separators=(',',':')).encode()).hexdigest(),'probe digest')
        a=t['native'];b=t['guard'];ok=t['ok'];pair=b['guard']
        check(a['manifest']==b['manifest']==ok['manifest']and a['guard'] is None and pair==ok['shader'],'probe manifests')
        check(len(pair)==len(set(pair))==2 and all(re.fullmatch(r'[0-9a-f]{16}',j) for j in pair),'shader signatures')
        pairs.add(tuple(pair))
        test=a['tests']
        check(test==b['tests'] and ok['matches']==len(test)==4,'probe mismatch')
        check(ok['tests']==hashlib.sha256(json.dumps(test,sort_keys=True).encode()).hexdigest(),'sample digest')
        check({(v['task'],v['cfg'])for v in test}=={(t,c)for t in ['open_microwave','stack_blocks_two']for c in ['demo_clean','demo_randomized']},'probe scope')
        check(all(hashed(v[n])for v in test for n in ('images','joints','poses','proposals','rng')),'probe fields')
    for r in entries:
        v=rows[r['case'],r['episode']];proof=r['document']
        check(checks[r['probe']]['ok']['manifest']==v['manifest'],'episode probe deployment')
        key=(r['case'],r['episode'])
        extra=proof.get('second_job')
        if extra:
            check(key==(66,42) and proof['source']=='parent'and proof.get('camera_failure')=='native and guarded camera stalls','wrong isolated transfer')
            check(extra['camera_failure']=='isolated repeated camera stalls' and extra['steps']==[74,74] and proof['steps']==[0,0,74,74],'guarded checkpoints')
            check(extra['retained']==0 and extra['continuation']==1 and len(extra['proofs'])==2 and all(map(hashed,extra['proofs'])),'repeat receipts')
            check(len(set(extra['proofs']+proof['proofs']))==6,'six recorded camera interruptions')
            check(all(hashed(extra[n]) for n in ('manifest','trace_sha','log_sha','error_sha','prefix_sha')),'second slot hashes')
            check(len(set([extra['manifest'],v['manifest'],proof['manifest']]))==3,'separate deployments')
            check(checks[extra['original_probe']]['ok']['manifest']==extra['manifest'],'second slot manifest')
            check(checks[extra['original_probe']]['ok']['shader']==checks[proof['original_probe']]['ok']['shader']==['565c8989a8e28716','19f4f8cdd31ce35f'],'original shader signatures')
            check(checks[r['probe']]['ok']['shader']==['6552d4f1f36f98a5','19f4f8cdd31ce35f'],'secondary path signature')
            failures[key]+=2
        else:
            check(checks[r['probe']]['ok']['shader']==['565c8989a8e28716','19f4f8cdd31ce35f'],'unapproved shader outside isolated start')
        if proof['source']=='parent':
            repeated=proof.get('camera_failure')=='native and guarded camera stalls'
            failures[key]+=4 if repeated else 2
            if 'camera_failure'in proof:
                check((repeated or proof['camera_failure']=='vk::Device::waitIdle: ErrorDeviceLost') and hashed(proof['trace_sha']),'camera stack')
                check(len(proof['proofs'])==(4 if repeated else 2) and all(map(hashed,proof['proofs'])),'interrupted child proofs')
            if repeated:
                z=proof['steps']
                check(len(z)==4 and z[0]==z[1] and z[2]==z[3] and all(type(n) is int and n>=0 for n in z),'interrupted camera steps')
                check(proof['original_probe'] in checks and checks[proof['original_probe']]['ok']['manifest']==proof['manifest'],'parent probe')
                if not extra:check(checks[proof['original_probe']]['ok']['shader']==checks[r['probe']]['ok']['shader'],'renderer changed on continuation')
                check(len(set(proof['proofs']))==4,'distinct camera evidence')
            else:check('original_probe' not in proof,'unrecognized prior shader comparison')
            check(v['mode']=='continuation' and hashed(proof['manifest']) and proof['manifest']!=v['manifest'],'parent')
            check(all(hashed(proof[t]) for t in ['error_sha','prefix_sha','log_sha'])and proof['retained']>=0 and proof['continuation']>=1,'parent receipts')
        else:
            check(proof['source']=='current' and len(proof['failures'])>=2 and all(map(hashed,proof['failures'])),'native attempts')
            check(prior_native[key]==proof['failures'],'guard and retry evidence differ')
    check(set(rows)<=failures.keys(),'guard missing failure')
    check({k for k,v in prior_native.items()if len(v)>=2}<=set(rows),'unguarded after two camera failures')
    stable=sum(v for k,v in success.items() if k not in failures)
    retries=dict(affected=len(failures),failures_before_completion=sum(failures.values()),
                 native_after_retry=len(failures)-len(rows),all_retry_sensitivity_pct=[stable/100,(stable+len(failures))/100])
    result={'starts':len(entries),'distinct_probe_records':len(checks),'shader_signatures':[list(p)for p in sorted(pairs)],'retry_analysis':retries}
    if any('second_job'in r['document'] for r in entries):
        rejected=content.get('rejected_preflight')
        check(rejected is not None and hashlib.sha256(json.dumps(rejected,sort_keys=True,separators=(',',':')).encode()).hexdigest()=='5beb796456791f6b71aa567110f082e2863c12d442dbd7499ea16f5c67b5d414','omitted or modified failed preflight')
        check(rejected['rows']==0 and rejected['pin'] not in {x['manifest'] for x in all_sources.values()},'failed preflight measured an outcome')
        check(rejected['guard']['guard']==['c7bcf46be9c67ccb','19f4f8cdd31ce35f']and all(x['images']!=y['images']and x['proposals']!=y['proposals']for x,y in zip(rejected['native']['tests'],rejected['guard']['tests'])),'unexpected preflight')
        check(all(ev['native']['tests']==rejected['native']['tests']for ev in checks.values()),'different native off-stream inputs')
        result['rejected_preflight']={'mismatches':4,'scored_starts':0}
        v=success[66,42];other=sum(success.values())-v
        result['camera_path_exception']=dict(case=66,episode=42,successful=v,sensitivity_pct=[other/100,(other+1)/100])
    return result


VOTE_FIELDS='case,episode,step,event,vote_1,vote_2,requests,action,command,recovery_steps,reason,closed,width,empty_history'.split(',')
def audit_decisions(root,k):
    """Decode the two different label orders independently. Reconcile all final decisions to episodes."""
    import math
    def load(f):
        with (root/f).open(newline='',encoding='utf8')as stream:
            reader=csv.DictReader(stream)
            if f=='decisions.csv':check(reader.fieldnames==VOTE_FIELDS,'decision header')
            return list(reader)
    data=load('episodes.csv')
    def identity(row):return int(row['case']),int(row['episode'])
    keys={identity(v):v for v in data}
    check(len(keys)==len(data),'decisions episode index')
    orders={'lp':(('keep','cue','recover'),('recover','keep','cue')),
            'rt':(('keep','backtrack','cue'),('cue','keep','backtrack')),
            'rc':(('keep','retry'),('retry','keep'))}[k]
    tags={'rc':{'cycle','still','repeat','pinch'},'rt':{'arrest','repeated'},'lp':{'arrest','empty','repeated_contact'}}[k]
    votes=Counter();events=Counter();meanings=Counter();actions=Counter();decisions=defaultdict(list)
    backoff={'rt':74,'rc':96,'lp':45}[k]
    def meaning(option,order):
        if option=='invalid':return option
        check(option in list('ABC'[:len(order)]),'unknown judgment')
        return order['ABC'.index(option)]
    calls=0;explicit=0;prompts=0
    for row in load('decisions.csv'):
        check(len(row)==len(VOTE_FIELDS) and set(row)==set(VOTE_FIELDS),'decision fields')
        key=identity(row)
        check(key in keys,'orphan decision')
        previous=decisions[key];episode=keys[key]
        for name in ('step','requests','recovery_steps','command','closed','empty_history'):row[name]=int(row[name])
        step=row['step'];w=row['width']=float(row['width'])
        check(math.isfinite(w) and row['closed']in (0,1) and row['command']in (0,1),'gripper or cue')
        check(step>=(previous[-1]['step'] if previous else 0)+backoff and step<int(episode['steps']),'decision timing')
        check(not previous or previous[-1]['action']in ('preserve','continue'),'questions after intervention')
        a,b=row['vote_1'],row['vote_2']
        first,second=[meaning(c,o)for c,o in zip((a,b),orders)]
        decision='invalid'if 'invalid'in (first,second)else first if first==second else 'disagree'
        explicit+=int(decision in ('retry','backtrack','recover','cue'))
        cmd=row['command'];action=row['action'];recover=row['recovery_steps']
        check(row['event']in tags and 0<=recover<=int(episode['steps'])-step,'trigger or motion')
        check(not recover or action in ('recover','backtrack','retry'),'unexpected recovery')
        if k=='rc':
            check(row['requests']==2 and cmd==0 and not(row['closed'] and w>.012),'RoboCasa query')
            reason='visual_miss' if decision=='retry' else 'visual_veto' if decision=='keep' else 'abstain'
            def empty(v):
                return v['event']in ('still','pinch') and v['closed'] and v['width']<.006 and v['vote_1']==v['vote_2']in ('A','B')
            if reason=='abstain'and previous and empty(row) and row['empty_history']>=6 and empty(previous[-1]) and step-previous[-1]['step']==96 and previous[-1]['reason']=='abstain':
                reason='persistent_empty'
            check(row['reason']==reason,'empty-grasp rule')
            expected='retry' if reason in ('persistent_empty','visual_miss')else 'continue'
        else:
            candidate=decision in ('cue','backtrack','recover')
            check(row['requests']==2+candidate and not row['reason'] and (not cmd or candidate),'command request')
            expected='preserve'
            if decision=='cue'and cmd:expected='cue'
            if decision=='recover':expected='recover'
            if decision=='backtrack':
                check(not recover or w>.8,'closed-gripper rollback')
                if recover:expected='backtrack'
                elif cmd:expected='cue'
        check(action==expected,'decision vs replies')
        votes[a+'/'+b]+=1;events[row['event']]+=1;meanings[decision]+=1;actions[action]+=1
        prompts+=int(cmd);calls+=row['requests'];previous.append(row)
    for key,r in keys.items():
        ds=decisions[key]
        check(len(ds)==int(r['queries'])<=3,'query count')
        check(sum(v['action'] not in ('continue','preserve') for v in ds)==int(r['acted']),'intervention count')
    def tab(rows):
        return dict(episodes=len(rows),failed=sum(int(r['success'])==0 for r in rows),
                    asked=sum(int(r['queries'])>0 for r in rows),
                    asked_failed=sum(int(r['queries'])>0 and int(r['success'])==0 for r in rows),
                    acted=sum(int(r['acted']) for r in rows),acted_success=sum(int(r['acted'])*int(r['success']) for r in rows))
    return dict(episode_table=tab(data),by_group={s:tab(g)for s,g in split(data,'group').items()},
        pairs=dict(votes),consensus=dict(meanings),decisions=dict(actions),events=dict(events),requests=calls,
        checks=sum(votes.values()),explicit=explicit,valid_commands=prompts)


ROOT=Path(__file__).resolve().parent
BENCH={'lp':'LIBERO-PRO','rc':'RoboCasa365','rt':'RoboTwin'}
EXTRA={'lp':{'task_files.csv'},'rc':set(),'rt':{'episode_sources.csv','expert_candidates.csv','camera_audit.json'}}
for needed in EXTRA.values():needed.add('decisions.csv')
def filename(k):
    return 'Interject-'+BENCH[k]+'-evaluation.zip'
def sha(blob):
    return hashlib.sha256(blob).hexdigest()
def verify_list(lines,entries):
    found={}
    for line in lines.splitlines():
        h,f=line.split('  ')
        check(f in entries and f not in found,'unexpected or duplicate name '+f)
        found[f]=h
    check(found=={f:sha(data) for f,data in entries.items()},'checksum or file list mismatch')
def read_pack(zfile,k):
    table='Interject-'+BENCH[k]+'-reproduction.tar.gz'
    wanted={'METHOD.md','README.md','episodes.csv','counts.json','recount.py','SHA256SUMS',table}|EXTRA[k]
    with zipfile.ZipFile(zfile) as z:
        check(sorted(z.namelist())==sorted(wanted),'archive layout')
        check(sum(x.file_size for x in z.infolist())<50_000_000,'archive size')
        items={f:z.read(f) for f in wanted}
    verify_list(items.pop('SHA256SUMS').decode(),items)
    check(sha(items[table]) in items['METHOD.md'].decode(),'adapter checksum')
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        for f in ('episodes.csv',*EXTRA[k]):
            (p/f).write_bytes(items[f])
        counts=tally(p/'episodes.csv',k)
        if k=='rt':
            counts['expert']=compare_seeds(p)
            counts['render']=camera_summary(p)
            counts['camera_checks']=validate_probes(p)
        counts['decisions']=audit_decisions(p,k)
        check(counts==json.loads(items['counts.json']),'recomputed counts '+k)
    detail=collections.defaultdict(list)
    for row in csv.DictReader(io.StringIO(items['episodes.csv'].decode())):
        detail[int(row['case'])].append(row)
    return counts,detail
def records(k,groups):
    out=[]
    for ix,rs in sorted(groups.items()):
        head=rs[0];n=len(rs)
        ok=sum(int(r['success']) for r in rs)
        asked=sum(int(r['queries'])>0 for r in rs)
        acted=sum(int(r['acted']) for r in rs)
        after=sum(int(r['acted'])*int(r['success'])for r in rs)
        line=dict(benchmark=BENCH[k],case=ix,group=head['group'],task=head['task'],episodes=n,successes=ok,
                  success_pct=round(100*ok/n,6),queried_episodes=asked,interventions=acted,success_with_intervention=after,
                  paired_base_successes='',paired_difference_pp='')
        if k=='rc':
            base=sum(int(r['base_success'])for r in rs)
            line.update(paired_base_successes=base,paired_difference_pp=round(100*(ok-base)/n,6))
        out.append(line)
    return out
def collect(folder):
    totals={};tasks=[]
    for k in BENCH:
        counts,g=read_pack(folder/filename(k),k)
        parts=records(k,g);a=counts['all']
        for field,ref in [('episodes','n'),('successes','succeeded'),('queried_episodes','asked'),('interventions','acted')]:
            check(sum(row[field]for row in parts)==a[ref],k+' '+field)
        check(abs(sum(row['success_pct'] for row in parts)/len(parts)-a['pct'])<1e-7,'equal-group mean')
        totals[k]=counts;tasks+=parts
    check(len(tasks)==350 and sum(r['episodes'] for r in tasks)==22500,'overall coverage')
    check(sum(r['episodes'] for r in tasks if r['paired_base_successes']!='')==2500,'control coverage')
    return totals,tasks
def csv_bytes(tasks):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=tasks[0].keys(),lineterminator='\n')
    w.writeheader();w.writerows(tasks)
    return f.getvalue().encode()
def verify(root):
    expected={'verify.py','robotwin.csv','tasks.csv'}|{filename(k)for k in BENCH}
    verify_list((root/'SHA256SUMS').read_text(encoding='utf-8'),{f:(root/f).read_bytes()for f in expected})
    out,detail=collect(root)
    check(csv_bytes(detail)==(root/'tasks.csv').read_bytes(),'task table')
    for k,name in BENCH.items():
        a=out[k]['all']
        print(f"{name:14} {a['succeeded']:5}/{a['n']:<5} {a['pct']:6.2f}%   queried {a['asked']:5}   intervened {a['acted']:5}")
    print('Verified 350 conditions, 22500 candidate episodes and 2500 paired controls.')
def verify_release(root):
    """Verify the source trees and the per-task RoboTwin export without running the policies."""
    import tarfile
    for k,folder in [('lp','libero_pro'),('rc','robocasa365'),('rt','robotwin')]:
        code=root.parent/folder
        with zipfile.ZipFile(root/filename(k)) as pack:
            block=pack.read('Interject-'+BENCH[k]+'-reproduction.tar.gz')
        with tarfile.open(fileobj=io.BytesIO(block),mode='r:gz') as archive:
            seen=set()
            for entry in archive:
                name=Path(entry.name)
                check(entry.isfile() and not name.is_absolute() and len(name.parts)>1 and
                      name.parts[0]=='interject-'+k and '..' not in name.parts, 'invalid source archive member')
                rel=Path(*name.parts[1:])
                check(rel not in seen and (code/rel).is_file(), 'missing or duplicate file '+str(rel))
                check(archive.extractfile(entry).read()==(code/rel).read_bytes(), 'source differs '+str(rel))
                seen.add(rel)
            check(Path('SHA256SUMS') in seen, 'missing source manifest')
    rows=list(csv.DictReader((root/'tasks.csv').open()))
    per_task={}
    for row in rows:
        if row['benchmark']=='RoboTwin':
            per_task.setdefault(row['task'],{})[row['group']]=float(row['success_pct'])
    exported=list(csv.DictReader((root/'robotwin.csv').open()))
    check(len(exported)==len(set(r['task'] for r in exported))==len(per_task)==50,'task names')
    for row in exported:
        t=per_task[row['task']]
        a,b=t['demo_clean'],t['demo_randomized']
        check([a,b,(a+b)/2]==[float(row[c]) for c in ('clean','randomized','mean_pct')],row['task'])
    print('Verified all archived source files and 50 RoboTwin clean/randomized pairs.')

if __name__=='__main__':
    verify(ROOT)
    verify_release(ROOT)

