import time,subprocess as sp,os,json,sys,concurrent.futures as cf,threading
from pathlib import Path as P
Q=P(os.environ['Q']);root=P(os.environ['RUN']);exe=P(os.environ['PY_RT'])
recipe=json.load(open(Q/'plan.json'));slot=int(os.environ['SLOT']);items=recipe['items'][slot]
def worker(k):
    log=dst/f'worker_{k}.log'
    for attempt in range(2):
        if (Q/'STOP').exists():return 8
        with log.open('a') as f:
            p=sp.run([str(exe),'-u',str(P(__file__).resolve().parent/'rollouts.py'),arm,str(k)],stdout=f,stderr=sp.STDOUT,env=dict(os.environ,RUN=str(dst.parent)))
        if not p.returncode:return 0
        err=dst/f'worker_{k}.error'
        with err.open('a')as f:
            f.write(time.strftime('%FT%T')+f' attempt {attempt+1} rc {p.returncode}\n')
            with log.open('rb') as g:
                g.seek(max(0,log.stat().st_size-3000));f.write(g.read().decode(errors='replace'))
        if p.returncode==8:break
    return p.returncode
schedule=[(a,len(items),root) for a in recipe['arms']]
if recipe.get('timing_replay'):
    assert recipe['stage']=='smoke' and recipe['arms']==['interject','plain']
    assert len(items)==6 and recipe['timing_replay']==3
    schedule.append(('plain',3,root/'timing_only'))
for arm,width,base in schedule:
    dst=base/arm;dst.mkdir(exist_ok=True,parents=True)
    if (dst/'FINISHED').exists():continue
    t=time.monotonic()
    print('ARM BEGIN',arm,width,round(time.time(),1),flush=True)
    with cf.ThreadPoolExecutor(width)as pool:
        vals=list(pool.map(worker,[k for k in range(len(items))if items[k]]))
    elapsed=time.monotonic()-t
    print('ARM RETURN',arm,vals,round(elapsed,1),flush=True)
    if any(vals):sys.exit(2)
    ids=set();steps=0;calls=0;rollout=0.;inference=0.;inputs={}
    for f in dst.glob('out_*.jsonl'):
        for l in f.open():
            r=json.loads(l);key=r['index'],r['init_state']
            assert key not in ids and r['manifest']==os.environ['PIN'] and r['policy']==arm
            ids.add(key)
            if recipe.get('timing_replay'):
                steps+=r['steps'];calls+=r['n_calls'];rollout+=r['rollout_s'];inference+=r['policy_s']
                inputs[str(key)]=(r['env_seed'],r['instruction'])
    assert ids=={tuple(x)for b in items for x in b}
    if recipe.get('timing_replay'):
        import hashlib
        digest=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
        sample=dict(arm=arm,width=width,count=len(ids),steps=steps,calls=calls,rollout=round(rollout,2),
                    service=round(inference,2),elapsed=round(elapsed,2),throughput=round(steps/elapsed,3),
                    input_sha=digest,pin=os.environ['PIN'],retried=any(dst.glob('worker_*.error')))
        (dst/'timing.json').write_text(json.dumps(sample)+'\n')
        print('TIMING',json.dumps(sample),flush=True)
        if base!=root:
            for a in recipe['arms']:
                assert json.loads((root/a/'timing.json').read_text())['input_sha']==digest
    (dst/'FINISHED').touch()
