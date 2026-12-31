"""Bounded local supervisor for one allocated evaluation slot. No scheduler access.
Use the published compatibility shader only on a specific twice-stalled observation.
"""
from pathlib import Path as P
import concurrent.futures as cf,hashlib,json,os,re,signal,subprocess as sp,sys,threading,time
if not __debug__:raise RuntimeError('Assertions required')
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def records(p):
    if p.exists():
        for text in p.open():
            assert text.endswith('\n')
            yield json.loads(text)
def append(p,doc):
    with p.open('a')as f:
        f.write(json.dumps(doc,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
def tail(log,start=0):
    with log.open('rb')as f:
        f.seek(max(start,log.stat().st_size-32768))
        return f.read().decode('utf8','replace')
def in_camera(dump):
    return bool(re.search(r'camera\.py", line [0-9]+,? in update_picture',dump)and
                re.search(r'rollouts\.py", line [0-9]+,? in obs\b',dump)and
                re.search(r'_base_task\.py", line [0-9]+,? in get_obs',dump))

def retry_mode(case,events,current_job):
    """After four or six confirmed acquisition failures, permit exactly this open item."""
    failed=[e for e in events if e['failed']==case]
    armored=[e for e in failed if e['guard']]
    if len(armored)<2:return False
    if case!=[66,42]:raise RuntimeError('Guard stopped. Preserve the logs and investigate.')
    assert len([e for e in failed if not e['guard']and e['kind']=='camera'])>=2
    assert all(e['kind']=='camera' and e['rc']==-15 and e['begin']==e['end'] and re.fullmatch('[a-f0-9]{64}',e['proof'])for e in armored)
    assert len({e['proof'] for e in armored})==len(armored)
    assert all(e['shader']==['565c8989a8e28716','19f4f8cdd31ce35f'] for e in armored[:4])
    mode=os.environ.get('RT_RETRY_042','')
    if mode=='fresh' and len(armored) in (2,3):
        assert all(e['job']!=current_job for e in armored[:2])
        if len(armored)==3:assert armored[-1]['job']==current_job
        return False
    if mode=='secondary' and len(armored) in (4,5):
        assert len({e['job']for e in armored[:4]})>=2 and all(e['job']!=current_job for e in armored[:4])
        if len(armored)==5:
            assert armored[-1]['job']==current_job+'-secondary' and armored[-1]['shader']==['6552d4f1f36f98a5','19f4f8cdd31ce35f']
        return True
    raise RuntimeError('Repeated camera stall on 66/42. Check the two stack traces in the log for each attempted frame and see README.md.')

def same_capture(a,b,secondary=False):
    assert a['manifest']==b['manifest']==pin and a['guard'] is None
    assert len(b['guard'])==2 and b['guard'][0]==read(P(__file__).resolve().parent/('secondary_probe.json' if secondary else 'probe.json'))['shader']
    assert b['guard'][0]!=b['guard'][1]
    assert {(v['task'],v['cfg'])for v in a['tests']}=={(t,c)for t in ['open_microwave','stack_blocks_two']for c in ['demo_clean','demo_randomized']}
    assert len(a['tests'])==4 and a['tests']==b['tests'],'Non-identical observations or actions'
    return dict(manifest=pin,shader=b['guard'],matches=4,tests=sha(json.dumps(a['tests'],sort_keys=True).encode()))
def stopped():
    return (Q/'STOP').exists() or (Q/'validity/STOP').exists()
def ensure_probe(secondary=False):
    label=job+("-secondary" if secondary else "")
    with probe_lock:
        marker=R/('probe_ok_'+label+'.json')
        if marker.exists():return read(marker)
        if probe_failed.is_set():raise RuntimeError('Rendering identity check failed')
        probe_failed.set()
        traces=[]
        for side in ('native','guard'):
            assert not stopped()
            with (R/('probe_'+label+'.log')).open('a') as log:
                sp.run([exe,'-u',str(P(__file__).resolve().parent/('secondary_probe.py'if secondary else 'render_probe.py')),'interject','0',side],env={**os.environ,'RUN_LABEL':label},stdout=log,stderr=sp.STDOUT,timeout=800,check=True)
            traces.append(read(R/('probe_'+side+'_'+label+'.json')))
        match=same_capture(*traces,secondary=secondary)
        marker.write_text(json.dumps(match,sort_keys=True)+'\n')
        print('RENDER CHECK OK',match,flush=True)
        return match
def monitor(child,log,offset):
    # Query only this child, after its traceback handler explicitly announced readiness.
    # The original 1,250 second watchdog remains the backstop for other failure modes.
    ready=False
    while child.poll() is None:
        try:child.wait(timeout=4);break
        except sp.TimeoutExpired:pass
        if not ready:
            with log.open('rb')as f:f.seek(offset);ready=b'STACK_READY\n'in f.read(8192)
        if not ready or time.time()-log.stat().st_mtime<210:continue
        mark=log.stat().st_size
        child.send_signal(signal.SIGUSR1)
        try:child.wait(timeout=20);break
        except sp.TimeoutExpired:pass
        dump=tail(log,mark)
        if not in_camera(dump) or 'step:' in dump or 'END rank|' in dump:continue
        mark2=log.stat().st_size
        child.send_signal(signal.SIGUSR1)
        try:child.wait(timeout=4);break
        except sp.TimeoutExpired:pass
        second=tail(log,mark2)
        if in_camera(second) and 'step:' not in second and 'END rank|' not in second:
            child.terminate()
            try:child.wait(timeout=20)
            except sp.TimeoutExpired:child.kill();child.wait()
            return 'camera',sha((dump+second).encode())
    if child.returncode==0:return 'ok',None
    raw=tail(log,offset);dump=raw.rsplit('Timeout (',1)
    if len(dump)==2 and in_camera(dump[1]):return 'camera',sha(dump[1].encode())
    stack=raw.rsplit('Traceback (most recent call last):',1)
    if len(stack)==2 and in_camera(stack[1]) and (
            'RuntimeError: vk::Queue::submit: ErrorDeviceLost'in stack[1] or
            (child.returncode==-6 and 'camera.take_picture()'in stack[1] and
             'RuntimeError: vk::Device::waitIdle: ErrorDeviceLost'in stack[1])):
        return 'camera',sha(stack[1].encode())
    return 'process',sha(raw.encode())
def keys(k):
    path=D/f'out_{k}.jsonl';keys=[]
    for r in records(path):
        assert r['manifest']==pin and r['phase']=='rank'and r['policy']=='interject' and r['program_error']is None
        keys.append([r['index'],r['init_state']])
    assert keys==items[k][:len(keys)]
    return keys
def worker(k):
    trace=D/f'trace_{k}.jsonl';log=D/f'worker_{k}.log'
    count=len(keys(k));events=list(records(trace))
    assert count==(events[-1]['end']if events else 0),'unexpected existing rows'
    current=None;timeouts=other=guard_errors=0
    while count<len(items[k]):
        if stopped():raise RuntimeError('stop requested')
        case=items[k][count]
        if current!=case:
            current=case;timeouts=2 if case in prior else 0;other=guard_errors=0
            for z in events:
                if z['end']==count and z['kind']!='ok':
                    if z['guard']:guard_errors+=1
                    elif z['kind']=='camera':timeouts+=1
                    else:other+=1
        use=bool(timeouts>=2)
        secondary=retry_mode(case,events,job)
        label=job+('-secondary'if secondary else '')
        if other>=2:raise RuntimeError(('Unresolved technical error',k,case))
        assert not secondary or use
        shader=ensure_probe(secondary)['shader'] if use else None
        args=[exe,'-u',str(P(__file__).resolve().parent/('secondary_one.py'if secondary else 'render_one.py')),'interject',str(k)]
        if use:args+=list(map(str,case))
        with log.open('ab',buffering=0)as file:
            offset=log.stat().st_size
            child=sp.Popen(args,env={**os.environ,"RUN_LABEL":label},stdout=file,stderr=sp.STDOUT)
            try:kind,proof=monitor(child,log,offset)
            finally:
                if child.poll() is None:child.terminate();child.wait()
        after=len(keys(k));assert after>=count
        if use:assert after<=count+1
        if kind=='ok':assert after==(count+1 if use else len(items[k]))
        broken=items[k][after] if after<len(items[k])and kind!='ok' else None
        event=dict(manifest=pin,job=label,worker=k,guard=use,shader=shader,begin=count,end=after,
                   kind=kind,failed=broken,proof=proof,rc=child.returncode,when=round(time.time()))
        append(trace,event);events.append(event)
        if kind!='ok':
            append(D/f'worker_{k}.error',event)
            if after==len(items[k]):raise RuntimeError('inspect exit after final complete row')
        count=after
        current=None
    print('COMPLETE worker',k,count,flush=True)
def main():
    global Q,R,D,pin,job,items,exe,prior,probe_lock,probe_failed
    Q=P(os.environ['Q']);R=P(os.environ['RUN']);D=R/'interject'
    pin=os.environ['PIN'];job=os.environ['RUN_LABEL'];slot=int(os.environ['SLOT'])
    exe=os.environ['PY_RT']
    assert sha((Q/'plan.json').read_bytes())==pin
    plan=read(Q/'plan.json');assert plan['stage']=='rank' and plan['arms']==['interject']
    items=plan['items'][slot]
    assert len(items)<=6 and len({tuple(r)for w in items for r in w})==sum(map(len,items))
    prior=plan.get('guarded_only_after_timeout',[])
    D.mkdir(exist_ok=True,parents=True)
    probe_lock=threading.Lock();probe_failed=threading.Event()
    os.environ['RT_WORK']=os.environ['L']
    if prior:ensure_probe()
    if (D/'FINISHED').exists():return
    print('BEGIN original policy, camera-specific recovery enabled',flush=True)
    with cf.ThreadPoolExecutor(max_workers=len(items)) as pool:
        list(pool.map(worker,range(len(items))))
    assert all(keys(k)==item for k,item in enumerate(items))
    (D/'FINISHED').touch()
if __name__=='__main__':main()

