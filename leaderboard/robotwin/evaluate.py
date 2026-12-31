"""Run expert checks, pin a complete start table, then run the policy using separate environments."""
import argparse,hashlib,os,sys,json,collections,tempfile,subprocess as sp,concurrent.futures as cf,fcntl,time,socket
from pathlib import Path as P
from prepare import sources,L,sha,check_files,check_rt
from verify_qwen import verify
def validate_one(work,i,sig):
    path=work/'validity'/f'{i:03d}.jsonl';meta=json.load(open(path.with_suffix('.ok')))
    task,cfg=json.load(open(work/'units.json'))[i]
    assert (task,cfg)==(meta['task'],meta['config'])and meta['n']==100 and meta['manifest']==sig
    assert sha(path)==meta['sha256']
    v=[]
    lines=path.read_text().splitlines()
    assert len(lines)==meta['candidates']
    for n,l in enumerate(lines):
        r=json.loads(l)
        assert [r['task'],r['config']]==[task,cfg] and r['seed']==100000+n
        assert r['manifest']==sig and r['index']==len(v)<100 and r['ok']==(r['status']=='valid')
        if r['ok']:v.append((r['seed'],r['instruction']))
    assert len(v)==100
    return meta['sha256'],v
def make_plan(work,s,proof,slots):
    assert 1<=slots<=10
    units=json.load(open(work/'units.json'))
    assert set(proof)=={str(i)for i in range(100)}
    def cap(i):return s['caps'][units[i][0]]
    bins=[[]for i in range(slots*s['workers'])];cost=[0]*len(bins)
    for i in sorted(range(100),key=lambda i:(-cap(i),i)):
        for a in range(0,100,5):
            j=min(range(len(bins)),key=lambda k:(cost[k],len(bins[k]),k))
            bins[j].extend([[i,a+k]for k in range(5)]);cost[j]+=5*cap(i)
    assert sorted(tuple(z)for b in bins for z in b)==[(i,t)for i in range(100)for t in range(100)]
    fixed=sha(L/'SHA256SUMS')
    return dict(stage='rank',arms=['interject'],items=[bins[k::slots]for k in range(slots)],expert_manifest=fixed,
                weights=s['models']['ck']['evo']['files']['mp_rank_00_model_states.pt'],caps=s['caps'],ledgers=proof)
def certify(work,s,slots):
    proof={str(i):validate_one(work,i,sha(L/'SHA256SUMS'))[0] for i in range(100)}
    plan=make_plan(work,s,proof,slots)
    out=work/'plan.json'
    if out.is_file():
        assert json.load(out.open())==plan,'Existing plan differs. Preserve that run.'
    else:
        with out.open('x')as f:json.dump(plan,f,separators=(',',':'),sort_keys=True)
    print('100 complete eligibility ledgers. Policy slots',slots)
def setup(rt,work,slot):
    o=dict(os.environ)
    o.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONHASHSEED='0',TOKENIZERS_PARALLELISM='false',TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',
             Q=str(work),PIN=sha(L/'SHA256SUMS'),SLOT=str(slot),RT_ROOT=str(rt),PYTHONUNBUFFERED='1',
             PYTHONPATH=os.pathsep.join(map(str,(rt/'scripts',rt,L))),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    assert len(sp.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines())==1
    for key in ['PY_RT','PY_EVO','PY_SUP']:
        if key in o:o[key]=os.path.abspath(o[key])
    return o
def admission(rt,work,slot,o):
    assert slot in [0,1]
    assignment=json.load(open(work/'assignment.json'))[slot]
    dest=work/'validity';dest.mkdir(exist_ok=True)
    def unit(i):
        with (dest/f'{i:03d}.log').open('a')as f:
            if not (dest/f'{i:03d}.ok').exists():
                sp.run([o['PY_RT'],'-u',str(L/'valid.py'),str(i)],cwd=rt,env=o,stdout=f,stderr=sp.STDOUT,check=True)
            validate_one(work,i,o['PIN'])
    with cf.ThreadPoolExecutor(3)as workers:list(workers.map(unit,assignment))
    print('Verified',len(assignment),'complete ledgers in slot',slot)
def policy(rt,work,slot,o):
    assert 0<=slot<len(json.load(open(work/'plan.json'))['items'])
    pin=sha(work/'plan.json')
    y=work/'runs'/str(slot);y.mkdir(exist_ok=True,parents=True)
    if (y/'FINISHED').exists():
        assert (y/'FINISHED').read_text().strip()==pin;return
    if (y/'identity').exists():assert (y/'identity').read_text()==pin
    else:(y/'identity').write_text(pin)
    ck=P(o['SUP_MODEL']).resolve();verify(ck,json.load(open(L/'qwen_meta.json')))
    with socket.socket()as t:t.bind(('127.0.0.1',47861))
    with tempfile.TemporaryDirectory(prefix='rt-')as local:
        o.update(L=local,RUN_LABEL='portable-'+str(time.time_ns()),RUN=str(y),PIN=pin,EVO_SOCK=str(P(local)/'evo.sock'))
        servers=[]
        try:
            for exe,script,extra,token in [(o['PY_EVO'],'policy_server.py',[],'EVO READY'),(o['PY_SUP'],'vision.py',['--model',str(ck),'--port','47861'],'SERVING')]:
                e={**o,'PYTHONPATH':str(L) if script=='policy_server.py'else o.get('SUP_OVERLAY','')}
                f=y/(script+'.log')
                with f.open('wb')as log:
                    servers.append((sp.Popen([exe,'-u',str(L/script),*extra],cwd=local,env=e,stdout=log,stderr=sp.STDOUT),f,token))
            t0=time.monotonic()
            while not all(t in f.read_text(errors='replace')for p,f,t in servers):
                assert time.monotonic()-t0<900 and all(p.poll()is None for p,_,_ in servers)
                time.sleep(2)
            sp.run([sys.executable,'-I','-u',str(L/('drive.py'if os.getenv('RT_NATIVE_ONLY')=='1'else 'render_drive.py'))],env=o,cwd=rt,check=True)
            assert (y/'interject/FINISHED').exists()
            (y/'FINISHED').write_text(pin+'\n')
        finally:
            for p,_,_ in servers:
                if p.poll()is None:p.terminate()
            for p,_,_ in servers:
                try:p.wait(timeout=20)
                except sp.TimeoutExpired:p.kill();p.wait()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['admit','seal','policy'])
    parser.add_argument('--work',type=P,default=L/'work');parser.add_argument('--rt',type=P)
    parser.add_argument('--slot',type=int,default=0);parser.add_argument('--slots',type=int,default=1)
    a=parser.parse_args();s=sources();w=a.work.resolve();check_files(w)
    if a.stage=='seal':certify(w,s,a.slots)
    else:
        r=a.rt.resolve();check_rt(r,s)
        with (w/f'{a.stage}-{a.slot}.lock').open('a')as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            (admission if a.stage=='admit'else policy)(r,w,a.slot,setup(r,w,a.slot))
