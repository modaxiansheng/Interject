"""Single-device launcher for the two frozen arms. Use an isolated worker with one visible accelerator."""
import argparse,csv,os,time,sys,subprocess as sp,signal,socket,collections,json,fcntl
from pathlib import Path as P
from audit import ROOT,verified,upstream,models,sha
def vec_jobs(root,arm):
    specs=sorted(root.glob('jobs_*.csv'))
    assert len(specs)==(4 if arm=='plain'else 3)
    return specs
def expected(jobs):
    a=list(csv.DictReader(jobs.open()))
    z=[a[i::30] for i in range(30)]
    return z,sorted(range(30),key=lambda j:-sum(int(r['horizon'])for r in z[j]))
def audit_shard(file,shard,manifest,arm,complete=False):
    want={x['id']:x for x in shard}
    seen=set()
    if file.is_file():
        for line in file.open():
            if not line.endswith('}\n'):raise RuntimeError(f'Incomplete write in {file}. Preserve the file for review.')
            r=json.loads(line);uid=r['id']
            assert uid not in seen and uid in want and all(r[k]==v for k,v in want[uid].items())
            assert r['manifest']==manifest and r['phase']=='official' and r['policy']==arm and r['program_error']is None
            assert type(r['success'])is bool and 0<r['steps']<=int(r['horizon']) and r['n_calls']>0
            assert r['attention']=='sdpa'
            from camera import camera_check
            camera_check(r)
            seen.add(uid)
    if complete:assert seen==set(want)
    return len(want)-len(seen)
def run(a):
    if not __debug__:raise RuntimeError('Python assertions must be enabled.')
    meta=verified();repo=a.upstream.resolve();upstream(repo,meta)
    rc=repo/'robocasa365';tp=repo/'third_party'
    xr=P(os.getenv('SUP_RC_XR_MODEL',repo/'checkpoints/Xiaomi-Robotics-1-RoboCasa365')).resolve()
    judge=P(os.getenv('SUP_MODEL',repo/'checkpoints/Qwen3.5-4B')).resolve()
    paths={'sim':str(os.getenv('PY_ROBOCASA',repo/'envs/robocasa/bin/python')),
           'xr':str(os.getenv('PY_XR',repo/'envs/xiaomi_robotics_1/bin/python')),
           'sup':str(os.getenv('PY_SUP',repo/'envs/qwen/bin/python'))}
    tag='rc_rank' if a.arm=='interject' else 'rc_base'
    package=ROOT/tag;files=vec_jobs(package,a.arm);manifest=sha(package/'SHA256SUMS')
    selected=range(len(files)) if a.slot is None else [a.slot]
    assert all(0<=j<len(files)for j in selected)
    if a.dry_run or a.prepare:
        for j in selected:
            shards,order=expected(files[j]);print('Dry-run',tag,'slot',j,'shards',len(order),'starts',sum(map(len,shards)))
        if not a.prepare:return
    if not all(P(p).is_file() for p in paths.values()):raise RuntimeError('Missing environment. See README.md.')
    for sub,commit in [('Xiaomi-Robotics-1','0dd7aef8dc87296246aae812a1f59ccb708e5546'),('robocasa','7bfc60c9d26c02506d4265cbe0e86b35e6e25d42'),('robosuite','5ce6643f3092639d08f7b0f90ed1c6a84f50552c')]:
        assert sp.check_output(['git','-C',str(tp/sub),'rev-parse','HEAD'],text=True).strip()==commit,sub
    models(repo,xr,judge)
    worker_paths=os.pathsep.join(map(str,(rc,tp/'Xiaomi-Robotics-1/eval_robocasa365',tp/'Xiaomi-Robotics-1/deploy')))
    if a.prepare:
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1'}
        env.pop('PYTHONPATH',None)
        sp.run([paths['xr'],'-c','import torch, transformers'],env=env,check=True)
        sp.run([paths['sup'],'-c','from transformers import AutoProcessor,AutoModelForImageTextToText; import torch, scipy, PIL'],env=env,check=True)
        sp.run([paths['sim'],'-c','import entry, numpy, robocasa, robosuite, gymnasium, rfx_common; assert hasattr(entry,"EvalClient")'],env={**env,'PYTHONPATH':worker_paths},check=True)
        print('Runtime imports, revisions, both sets of weights and start assignments verified.')
        return
    os.umask(0o077)
    base=a.out.resolve();base.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ)
    env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None)
    env.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',TOKENIZERS_PARALLELISM='false',
        SUP_RC_XR_MODEL=str(xr),SUP_RC_XR_ATTN='sdpa',SUP_RC_XR_WEIGHTS_SHA='50f1f699bc85d993',RCV_ARM=a.arm,
        PIN=manifest,RFX_RETRY='5',CLUSTERX_JOB_NAME='portable-'+tag)
    if sp.check_output([paths['xr'],'-c','import torch;print(torch.cuda.device_count())'],env=env,text=True).strip()!='1':
        raise RuntimeError('Use an isolated one-device environment.')
    for port in (15881,15882,47861):
        with socket.socket()as s:s.bind(('127.0.0.1',port))
    sp.run([paths['xr'],str(rc/'collect/warm_xr_code.py'),str(xr)],env=env,check=True)
    procs={};servers=[];workers={}
    def child(cmd,log,extras):
        with log.open('wb') as f:
            p=sp.Popen([str(c)for c in cmd],cwd=base,env={**env,**extras},stdout=f,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True)
        procs[p]=log;return p
    def guard():
        for p in servers:
            if p.poll()is not None:raise RuntimeError(f'Service stopped. Inspect {procs[p]}')
    def stop(sig,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    try:
        for i in range(2):
            servers.append(child([paths['xr'],'-u',rc/'collect/xr_server.py','--model',xr,'--port',15881+i],base/f'xr_{a.arm}_{a.slot}_{i}.log',{}))
        if a.arm=='interject':
            servers.append(child([paths['sup'],'-u',package/'vision.py','--model',judge,'--port',47861],base/f'judge_{a.slot}.log',{'OMP_NUM_THREADS':'4'}))
        t=time.monotonic()
        while not all('SERVING' in procs[p].read_text(errors='replace')for p in servers):
            guard()
            if time.monotonic()-t>900:raise RuntimeError('Model initialization exceeded 900 seconds.')
            time.sleep(2)
        for j in selected:
            prefix=base/tag/str(j);prefix.mkdir(parents=True,exist_ok=True)
            with (prefix/'run.lock').open('a')as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                shards,order=expected(files[j]);jobs=files[j]
                output=lambda k:prefix/f'out_{k:04d}.jsonl'
                remaining=collections.deque(k for k in order if audit_shard(output(k),shards[k],manifest,a.arm))
                pythonpath=worker_paths
                while remaining or workers:
                    guard()
                    for i in range(6):
                        if i in workers:
                            p,k=workers[i]
                            if p.poll()is None:continue
                            if p.returncode:raise RuntimeError(f'Inspect {procs[p]}. Do not replace the start.')
                            audit_shard(output(k),shards[k],manifest,a.arm,True)
                            del workers[i];del procs[p]
                        if not remaining:continue
                        k=remaining.popleft()
                        args=[paths['sim'],'-u',package/'run_fix.py','--jobs',jobs,'--out',output(k),'--table','official',
                            '--shard',f'{k}/30','--policy','plain','--img',prefix,'--audit',0,'--xr-port',15881+i%2]
                        log=prefix/f'worker_{k}_{time.time_ns()}.log'
                        workers[i]=(child(args,log,{'SLOT':str(j),'PYTHONPATH':pythonpath}),k)
                    if workers:time.sleep(1)
                for k in order:audit_shard(output(k),shards[k],manifest,a.arm,True)
                (prefix/'FINISHED').write_text(manifest+'\n')
                print('Verified slot',j,'arm',a.arm,flush=True)
    finally:
        for p in procs:
            if p.poll()is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for p in procs:
            try:p.wait(timeout=12)
            except sp.TimeoutExpired:
                if p.poll()is None:
                    try:os.killpg(p.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                p.wait()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--upstream',required=True,type=P)
    parser.add_argument('--out',type=P,default=ROOT/'runs')
    parser.add_argument('--arm',choices=['plain','interject'],default='interject')
    parser.add_argument('--slot',type=int)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--prepare',action='store_true')
    run(parser.parse_args())
