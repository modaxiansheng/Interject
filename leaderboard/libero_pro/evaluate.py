"""Portable loader for an isolated one-GPU worker and the published policy environment."""
from pathlib import Path as P
import argparse,os,sys,subprocess as sp,hashlib,signal,json,time,fcntl,socket
from prepare import audit,sha,L
from verify_qwen import verify
def run(a):
    cfg,cases=audit();d=a.work.resolve();manifest=sha(L/'SHA256SUMS')
    assert (d/'READY').read_text().strip()==manifest
    def require(name):return str(P(os.environ[name]).resolve())
    o=dict(os.environ)
    if 'CUDA_VISIBLE_DEVICES'in o and o['CUDA_VISIBLE_DEVICES']not in ('0',):raise RuntimeError('Run in an isolated, one-device container using ordinal 0.')
    lines=sp.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    assert len(lines)==1,'One visible physical accelerator per process group is required.'
    sim=os.pathsep.join(str(d/k)for k in ('overlay','compat','usable'))
    st=d/'states';st.mkdir(exist_ok=True)
    o.update(SIM_PATH=sim,AS=str(d),SIM_SOURCE=str(d),LIBERO_CONFIG_PATH=str(d/'config'),
             ROOT=str(L),INIT=str(st),PIN=manifest,RPENT_ROOT=require('RPENT_ROOT'),RUN=str(st),
             MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',PYTHONNOUSERSITE='1',PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_DEVICE_ORDER='PCI_BUS_ID',BASE_PATH=o.get('PYTHONPATH',''))
    if a.stage=='states':
        with (st/'generate.lock').open('a')as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            sp.run([sys.executable,'-u',str(L/'generator.py')],cwd=d,env={**o,'PYTHONPATH':sim+os.pathsep+o['BASE_PATH']},check=True)
        return
    rows=json.load(open(st/'states.json'))
    assert len(rows)==200
    for i,r in enumerate(rows):
        assert r['manifest']==manifest and r['idx']==i and r['shape'][0]==50 and r['bddl_sha']==cases[i]['digest']
        assert r['id']==cases[i]['group']+'/'+cases[i]['task'] and sha(st/'states'/(r['id']+'.pruned_init'))==r['sha256']
    import csv
    with (L/'lp_stimulus_provenance.csv').open() as f:
        refs=list(csv.DictReader(f))
    assert len(refs)==200 and all(int(s['index'])==i and s['source_bddl_sha256']==cases[i]['digest'] for i,s in enumerate(refs))
    differences=[i for i,(s,r) in enumerate(zip(refs,rows)) if s['init_sha256']!=r['sha256']]
    if differences:
        raise RuntimeError(f"Initial-state files differ from the scored run at indices {differences}. Preserve the files and inspect the state generation environment.")
    ck=P(require('PI05_CHECKPOINT_PATH'));o['PI05_CHECKPOINT_PATH']=str(ck)
    assert sha(ck/'physical-intelligence/libero/norm_stats.json')=='b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84'
    assert sha(ck/'model.safetensors')==cfg['weights']==(ck/'model.safetensors.sha256').read_text().split()[0]
    # Preserve environment entry point paths. Resolving a venv's Python symlink would discard its installed packages.
    sup=os.path.abspath(os.environ['PY_SUP'])
    judge=P(require('SUP_MODEL'));verify(judge,json.load(open(L/'qwen_meta.json')))
    with socket.socket()as s:s.bind(('127.0.0.1',47861))
    for j in ([a.slot]if a.slot is not None else range(len(cfg['items']))):
        assert 0<=j<len(cfg['items'])
        dst=d/'ranks'/str(j);dst.mkdir(exist_ok=True,parents=True)
        with (dst/'slot.lock').open('a')as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if (dst/'FINISHED').exists():
                assert (dst/'FINISHED').read_text().strip()==manifest
                continue
            ev={**o,'RUN':str(dst),'SLOT':str(j)}
            log=dst/('judge_%d.log'%time.time_ns())
            with log.open('wb')as output:
                q=sp.Popen([sup,'-u',str(L/'vision.py'),'--model',str(judge),'--port','47861'],cwd=d,
                     env={**ev,'PYTHONPATH':os.environ.get('SUP_OVERLAY','')},stdout=output,stderr=sp.STDOUT)
                try:
                    t=time.monotonic()
                    while 'SERVING' not in log.read_text(errors='replace'):
                        assert time.monotonic()-t<600 and q.poll()is None,log
                        time.sleep(2)
                    sp.run([sys.executable,'-u',str(L/'serve.py')],cwd=d,env=ev,check=True)
                    assert (dst/'interject/FINISHED').is_file()
                    (dst/'FINISHED').write_text(manifest+'\n')
                finally:
                    if q.poll()is None:q.terminate()
                    try:q.wait(timeout=20)
                    except sp.TimeoutExpired:q.kill();q.wait()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['states','policy']);ap.add_argument('--work',type=P,default=L/'work');ap.add_argument('--slot',type=int)
    run(ap.parse_args())
