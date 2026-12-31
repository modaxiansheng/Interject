"""Check the published checkout and reproduce the exact BDDL bytes before constructing states."""
from pathlib import Path as P
import json,hashlib,sys,shutil,os,subprocess as sp,argparse,tempfile,urllib.request,csv
from scene_fix import apply
L=P(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def audit():
    if not __debug__:raise RuntimeError('Enable assertions.')
    for line in (L/'SHA256SUMS').read_text().splitlines():
        sig,k=line.split('  ',1);p=L/k
        assert p.resolve().parent==L and sha(p)==sig,k
    a=json.load(open(L/'conditions.json'));plan=json.load(open(L/'plan.json'))
    assert len(a)==len({(x['group'],x['task'])for x in a})==200
    assert plan['arms']==['interject']and plan['stage']=='rank'and plan['amendment_bddl']==a[117]['digest']
    assert sorted(tuple(x)for part in plan['items']for u in part for x in u)==[(i,t)for i in range(200)for t in range(50)]
    print('Matched full input index and immutable assignment of 10,000 starts.')
    return plan,a
def gitsha(path):
    size=path.stat().st_size;h=hashlib.sha1(f'blob {size}\0'.encode())
    with path.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def conditions(src,work):
    plan,known=audit()
    work.mkdir(exist_ok=True,parents=True)
    ref=work/'upstream'
    if not ref.exists():ref.symlink_to(src,target_is_directory=True)
    assert ref.resolve()==src.resolve()
    sp.run([sys.executable,str(L/'make_stimuli.py'),str(work)],check=True)
    rows=apply(work/'generated',True)
    for i,v in enumerate(known):
        x=rows[i];assert all(x[k]==a for k,a in v.items()),(i,v)
        assert sha(work/'generated'/v['group']/(v['task']+'.bddl'))==v['digest']
    print('All 200 generated BDDL digests match the evaluation. Collision fix applies only to cell 117.')
def setup(src,work,check_only):
    spec=json.load(open(L/'upstream.json'))
    assert sp.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()==spec['commit']
    for k,h in spec['files'].items():
        if check_only and k not in ('evaluation_config.yaml','perturbation.py') and not k.startswith(('libero/libero/bddl_files/','libero_ood/')):continue
        if check_only and not (src/k).exists() and k.startswith('libero/libero/bddl_files/'):continue
        assert gitsha(src/k)==h,k
    if check_only:
        with tempfile.TemporaryDirectory()as tmp:conditions(src,P(tmp))
        return
    assert not (work/'states').exists()and not (work/'ranks').exists(),'Preserve previous run. Select an empty work directory.'
    work.mkdir(exist_ok=True,parents=True)
    conditions(src,work)
    mod=work/'overlay/libero';mod.mkdir(exist_ok=True,parents=True)
    (mod/'__init__.py').touch()
    for k in spec['files']:
        if k.startswith('libero/libero/')and not k.startswith('libero/libero/assets/')and k.endswith(('.json','.yaml','.py')):
            p=work/'overlay'/k;p.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(src/k,p)
    shutil.copyfile(src/'notebooks/generate_init_states.py',work/'overlay/generate_init_states.py')
    root=mod/'libero';a=root/'assets';ref=src/'libero/libero/assets'
    if not a.exists():a.symlink_to(ref,target_is_directory=True)
    assert a.resolve()==ref.resolve()
    cfg=work/'config';cfg.mkdir(exist_ok=True)
    (cfg/'config.yaml').write_text(json.dumps(dict(assets=str(a),benchmark_root=str(root),bddl_files=str(work/'generated'),init_states=str(work/'init'),datasets=str(work/'datasets'))))
    for info in spec['packages']:
        assert info['url'].startswith('https://files.pythonhosted.org/')
        p=work/info['filename']
        if not p.exists():
            with urllib.request.urlopen(info['url'],timeout=180)as r,p.open('xb')as f:shutil.copyfileobj(r,f)
        assert sha(p)==info['sha256']
        target=work/('usable' if p.name.startswith('robosuite-') else 'compat')
        sp.run([sys.executable,'-m','pip','install','--index-url','https://pypi.org/simple','--no-deps','--target',str(target),str(p)],check=True)
    (work/'READY').write_text(sha(L/'SHA256SUMS')+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkout',type=P);parser.add_argument('--work',type=P,default=L/'work')
    parser.add_argument('--conditions-only',action='store_true')
    a=parser.parse_args()
    if a.checkout:setup(a.checkout.resolve(),a.work.resolve(),a.conditions_only)
    else:audit()
