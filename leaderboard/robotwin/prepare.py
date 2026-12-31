"""Pin the simulator, policy sources and a user-local model store."""
from pathlib import Path as P
import sys,os,hashlib,json,argparse,subprocess as sp,tempfile,shutil,urllib.request
L=P(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def sources():
    if not __debug__:raise RuntimeError('Assertions must be enabled.')
    for row in (L/'SHA256SUMS').read_text().splitlines():
        digest,name=row.split('  ',1);p=L/name
        assert p.resolve().parent==L and sha(p)==digest,name
    s=json.load(open(L/'source_pins.json'));layout=json.load(open(L/'layout.json'))
    assert sha(L/'controller.py')==s['controller_sha'] and len(layout)==632
    units=json.load(open(L/'units.json'));bins=json.load(open(L/'assignment.json'))
    assert sorted(sum(bins,[]))==list(range(100))and len(units)==100
    assert {tuple(k) for k in units}=={(t,c)for t in s['caps']for c in ('demo_clean','demo_randomized')}
    print('Verified all 100 task–configuration assignments and 632 parameter shapes.')
    return s
def check_rt(rt,spec):
    assert sp.check_output(['git','-C',str(rt),'rev-parse','HEAD'],text=True).strip()==spec['revision']
    for f,h in spec['benchmark'].items():assert sha(rt/f)==h,f
def check_files(work):
    for name in ['layout.json','pypi_ext.json','units.json','assignment.json']:
        assert sha(work/name)==sha(L/name),name
    assert sha(work/'network.json')==json.load(open(L/'source_pins.json'))['network_sha']
    assert (work/'READY').read_text().strip()==sha(L/'SHA256SUMS')
def assemble(out,a,s):
    sp.run([sys.executable,str(L/'adapter.py'),str(out),str(a.xpl.resolve()),str(a.evo.resolve())],check=True)
    assert sha(out/'network.json')==s['network_sha']
    for name in ['layout.json','pypi_ext.json','units.json','assignment.json']:shutil.copyfile(L/name,out/name)
def download(a,s):
    from huggingface_hub import hf_hub_download
    work=a.work.resolve();store=work/'assets'
    work.mkdir(exist_ok=True,parents=True)
    assert not (work/'validity').exists() and not (work/'runs').exists(),'Use a fresh directory.'
    assemble(work,a,s)
    for group,c in s['models']['ck'].items():
        d=store/'sources'/group;d.mkdir(exist_ok=True,parents=True)
        for name,h in c['files'].items():
            p=d/name;assert p.parent==d
            if not p.exists():
                hf_hub_download(repo_id=c['provider'],revision=c['revision'],filename=name,local_dir=d)
            assert sha(p)==h, name
    for w in json.load(open(L/'pypi_ext.json')):
        assert w['url'].startswith('https://files.pythonhosted.org/')
        p=store/'extras'/w['file'];p.parent.mkdir(exist_ok=True,parents=True)
        if not p.exists():
            with urllib.request.urlopen(w['url'],timeout=180)as r,p.open('xb')as f:shutil.copyfileobj(r,f)
        assert sha(p)==w['sha']
    (work/'READY').write_text(sha(L/'SHA256SUMS')+'\n')
    check_files(work)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ['xpl','evo','rt']:ap.add_argument('--'+name,type=P)
    ap.add_argument('--work',type=P,default=L/'work');ap.add_argument('--download',action='store_true')
    a=ap.parse_args();spec=sources()
    if a.rt:check_rt(a.rt.resolve(),spec)
    if a.download:
        assert a.xpl and a.evo and a.rt
        download(a,spec)
    elif a.xpl and a.evo:
        with tempfile.TemporaryDirectory()as tmp:assemble(P(tmp),a,spec)
