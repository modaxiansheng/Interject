"""Dependency-free verification of the runnable policy code and all evaluation starts."""
import argparse,collections,csv,hashlib,json,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def verified():
    for root in [ROOT,ROOT/'rc_base',ROOT/'rc_rank']:
        for s in (root/'SHA256SUMS').read_text().splitlines():
            h,n=s.split('  ',1);p=(root/n).resolve()
            assert root in p.parents and p.is_file()and sha(p)==h,n
    all_rows=[]
    for kind,slots in [('rc_base',4),('rc_rank',3)]:
        rows=[r for i in range(slots)for r in csv.DictReader((ROOT/kind/f'jobs_{i}.csv').open())]
        assert len(rows)==len({r['id']for r in rows})==2500
        assert {int(r['ep_seed'])for r in rows}==set(range(7,2507)) and all(r['split']=='pretrain'and int(r['build_seed'])==7 for r in rows)
        assert collections.Counter(r['category']for r in rows)=={'atomic_seen':900,'composite_seen':800,'composite_unseen':800}
        assert len({r['task']for r in rows})==50 and set(collections.Counter(r['task']for r in rows).values())=={50}
        assert all(0<=int(r['ep_seed'])-50*int(r['task_index'])-7<50 for r in rows)
        all_rows.append(sorted(rows,key=lambda r:r['id']))
    assert all_rows[0]==all_rows[1]
    print('Both arms use the same 50 tasks and 2,500 distinct reset seeds. Code and tables match the local manifest.')
    return json.loads((ROOT/'sources.json').read_text())
def upstream(path,meta):
    head=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
    assert head==meta['upstream'],(head,meta['upstream'])
    for f,h in meta['dependencies'].items():
        assert sha(path/f)==h,f
    print('Pinned public simulator support files verified.')
def models(path,xr,qwen):
    from verify_qwen import verify
    verify(qwen,json.loads((ROOT/'qwen_meta.json').read_text()))
    files=(path/'robocasa365/setup/public_files.tsv').read_text().splitlines()
    pairs=[s.split('\t')[1:]for s in files if s.startswith('weight\t')]
    assert len(pairs)==19
    for n,h in pairs:assert sha(xr/n)==h,n
    print('Pinned policy files verified.')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--upstream',type=Path)
    args=ap.parse_args();m=verified()
    if args.upstream:upstream(args.upstream,m)
