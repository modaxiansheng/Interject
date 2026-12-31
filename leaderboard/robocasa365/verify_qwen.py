"""Match Hugging Face public model artifacts by byte count and published checksums."""
import sys,json,hashlib
from pathlib import Path as P
def verify(path,manifest):
 d=P(path)
 hits=[];problems=[]
 for x in manifest['siblings']:
    k=x['rfilename']
    if '/'in k or k.startswith('.')or k in ('README.md','LICENSE'):continue
    f=d/k
    if not f.exists():problems.append([k,'absent']);continue
    sz=f.stat().st_size
    if x.get('lfs'):
        h=hashlib.sha256();known=x['lfs']['sha256']
    else:
        h=hashlib.sha1(f'blob {sz}\0'.encode());known=x['blobId']
    with f.open('rb')as g:
        for b in iter(lambda:g.read(2**20),b''):h.update(b)
    if h.hexdigest()==known and sz==x['size']:hits.append(k)
    else:problems.append([k,'diff',h.hexdigest(),sz])
 print('Qwen',manifest['sha'],len(hits),'verified files',problems)
 assert not problems and len(hits)>=10
if __name__=='__main__':
 if len(sys.argv) not in (2,3):raise SystemExit("Usage: python verify_qwen.py MODEL_DIR [MANIFEST]")
 source=P(sys.argv[2]) if len(sys.argv)==3 else P(__file__).with_name('qwen_meta.json')
 verify(sys.argv[1],json.loads(source.read_text()))
