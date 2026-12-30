"""Run the offline numerical checks. Requires Python >=3.9, NumPy and SciPy."""
import hashlib,pathlib,json,subprocess,sys,numbers,math,os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
p=pathlib.Path(__file__).resolve().parent
if not __debug__: raise SystemExit('Run without -O to enable the integrity tests.')
for l in (p/'SHA256SUMS').read_text().splitlines():
    h,name=l.split('  ',1)
    assert hashlib.sha256((p/name).read_bytes()).hexdigest()==h,name
manifest=json.loads((p/'analyses.json').read_text())
def compare(a,b,tol):
    if isinstance(a,dict):
        assert type(b) is dict and set(a)==set(b)
        return sum(compare(a[k],b[k],tol) for k in a)
    if isinstance(a,list):
        assert type(b) is list and len(a)==len(b)
        return sum(compare(u,v,tol) for u,v in zip(a,b))
    if isinstance(a,numbers.Real):
        assert isinstance(b,numbers.Real) and math.isfinite(a) and math.isfinite(b)
        assert abs(a-b)<=tol,(a,b)
        return 1
    assert a==b
    return 0
for name,checks in manifest.items():
    subprocess.run([sys.executable,'-I',str(p/'control'/(name+'.py'))],check=True)
    for stem,atol in checks.items():
        f=p/'evidence'
        n=compare(json.loads((f/(stem+'_expected.json')).read_text()),json.loads((f/(stem+'_results.json')).read_text()),atol)
        print(stem,n,'verified numerical entries',flush=True)

subprocess.run([sys.executable,'-I',str(p/'control'/'headlines.py')],check=True)
