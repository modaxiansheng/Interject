from pathlib import Path as P
import hashlib,shutil
Q=P.cwd();U=Q.parent;V=U/'ij_vision29'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert Q.name=='ij_repeat29' and sha(V/'SHA256SUMS')=='c5232eb5bee6f420d0ca332e73fc2448b00dbb7f1ca4e6cb9acf927b4983cd88'
for f in ('worker.py','vision.py','hist.json','pair.py'):assert sha(P(f))==sha(V/f)
for f in [V/'table.json',V/'task.json',*V.glob('jobs*.csv')]:shutil.copy(f,Q/f.name)
assert len(list(Q.glob('jobs*.csv')))==6
for k in ('logs','submit','runs'):(Q/k).mkdir(exist_ok=True)
check=[V/'SHA256SUMS',U.parent/'c_env.sh',*sorted((U/'vpg_cl_c1224').glob('*.py')),*[f for f in Q.iterdir() if f.is_file() and f.name!='SHA256SUMS']]
P('SHA256SUMS').write_text(''.join(sha(f)+'  '+str(f)+'\n' for f in sorted(set(check))))
