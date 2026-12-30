import hashlib
from pathlib import Path as P
Q=P.cwd()
S=Q.parent/'ij_seed29'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(S/'SHA256SUMS')=='81e6e03693f65ef60ef69bbcad0c0cb3348141953c4ac5e9b4b49364030dae45'
s=(S/'node.sh').read_text()
before='for k in $(seq 0 $((NS - 1))); do for a in $ARMS;'
assert s.count(before)==1
after='for k in $(seq 0 $((NS - 1))); do if [ $((k%4)) -ne "$EXTRA_SHARD_GROUP" ]; then continue; fi; for a in $ARMS;'
(Q/'node.sh').write_text(s.replace(before,after))
assert (Q/'node.sh').read_text().replace(after,before)==(S/'node.sh').read_text()
for k in ('logs','submit','runs'):(Q/k).mkdir(exist_ok=True)
check=[S/'SHA256SUMS',S/'node.sh',S/'finish.py',S/'jobs_known.csv',*[p for p in Q.iterdir() if p.is_file()and p.name!='SHA256SUMS']]
(Q/'SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p)+'\n' for p in sorted(set(check))))
