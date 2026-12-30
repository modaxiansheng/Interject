"""Task influence for complete retry comparisons. Ranges describe deletion, not uncertainty."""
from pathlib import Path
import json
from fractions import Fraction as F

def totals(matrix):
    a=[];b=[];n=[]
    for row in matrix:
        assert len(row)==8 and all(isinstance(m,int) and m>=0 for m in row)
        n.append(sum(row))
        a.append(sum(row[i] for i in (2,3,6,7)))
        b.append(sum(row[i] for i in (1,3,5,7)))
    assert len(a)>1 and len(set(n))==1 and n[0]>0
    return a,b,n[0]

def sensitivity(diff,n):
    k=len(diff)
    effect=F(100*sum(diff),k*n)
    partials=[F(100*(sum(diff)-v),(k-1)*n) for v in diff]
    assert sum(partials)==k*effect
    counts=[sum(v>0 for v in diff),diff.count(0),sum(v<0 for v in diff)]
    assert sum(counts)==k
    return dict(tasks=counts,points=float(effect),omit_one=[float(min(partials)),float(max(partials))])

def run(b,matrices):
    arm={'LP':'stall_retry','RC':'stall_retry_any','RT':'stall'}[b]
    old,plain,n=totals(matrices['historical_to_fresh'])
    x,stall,m=totals(matrices['fresh_to_'+arm])
    y,stall2,k=totals(matrices['historical_to_'+arm])
    assert m==k==n and plain==x and old==y and stall==stall2
    def cmp(ref,arm):
        assert len(ref)==len(arm)
        return sensitivity([t-c for t,c in zip(arm,ref)],n)
    z={'stall_minus_fresh':cmp(plain,stall),
       'stall_minus_historical':cmp(old,stall),
       'fresh_minus_historical':cmp(old,plain)}
    p,h,g=[r['points'] for r in z.values()]
    assert abs(p+g-h)<1e-9
    if b=='LP':
        ref,fixed,q=totals(matrices['fresh_to_fixed_retry'])
        assert q==n and ref==plain
        z.update(stall_minus_fixed=cmp(fixed,stall),fixed_minus_fresh=cmp(plain,fixed))
    return z

if __name__=='__main__':
    e=Path(__file__).resolve().parents[1]/'evidence'
    for f in sorted(e.glob('paired_*_bins.json')):
        b=f.stem.split('_')[1]
        out=run(b,json.loads(f.read_text()))
        (e/('influence_'+b+'_results.json')).write_text(json.dumps(out,indent=2,allow_nan=False))
