"""Paired changes with a task-level Student interval on balanced evaluations.
The low bit of the stored outcome index is the outcome with the evaluated arm.
The middle bit is the reference outcome. The high bit marks an intervention."""
import json, numpy as np
from pathlib import Path
from scipy.stats import t
def changes(matrix):
    m=np.asarray(matrix)
    assert m.ndim==2 and m.shape[1]==8 and m.dtype.kind in 'iu' and (m>=0).all()
    totals=m.sum(1)
    assert len(set(totals))==1 and min(totals)>0
    n=len(m)
    def block(b):
        x=b.sum(0)
        return dict(N=int(x.sum()),base=int(x[2]+x[3]),arm=int(x[1]+x[3]),gained=int(x[1]),lost=int(x[2]),net=int(x[1]-x[2]))
    b=m[:,:4]+m[:,4:]
    v=100*(b[:,1]-b[:,2])/totals
    h=t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n)
    all_=block(b);a=block(m[:,:4]);c=block(m[:,4:])
    assert all(x==a[k]+c[k] for k,x in all_.items())
    assert abs(v.mean()-100*all_['net']/all_['N'])<1.e-10
    return dict(tasks=n,all=all_,changed_policy=c,unchanged_policy=a,effect_pp=[float(x) for x in [v.mean(),v.mean()-h,v.mean()+h]])
def compare_rules(b, matrices):
    # Public data contain only executed arms. A missing Qwen arm here is an
    # identity policy, checked against pooled calibration before export.
    ref=np.array(matrices['historical_to_fresh'],dtype=int)
    fixed={'LP':'stall_retry','RT':'stall','RC':'stall_retry_any'}[b]
    assert 'fresh_to_'+fixed in matrices
    rows=ref.sum(axis=1)
    assert len(set(rows))==1 and all(rows>0)
    total=lambda z: np.asarray(z,dtype=int)[:,:4]+np.asarray(z,dtype=int)[:,4:]
    def margins(z):
        a=total(z)
        return a[:,2]+a[:,3],a[:,1]+a[:,3]
    old,plain=margins(ref)
    assert (ref[:,4:]==0).all()
    scores={}
    for name,m in matrices.items():
        if not name.startswith('fresh_to_'):continue
        v=np.asarray(m)
        arm=name[len('fresh_to_'):]
        p=matrices['historical_to_'+arm]
        assert np.array_equal(v.sum(axis=1),rows) and np.array_equal(np.array(p).sum(axis=1),rows)
        assert np.array_equal(margins(v)[0],plain)
        assert np.array_equal(margins(p)[0],old)
        assert np.array_equal(margins(v)[1],margins(p)[1])
        assert np.array_equal(v[:,4:].sum(axis=1),np.array(p)[:,4:].sum(axis=1))
        scores[arm]=margins(v)[1]
    if b=='LP':assert 'fixed_retry' in scores
    if b!='RT':assert not set(scores)&{'sup','base_logp'}
    def pair(a,b):
        n=len(plain)
        x=scores.get(a,plain)-scores.get(b,plain)
        e=100*x/rows
        half=t.ppf(.975,n-1)*e.std(ddof=1)/np.sqrt(n)
        assert abs(e.mean()-100*sum(x)/sum(rows))<1e-9
        return dict(delta=int(x.sum()),pp=[float(e.mean()),float(e.mean()-half),float(e.mean()+half)],
                    counts=[int(np.sum(x>0)),int(np.sum(x==0)),int(np.sum(x<0))])
    z={'same_as_plain':[name for name in ['sup','base_logp'] if name not in scores],
       'trained_minus_stall':pair('sup',fixed),'base_minus_stall':pair('base_logp',fixed),
       'trained_minus_base':pair('sup','base_logp')}
    if b=='LP':z['stall_minus_fixed']=pair(fixed,'fixed_retry')
    return z

def summarize(b,data):
    out={k:changes(v) for k,v in data.items()}
    out['comparisons']=compare_rules(b,data)
    return out

if __name__=='__main__':
    e=Path(__file__).resolve().parents[1]/'evidence'
    for f in e.glob('paired_*_bins.json'):
        out=summarize(f.stem.split('_')[1],json.loads(f.read_text()))
        f.with_name(f.name.replace('bins','results')).write_text(json.dumps(out,indent=1))
