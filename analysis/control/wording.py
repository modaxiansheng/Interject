"""Uniform wording and subgoal controls, computed on the same first decision as choice.py."""
from pathlib import Path
import json,numpy as np
def compare(data):
    ans={}
    for k,v in data.items():
        n=len(set(t for t,w,z in v))
        a=np.zeros((n,6))
        for t,w,z in v:
            a[t,0]+=w
            if not z:continue
            codes,val,pick=z
            phr=[y for c,y in zip(codes,val) if c==2]
            sub=[y for c,y in zip(codes,val) if c==3]
            assert len(phr)==2 and len(sub) in (1,2)
            a[t,1:]+=w*np.array([np.mean([val[j] for j in pick[::3]]),*phr,np.mean(phr),np.mean(sub)])
        ids=np.random.default_rng(0).integers(n,size=(5000,n))
        r=np.vstack([a.sum(0),a[ids].sum(1)])
        assert np.all(r[:,0]>0)
        ratio,first,second,phr,sub=(100*r[:,1:]/r[:,:1]).T
        assert np.allclose((first+second)*.5,phr)
        def ci(x):return [float(x[0]),*map(float,np.quantile(x[1:],[.025,.975]))]
        ans[k]={name:ci(x) for name,x in [('ratio',ratio),('first',first),('second',second),('rephrase',phr),('subgoal',sub),('ratio_minus_rephrase',ratio-phr),('ratio_minus_subgoal',ratio-sub)]}
    return ans
if __name__=='__main__':
    p=Path(__file__).resolve().parents[1]/'evidence'
    z=compare(json.loads((p/'choice_bins.json').read_text()))
    (p/'wording_results.json').write_text(json.dumps(z,indent=1,allow_nan=False))
