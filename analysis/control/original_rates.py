"""Reproduce the original full-action bootstrap tables on LIBERO-PRO and RoboCasa365."""
from pathlib import Path
import numpy as np,random,json
def replicate(raw,perms):
    ans={}
    for b in ('LP','RC'):
        order=perms[b];n=len(order)
        assert sorted(order)==list(range(n)) and n=={'LP':40,'RC':73}[b]
        def weights(seed):
            g=random.Random(seed)
            return np.array([[1]*n]+[np.bincount(g.choices(order,k=n),minlength=n).tolist() for i in range(2000)])
        a,h=weights(0),weights(1)
        def limits(x,end=1950,places=1):
            assert np.isfinite(x).all()
            z=np.sort(x[1:])
            return [float(f'{100*t:.{places}f}') for t in (x[0],z[50],z[end])]
        ans[b]={}
        for arm,values in raw[b].items():
            v=np.asarray(values)
            assert v.shape==(n,9)
            def gc(w):
                _,total,failure,_,g,c,*_= (w@v).T
                assert (failure>0).all() and (total>failure).all()
                return g/failure,c/(total-failure)
            gain,cost=gc(a)
            g,c=gc(h)
            q=np.where(g<=0,1.,np.where(c<=0,0.,c/np.maximum(1e-15,g+c)))
            ans[b][arm]=dict(gain=limits(gain),effect_on_likely_success=limits(-cost),precision=limits(q,1949,0))
    return ans
if __name__=='__main__':
    p=Path(__file__).resolve().parents[1]/'evidence'
    z=replicate(json.loads((p/'reuse_agg.json').read_text()),json.loads((p/'original_rates_bins.json').read_text()))
    (p/'original_rates_results.json').write_text(json.dumps(z,indent=2,allow_nan=False))
