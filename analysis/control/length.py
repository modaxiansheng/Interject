"""Effect of ranking by average response log score. The EOS token is included."""
from pathlib import Path
import numpy as np, json

def run(base,data):
    out={}
    assert set(data)==set(base)
    for k,v in data.items():
        x=base[k]
        assert len(x)==len(v)
        n=len(set(r[0] for r in x));a=np.zeros((n,7));lens=[[] for i in range(4)]
        changed=np.zeros(3);den=0.
        for (t,w,item),obs in zip(x,v):
            assert bool(item)==bool(obs)
            a[t,0]+=w
            if not obs:continue
            typ,dy,old=item
            num,new=obs
            assert len(num)==len(typ)==len(dy) and len(old)==len(new)
            assert min(new)>=0 and max(new)<len(num) and min(num)>0
            for r,val in zip(typ,num):
                assert type(val) is int
                lens[r].append(val)
            old=np.reshape(old,(-1,3));new=np.reshape(new,(-1,3))
            a[t,1:]+=w*np.asarray(dy)[np.column_stack([old,new])].mean(0)
            changed+=w*(old!=new).mean(0);den+=w
        rng=np.random.default_rng(0)
        draws=rng.integers(n,size=(5000,n))
        total=np.vstack([a.sum(0),a[draws].sum(1)])
        assert min(total[:,0])>0
        r,b,m,R,B,M=(100*total[:,1:]/total[:,:1]).T
        def ci(t):return [float(t[0]),*map(float,np.quantile(t[1:],[.025,.975]))]
        out[k]=dict(median_tokens=list(map(lambda v:float(np.median(v)),lens)),changed=changed.tolist(),reached=den,
          effects={q:ci(y) for q,y in [('ratio',r),('base',b),('adapted',m),('ratio_per_token',R),('base_per_token',B),('adapted_per_token',M),
                                            ('na_minus_nb',M-B),('nr_minus_nb',R-B),('ratio_minus_nb',r-B),('nb_minus_base',B-b)]})
    return out
if __name__=='__main__':
    p=Path(__file__).resolve().parents[1]/'evidence'
    read=lambda s:json.loads((p/(s+'_bins.json')).read_text())
    (p/'length_results.json').write_text(json.dumps(run(read('choice'),read('length')),indent=1,allow_nan=False))
