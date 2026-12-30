"""Force the first decision and compare existing signed and raw scores on the same outcomes."""
import numpy as np, json
from collections import defaultdict
from pathlib import Path

def panel(v,k,B=5000):
    nt={'LP':32,'RT':40,'RC':74}[k[:2]]
    assert set(x[0] for x in v)==set(range(nt))
    g=defaultdict(lambda:np.zeros((nt,9)))
    m=np.zeros((nt,6))
    dist=np.zeros((3,4));opp=0;matched=0
    for t,w,z in v:
        assert np.isfinite(w) and w>=0
        m[t,0]+=w
        if not z:continue
        opp+=1
        cats,dy,pick=map(np.asarray,z)
        assert len(dy)==len(cats) and np.all(np.isin(cats,[0,1,2,3])) and np.all(np.isin(dy,[-1,-.5,0,.5,1]))
        assert 0<=pick.min()<=pick.max()<len(dy) and len(pick)==(9 if k.startswith('LP') else 3)
        row=pick.reshape(-1,3)
        m[t,1:4]+=w*dy[row].mean(0)
        assert (cats==0).sum()==1
        m[t,4]+=w*dy[cats==0][0]
        m[t,5]+=w*dy.mean()
        types=np.bincount(cats,minlength=4)
        chosen=np.array([np.bincount(cats[x],minlength=4)/len(row) for x in row.T])
        dist+=w*chosen
        key=tuple(types)
        # In a fixed composition stratum, aggregate type frequencies and
        # the gain of picking a uniform candidate of that type.
        g[key][t,0]+=w
        g[key][t,1:5]+=w*chosen[0]
        g[key][t,5:]+=w*np.bincount(cats,weights=dy,minlength=4)/np.maximum(types,1)
        matched+=w*float(np.mean(row[:,0]==row[:,1]))
    assert np.allclose(m[:,0].sum(),1.)
    n=np.random.default_rng(0).integers(nt,size=(B,nt))
    counts=np.vstack([np.ones(nt),[np.bincount(x,minlength=nt) for x in n]])
    vals=counts@m
    assert np.all(vals[:,0]>0)
    adjusted=np.zeros(len(vals))
    for x in g.values():
        cells=counts@x
        num=(cells[:,1:5]*cells[:,5:]).sum(1)
        adjusted+=np.divide(num,cells[:,0],out=np.zeros_like(num),where=cells[:,0]>0)
    Z=100*np.column_stack([vals[:,1:],adjusted])/vals[:,:1]
    def ci(x):return [float(x[0]),*map(float,np.percentile(x[1:],[2.5,97.5]))]
    lab=['ratio','base','adapted','retry','uniform','mix']
    est={name:ci(x) for name,x in zip(lab,Z.T)}
    diff={'ratio_minus_'+name:ci(Z[:,0]-Z[:,i]) for i,name in enumerate(lab) if i}
    diff['adapted_minus_base']=ci(Z[:,2]-Z[:,1])
    assert abs(dist.sum()/3-dist[0].sum())<1e-10
    return dict(tasks=nt,rollouts=len(v),opportunities=opp,strata=len(g),reach=float(dist[0].sum()),
                type_share=(dist/dist.sum(1,keepdims=True)).tolist(),same_choice=matched/float(dist[0].sum()),
                effects=est,paired=diff)

def run(data):
    assert set(data)=={'LP_image','RC_image','RC_text','RT_image','RT_text'}
    out={k:panel(v,k) for k,v in data.items()}
    for b in ['RC','RT']:
        a,c=[out[b+'_'+s] for s in ('image','text')]
        for z in ('rollouts','tasks','opportunities','strata'):assert a[z]==c[z]
        for z in ('retry','uniform'):assert np.allclose(a['effects'][z],c['effects'][z])
    return out
if __name__=='__main__':
    p=Path(__file__).resolve().parents[1]/'evidence'
    r=run(json.loads((p/'choice_bins.json').read_text()))
    (p/'choice_results.json').write_text(json.dumps(r,indent=1,allow_nan=False))
