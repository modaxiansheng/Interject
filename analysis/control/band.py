"""Direct threshold scan for RoboTwin. No threshold or score is fitted on a closed-loop test."""
from pathlib import Path
from collections import defaultdict
import random, json, numpy as np

def weights(z,scheme):
    r=z['rows']
    donor=defaultdict(list)
    for i,(t,u,y,s,a) in enumerate(r):
        if s==1:
            for k in ((y,u,t),(y,t),(y,)):donor[k].append(i)
    w=np.zeros(len(r),float)
    masses=[1-z['base'],z['base']]
    reassign=[0,0,0]
    for y in [0,1]:
        ii=[i for i,x in enumerate(r) if x[2]==y]
        if not ii:assert masses[y]==0;continue
        unit=masses[y]/len(ii)
        for i in ii:
            t,u,_,s,a=r[i]
            if s<2:
                w[i]+=unit
                continue
            for j,k in enumerate(((y,u,t),(y,t),(y,))):
                if j<2 and scheme=='pooled':continue
                if donor[k]:break
            assert donor[k]
            reassign[j]+=1
            for k2 in donor[k]:w[k2]+=unit/len(donor[k])
    assert np.isclose(w.sum(),1)
    if scheme=='equal':
        for t in range(40):
            ii=[i for i,x in enumerate(r) if x[0]==t];den=w[ii].sum()
            if den>0:w[ii]=w[ii]/den/40.
    return w,reassign

def profile(z,scorer,scheme,primary):
    r=z['rows']
    assert set(x[0] for x in r)==set(range(40))
    w,redist=weights(z,scheme)
    choices=[[pair[scorer][:2] for pair in x[4]] for x in r]
    cuts=np.array([-np.inf]+sorted(set(m for seq in choices for m,_ in seq)))
    assert np.isfinite(cuts[1:]).all()
    M=np.zeros((40,len(cuts)))
    counts=np.zeros(len(cuts),int)
    for i,seq in enumerate(choices):
        eligible=np.ones(len(cuts),dtype=bool)
        for margin,v in seq:
            use=eligible & (cuts<margin)
            counts[use]+=1
            M[r[i][0],use]+=w[i]*v
            eligible[use]=False
    assert counts[-1]==0 and np.max(abs(M[:,-1]))==0 and np.all(np.diff(counts)<=0)
    Y=M.sum(0)
    rng=random.Random(0)
    B=np.zeros((500,40),int)
    for a in B:
        for j in rng.choices(range(40),k=40):a[j]+=1
    draws=B@M
    cost=sorted((draws-Y).max(1))[474]
    adj=Y-cost
    best=Y.max();low=adj.max()
    j=None
    for ix,v in enumerate(adj):
        if v>(0. if j is None else adj[j])+1.e-12:j=ix
    tau='inf' if j is None else str(float(cuts[j]))
    assert float(tau)==float(primary['tau'])
    assert int(counts[j if j is not None else -1])==primary['trunks_acted_on']
    assert abs(Y[0]-primary['always'])<1.e-10
    assert abs((0 if j is None else adj[j])-primary['lo'])<1.e-10
    assert abs((0 if j is None else Y[j])-primary['value'])<1.e-10
    assert abs(best-cost-low)<1.e-12
    return dict(always=float(Y[0]),peak=float(best),correction=float(cost),lower=float(low),tau=tau,
                count=primary['trunks_acted_on'],value=primary['value'],cuts=len(cuts),
                tasks=40,trunks=len(r),first=int(counts[0]),redistributed=redist)
def run(data,pooled):
    out={}
    for mode,z in data.items():
        out[mode]={}
        for idx,who in enumerate(['trained','base']):
            rows=out[mode][who]={}
            for scheme,k in zip(['unit','pooled','equal'],([0,7,8],[1,10,11])[idx]):
                rows[scheme]=profile(z,idx,scheme,pooled[mode][k])
    return out

if __name__=='__main__':
    d=Path(__file__).resolve().parents[1]/'evidence'
    out=run(json.loads((d/'pool_bins.json').read_text()),json.loads((d/'pool_results.json').read_text()))
    (d/'band_results.json').write_text(json.dumps(out,allow_nan=False,indent=1))
