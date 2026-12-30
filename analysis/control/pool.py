"""Recompute frozen RoboTwin calibration and all secondary thresholds on compact score rows."""
import json,random
from pathlib import Path
import numpy as np
def masses(z,q):
    rows=z['rows']; t,u,y,h=map(np.array,zip(*(x[:4] for x in rows)))
    w=np.zeros(len(t))
    for c,m in enumerate([1-z['base'],z['base']]):
        subset=(y==c)
        if not subset.any():assert m==0.;continue
        each=m/subset.sum();w[subset&(h!=2)]=each
        for j in np.flatnonzero(subset&(h==2)):
            dest=subset&(h==1)
            if q!='pooled':
                for col in (u,t):
                    if np.any(dest&(col==col[j])):
                        dest &= col==col[j]
                        break
            assert dest.any()
            w[dest]+=each/dest.sum()
    if q=='equal':
        norm=np.bincount(t,weights=w)
        w=np.divide(w,40*norm[t],out=np.zeros(len(t)),where=norm[t]>0.)
    else:assert np.isclose(w.sum(),1)
    return w
def calibrate(z,scorer=0,weight='unit',outcome=1,trunk=False):
    r=z['rows'];w=masses(z,weight)
    labels=np.arange(len(r)) if trunk else np.array([x[0] for x in r])
    n=len(np.unique(labels));assert trunk or n==40
    # At each threshold crossing record the change caused by the next eligible state.
    q=[[a[scorer] for a in x[4]] for x in r]
    cuts=sorted({m for b in q for m,*_ in b})
    margins=[-np.inf]+cuts;ix={m:i+1 for i,m in enumerate(cuts)}
    delta=np.zeros((len(margins),n));fire=np.zeros_like(delta,dtype=int)
    for l,b in enumerate(q):
        if not b:continue
        task=labels[l];start=0
        for m,*changes in b:
            end=ix[m]
            if end<=start:continue
            v=changes[outcome-1]*w[l]
            delta[start,task]+=v;delta[end,task]-=v
            fire[start,task]+=1;fire[end,task]-=1
            start=end
    M=delta.cumsum(0);counts=fire.cumsum(0)
    assert (counts>=0).all() and np.max(abs(M[-1]))<1.e-9 and not counts[-1].any()
    val=M.sum(1);rand=random.Random(0)
    K=np.array([np.bincount(rand.choices(range(n),k=n),minlength=n) for _ in range(500)],float)
    boot=M@K.T
    correction=np.sort(np.max(boot-val[:,None],axis=0))[474]
    def select(mode):
        low=val-correction if mode=='simultaneous' else np.partition(boot,25,axis=1)[:,25]
        best=0.;j=None
        for i,v in enumerate(low):
            if v>best+1.e-12:best=v;j=i
        take=counts[-1 if j is None else j]
        return dict(tau='inf' if j is None else str(margins[j]),lo=best,value=0. if j is None else val[j],
            trunks_acted_on=int(take.sum()),units_acted_on=int((take>0).sum()),always=val[0],bound=mode)
    return select('simultaneous'),select('pointwise')
def group(z):
    main,pt=calibrate(z)
    base=calibrate(z,1)[0]
    return [main,base,main,calibrate(z,outcome=2)[0],calibrate(z,trunk=True)[0],pt,main,
           calibrate(z,weight='pooled')[0],calibrate(z,weight='equal')[0],base,calibrate(z,1,'pooled')[0],calibrate(z,1,'equal')[0]]
def run(obj):
    return {k:group(z) for k,z in obj.items()}
if __name__=='__main__':
    d=Path(__file__).resolve().parents[1]/'evidence'
    (d/'pool_results.json').write_text(json.dumps(run(json.loads((d/'pool_bins.json').read_text())),allow_nan=False,indent=1))
