"""Failure alarm analysis. The detector is fitted on all available training
checkpoints. The action comparison uses the subset where a reposition ran.
Repeated copies of a task are kept together throughout resampling.
"""
from pathlib import Path
import numpy as np
from scipy.special import expit
import json
LABELS=['failure','net','prediction','gap','gain_component','cost_component','other_minus_selected']
MODES=['official','refunded','extended']
def features(raw,ids):
    F=raw.copy()
    for j in range(2):
        F[np.isnan(F[:,j]),j]=np.nanmedian(F[ids,j])
        F[:,j]=np.log1p(F[:,j])
    assert np.isfinite(F).all()
    return np.column_stack([np.ones(len(F)),(F-F[ids].mean(0))/F[ids].std(0)])
def logistic(x,y,w):
    co=np.zeros(x.shape[1]);I=np.identity(x.shape[1])
    for j in range(35):
        p=expit(x@co)
        step=np.linalg.solve((x.T*(w*p*(1.-p)))@x+I,x.T@(w*(p-y))+co)
        co-=step
        if np.linalg.norm(step,ord=np.inf)<1e-10:return co
    raise ValueError('detector convergence')
def run(dat,repetitions=2000):
    t=np.asarray(dat['task']);assert len(t)==1739 and np.array_equal(np.unique(t),np.arange(40))
    f=np.array([v[1] for v in dat['cells']],float)
    w=(np.array([.4112,.5888])/dat['n'])[[v[0] for v in dat['cells']]]
    c=np.array([v[2] for v in dat['cells']],float)
    a=np.array([v[3] if v[3] is not None else [[0,0]]*3 for v in dat['cells']],float)
    hit=np.array([v[3] is not None for v in dat['cells']]);assert hit.sum()==1629
    assert c.shape==a.shape==(len(t),3,2) and np.array_equal(c[:,0],c[:,1])
    y=1.-c[:,0].mean(1)
    F=features(f,np.ones(len(t),bool))
    def score(counts,local=False):
        r=np.zeros(len(t));mult=counts[t]
        for i in np.flatnonzero(counts):
            test=(t==i);train=(~test)&(mult>0)
            X=features(f,train) if local else F
            v=w[train]*mult[train];v*=mult[train].sum()/v.sum()
            b=logistic(X[train],y[train],v)
            r[test]=expit(X[test]@b)
        return r
    def select(prob,multi):
        elig=np.flatnonzero(hit)
        seq=elig[np.argsort(-prob[elig],kind='stable')]
        seq=np.repeat(seq,multi[t[seq]])
        cum=w[seq].cumsum()/w[seq].sum()
        return np.array([np.bincount(seq[cum<=v],minlength=len(t)) for v in [.1,.2,.3]])
    # group on i; score intervention and continuation on 1-i
    effect=(a-c)[:,:,::-1];xc=1-c
    # Columns grouped into blocks of 3 (horizons): mass, failure mass,
    # effect when continuation i failed, effect when i succeeded, total effect.
    Z=np.column_stack([np.ones((len(t),3)),xc.mean(2),(xc*effect).mean(2),(c*effect).mean(2),effect.mean(2)])
    Z*=w[:,None]
    def calc(total,selected):
        W,P,F,S,E=np.split(total,5,axis=-1)
        A,B,C,D,U=np.split(selected,5,axis=-1)
        penalty=S/(W-P)
        avg=F/P
        rate=B/A
        pred=rate*avg+(1-rate)*penalty
        good=(C-B*avg)/A
        bad=(D-(A-B)*penalty)/A
        gap=U/A-pred
        assert np.allclose(U,C+D,atol=1e-12) and np.allclose(gap,good+bad,atol=1e-12)
        return 100*np.stack([rate,U/A,pred,gap,good,bad,(F-C)/(P-B)-C/B],axis=-1)
    ones=np.ones(40,int)
    sets=select(score(ones),ones)
    assert sets.sum(1).tolist()==[196,383,557]
    total=(hit@Z)
    estimate=calc(total,sets@Z)
    fold=calc(total,select(score(ones,True),ones)@Z)
    rng=np.random.default_rng(7);counts=rng.multinomial(40,[1./40]*40,5000)
    def groups(k):return np.stack([Z[(t==i)&(k==1)].sum(0) for i in range(40)])
    fixed=calc((counts@groups(hit))[:,None,:],np.stack([counts@groups(k) for k in sets],1))
    assert np.isfinite(fixed).all()
    rng=np.random.default_rng(20261227)
    draws=[]
    for freq in rng.multinomial(40,[1./40]*40,repetitions):
        M=select(score(freq),freq)
        draws.append(calc((freq[t]*hit)@Z,M@Z))
    assert np.isfinite(draws).all()
    def record(d):
        lower,upper=np.quantile(d,[.025,.975],axis=0)
        return np.stack([estimate,lower,upper],-1)
    return dict(columns=LABELS,modes=MODES,fixed=record(fixed).tolist(),refit=record(draws).tolist(),
        fold_transform=fold.tolist(),draws=repetitions,selected=sets.sum(1).tolist())
if __name__=='__main__':
    p=Path(__file__).resolve().parents[1]/'evidence'
    (p/'detector_results.json').write_text(json.dumps(run(json.loads((p/'detector_bins.json').read_text())),allow_nan=False,indent=1))
