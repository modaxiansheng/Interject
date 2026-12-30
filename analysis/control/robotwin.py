"""Task-level cost and gain with a paired deletion interval for their difference."""
from pathlib import Path
import json, numpy as np
from scipy.stats import t
def summarize(x,draws):
    z=np.asarray(x,dtype=float)
    assert z.shape==(draws.shape[1],5)
    count,ng,dg,nc,dc=z.T
    assert min(count)>=0 and min(dg)>=0 and min(dc)>=0
    assert np.all(np.abs(ng)<=dg+1e-10) and np.all(np.abs(nc)<=dc+1e-10)
    def mean(v,w):
        return np.divide(v,w,out=np.full_like(v,np.nan,dtype=float),where=np.asarray(w)>0)
    def interval(v,w):
        k=int(np.count_nonzero(w))
        if k<2:return None,None
        p=v.sum()/w.sum()
        b=mean(draws@v,draws@w)
        e=100*np.linalg.norm(v-w*p)/w.sum()*np.sqrt(k/(k-1))*t.ppf(.975,k-1)
        return [100*p,*np.nanpercentile(100*b,[2.5,97.5]),100*p-e,100*p+e,k],b
    g,bg=interval(ng,dg); c,bc=interval(nc,dc)
    result={'n':int(count.sum()),'gain':g,'cost':c,'difference':None,'precision':None,'decision':'too few failing tasks'}
    if g is None or c is None:return result
    # Paired task deletion, dropping clusters with no mass in either denominator.
    usable=(dg+dc)>0
    a,b,e,f=[q[usable] for q in (ng,dg,nc,dc)]
    m=len(a);k=min(g[5],c[5]);gap=c[0]-g[0]
    leave=100*((e.sum()-e)/(f.sum()-f)-(a.sum()-a)/(b.sum()-b))
    edge=t.ppf(.975,k-1)*np.sqrt(m-1)*leave.std(ddof=0)
    result['difference']=[gap,*np.nanpercentile(100*(bc-bg),[2.5,97.5]),gap-edge,gap+edge,k]
    if g[5]>=10:
        result['decision']='costs exceed gains' if gap-edge>0 else 'gains exceed costs' if gap+edge<0 else 'undecided'
    def threshold(a,b):return 1. if a<=0 else 0. if b<=0 else b/(a+b)
    sims=[100*threshold(u,v) for u,v in zip(bg,bc) if np.isfinite(u+v)]
    result['precision']=[100*threshold(g[0],c[0]),*np.percentile(sims,[2.5,97.5])]
    return result
def compute(data):
    out={}
    for unit,z in data['tables'].items():
        n=len(z['retry_single'])
        draws=np.random.default_rng(20261226).multinomial(n,[1/n]*n,5000)
        out[unit]={k:summarize(x,draws) for k,x in z.items()}
        for k in ('restricted_retry_agreement','started_agreement'):
            for v in ['decision','difference']:del out[unit][k][v]
        for a in ('vpregrasp','retry'):
            p,q=[out[unit][a+'_'+rule]['decision'] for rule in ('agreement','single')]
            out[unit][a+'_verdict']=p if p==q else 'undecided'
    return out
if __name__=='__main__':
    e=Path(__file__).resolve().parents[1]/'evidence'
    (e/'robotwin_results.json').write_text(json.dumps(compute(json.loads((e/'robotwin_bins.json').read_text())),indent=1,allow_nan=False))
