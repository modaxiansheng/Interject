"""Leave one task family out of evaluation, keeping all fits fixed."""
from pathlib import Path
from scipy.stats import t
import numpy as np,json
def full(d,episodes,raw):
    z=np.asarray(raw['rows'],float)
    assert z.shape==(39,12)
    families=('10','goal','object','spatial')
    # Cross-check ordering against previously released stratification, independent of scores.
    groups={}
    for g,k in [('known',8),('new',2)]:
        a=np.array(episodes[g],float)
        lab=np.array(d[g])
        assert np.array_equal(lab,np.repeat(families,k)) and a.shape==(4*k,4,8)
        y=a.sum(1)
        w=y@np.asarray([0,0,1,1,-1,-1,0,0])
        groups[g]=lab,100*w/y.sum(1)
    fam=np.array(d['offline'])
    assert np.array_equal(fam,np.repeat(families,[10,10,10,9]))
    def cl(skip):
        a,b=(v[s!=skip] for s,v in groups.values())
        s,t2=(np.var(x,ddof=1)/len(x) for x in (a,b))
        deg=(s+t2)**2/(s*s/(len(a)-1)+t2*t2/(len(b)-1))
        y=a.mean()-b.mean()
        h=t.ppf(.975,deg)*np.sqrt(s+t2)
        return [y,y-h,y+h]
    def off(sel):
        w=z[sel,3];f=z[sel,0];delta=100*(z[sel,4]-z[sel,5])
        n=len(w);m=delta.sum()/w.sum()
        e=t.ppf(.975,n-1)*np.linalg.norm(delta-w*m)*np.sqrt(n/(n-1))/w.sum()
        folds=[delta[f==k].sum()/w[f==k].sum() for k in range(1,6)]
        return dict(tasks=n,rollouts=int(z[sel,1].sum()),task=[m,m-e,m+e],fold=interval(folds))
    def interval(v):
        m=np.mean(v);e=t.ppf(.975,len(v)-1)*np.std(v,ddof=1)/np.sqrt(len(v))
        return [m,m-e,m+e]
    out={k:dict(offline=off(fam!=k),closed=cl(k)) for k in ['all',*families]}
    loo=[off(np.arange(39)!=k)['task'][0] for k in range(39)]
    out['task_range']=[min(loo),max(loo)]
    out['equal_task']=interval(100*(z[:,4]-z[:,5])/z[:,3])
    return out
if __name__=='__main__':
    p=Path(__file__).resolve().parents[1]/'evidence'
    read=lambda k:json.loads((p/(k+'_bins.json')).read_text())
    (p/'suites_results.json').write_text(json.dumps(full(read('suites'),read('transfer'),read('familiarity')),indent=1,allow_nan=False))
