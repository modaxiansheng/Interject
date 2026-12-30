"""Matched pregrasp versus lift. Confidence limits for the two comparisons are unadjusted."""
from pathlib import Path
from scipy.stats import t
import numpy as np,json
def run(data):
    result={}
    for scope,table in data.items():
        cols=np.array(table,dtype=float).T
        assert len(cols)==17
        n=len(table)
        if n<2:raise ValueError("need at least two tasks")
        draws=np.random.default_rng(20261226).multinomial(n,[1/n]*n,5000)
        def effect(a,b):
            num=draws@a;den=draws@b
            v=np.divide(num,den,out=np.full_like(den,np.nan),where=den>0)
            m=int((b>0).sum())
            if m<2:return None,v
            theta=a.sum()/b.sum()
            error=np.sqrt(m/(m-1))*np.linalg.norm(a-theta*b)/b.sum()
            h=t.ppf(.975,m-1)*error
            return [100*theta,*np.nanpercentile(100*v,[2.5,97.5]),100*(theta-h),100*(theta+h),m],v
        def threshold(g,c):
            return 100. if g<=0 else 0. if c<=0 else 100*c/(g+c)
        v={'tasks':n,'states':int(cols[0].sum()),'failure':effect(cols[2],cols[1])[0]}
        for a,q in [('pregrasp',3),('lift',8)]:
            count,g,d,c,z=cols[q:q+5]
            gain,gb=effect(g,d);loss,cb=effect(c,z)
            valid=np.isfinite(gb+cb)
            precision=None
            if gain is not None and loss is not None:
                pr=np.array([threshold(x,y) for x,y in zip(gb[valid],cb[valid])])
                precision=[threshold(gain[0],loss[0]),*np.percentile(pr,[2.5,97.5])]
            v[a]=dict(states=int(count.sum()),gain=gain,cost=loss,precision=precision,average=effect(g-c,d+z)[0])
        v['common']=int(cols[13].sum());v['cost_difference']=effect(cols[14],cols[15])[0]
        v['matched_lift_cost']=effect(cols[16],cols[15])[0]
        result[scope]=v
    v=result['official']
    result['cost_lower']=bool(v['cost_difference'] is not None and v['cost_difference'][3]>0)
    result['failure_gain_positive']=bool(v['lift']['gain'] is not None and v['lift']['gain'][3]>0)
    return result
if __name__=='__main__':
    e=Path(__file__).resolve().parents[1]/'evidence'
    (e/'lift_results.json').write_text(json.dumps(run(json.loads((e/'lift_bins.json').read_text())),indent=1,allow_nan=False))
