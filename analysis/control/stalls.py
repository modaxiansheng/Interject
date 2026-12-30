"""Recreate RoboTwin 2.0 descriptive subgroup estimates from anonymous task cells."""
import json
import numpy as np
from scipy.stats import t
from pathlib import Path as P
def derive(data):
    rows=len(next(iter(data.values())))
    rng=np.random.default_rng(20261226)
    w=rng.multinomial(rows,[1/rows]*rows,5000)
    out={}
    for key,x in data.items():
        cells=np.array(x,float)
        assert cells.shape==(rows,3)
        n,a,b=cells.T
        assert min(n)>=0 and min(b)>=0 and np.all(np.abs(a)<=b+1e-8)
        support=int(np.count_nonzero(b>0))
        assert support>=2
        u=a.sum()/b.sum();v=w@b
        z=(w@a)[v>0]/v[v>0]
        h=np.sqrt(support/(support-1))*np.linalg.norm(a-b*u)/b.sum()*t.ppf(.975,support-1)
        leave=(a.sum()-a)/(b.sum()-b)
        p=b/b.sum()
        out[key]=dict(checkpoints=int(n.sum()),tasks=support,pp=[100*u,*np.percentile(z*100,[2.5,97.5]),100*(u-h),100*(u+h)],max_share=max(p),effective=1/sum(p*p),omission=[100*min(leave),100*max(leave)],largest_shift=int(np.argmax(abs(leave-u))))
    for wname in ('quota','uniform'):
        for g in ['all','stall','regular']:
            v=lambda k:np.asarray(data['|'.join([wname,g,k])])
            assert np.allclose(v('paired')[:,1],v('vpregrasp')[:,1]-v('matched_reset')[:,1])
            assert np.allclose(v('paired')[:,[0,2]],v('matched_reset')[:,[0,2]])
            if g=='all':
                for k in ['failure','retry','vpregrasp','menu','best']:
                    assert np.allclose(v(k),np.asarray(data[wname+'|stall|'+k])+np.asarray(data[wname+'|regular|'+k]))
    paired={}
    for wname in ('quota','uniform'):
        for metric in ('failure','retry','vpregrasp','matched_reset','paired','rephrase','subgoal'):
            a,b=[np.array(data[wname+'|'+g+'|'+metric],dtype=float) for g in ('stall','regular')]
            keep=(a[:,2]>0)&(b[:,2]>0)
            n=int(keep.sum());assert n>=2
            u,v=[100*r[keep,1]/r[keep,2] for r in (a,b)]
            contrast=u-v
            assert np.allclose(contrast,100*((a[:,1]*b[:,2]-b[:,1]*a[:,2])[keep]/(a[:,2]*b[:,2])[keep]))
            h=t.ppf(.975,n-1)*contrast.std(ddof=1)/np.sqrt(n)
            leave=(contrast.sum()-contrast)/(n-1)
            paired[wname+'|'+metric]=dict(tasks=n,stalled=float(u.mean()),regular=float(v.mean()),
                pp=[contrast.mean(),contrast.mean()-h,contrast.mean()+h],
                omission=[min(leave),max(leave)],counts=[int(sum(contrast>1e-8)),int(sum(abs(contrast)<=1e-8)),int(sum(contrast< -1e-8))])
    out['paired_by_task']=paired
    return out
if __name__=='__main__':
    root=P(__file__).resolve().parents[1]/'evidence'
    (root/'stalls_results.json').write_text(json.dumps(derive(json.loads((root/'stalls_bins.json').read_text())),allow_nan=False))
