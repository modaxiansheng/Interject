"""Secondary decision-stage diagnostic on four folds of completed out-of-task scores."""
from pathlib import Path
import json,numpy as np
def contrast(data):
    t=data['mass'];n=32
    expected={'reward','zero','mask_pregrasp','language','adapted_logp','base_logp'}
    assert set(t)==set(data['infinite'])==expected
    rng=np.random.default_rng(0)
    ids=np.vstack((np.arange(n),rng.integers(0,n,(2000,n))))
    z={};q={}
    for name,rows in t.items():
        matrix=np.asarray(rows,dtype=float)
        assert matrix.shape==(n,5) and np.isfinite(matrix).all()
        mass,gain,fired,hits,count=matrix.T
        assert np.isclose(mass.sum(),4.) and (mass>0).all()
        assert (abs(gain)<=fired+1e-10).all() and (fired<=mass+1e-10).all()
        assert (hits>=0).all() and (hits<=count+1e-10).all()
        assert np.allclose(mass,np.array(t['reward'])[:,0]) and np.allclose(count,np.array(t['reward'])[:,4])
        a,b,c,d,e=matrix[ids].sum(1).T
        q[name]=(100*b/a,100*c/a,100*d/e)
    def interval(x):
        return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
    for name,(g,i,b) in q.items():
        z[name]=dict(effect=interval(g),intervene=interval(i),best_set=interval(b),
                     minus_reward=interval(g-q['reward'][0]),infinite=data['infinite'][name])
    assert data['checkpoints']==1613 and data['ties']==884
    for m in t:
        h,n,g,c=np.array(data['parts'][m]).T
        w,effect,_,hits,cnt=np.array(t[m]).T
        assert np.allclose(g-c,effect,atol=1e-10) and np.allclose(hits-h,cnt-n,atol=1e-10)
        assert (h>=0).all() and (n-h>=-1e-10).all()
        assert 0<=data['raw'][m]<=2247
        z[m].update(gain_part=float(100*g.sum()/w.sum()),cost_part=float(100*c.sum()/w.sum()),
                    best_on_mixed=float(100*h.sum()/n.sum()),raw_interventions=data['raw'][m])
    return z
if __name__=='__main__':
    d=Path(__file__).resolve().parents[1]/'evidence'
    (d/'decision_results.json').write_text(json.dumps(contrast(json.loads((d/'decision_bins.json').read_text())),indent=1))
