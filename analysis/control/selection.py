"""Compare validation selection with the fold's mean on unseen tasks, from aggregated inputs."""
import json
from pathlib import Path
import numpy as np
groups=('AR','BR','BRo')
eps=1e-12
def run(data):
    w=np.array(data['weight_by_fold'],float)
    assert w.shape==(5,) and np.all(w>0.) and abs(sum(w)-1)<1e-9
    v=np.array(data['per_model'],float).reshape(5,3,3,4)
    assert np.isfinite(v).all() and np.max(np.abs(v))<=1.000001
    assert np.allclose(v[:,:,:,2],v[:,0:1,0:1,2],rtol=0,atol=1e-10)
    # Four folds train on a task, one fold holds it out. Per-model gains are
    # normalized separately in those two sets, so restore their respective masses.
    familiar=((1-w[:,None])*v[:,:,:,1].mean(axis=2)).sum(axis=0)/4
    held=(w[:,None]*v[:,:,:,3].mean(axis=2)).sum(axis=0)
    seen=[int(np.count_nonzero(v[:,:,:,j]-v[:,:,:,2]<=eps)) for j in (0,1)]
    best={}
    for f,a in enumerate(v.reshape(5,9,4)):
        rows=[]
        for j in (0,1):
            win=np.flatnonzero(a[:,j]>=a[:,j].max()-eps)
            m=int(win[0]); top=float(a[:,j].max())
            rows.append([m,len(win),top,a[m,3],a[:,3].mean(),a[m,3]-a[:,3].mean()])
        best[str(f+1)]=rows
    return dict(G_by_group={g:float(familiar[i]-held[i]) for i,g in enumerate(groups)},
                K=familiar.mean(),N=held.mean(),counts=seen,best=best)
if __name__=='__main__':
    d=Path(__file__).resolve().parents[1]/'evidence'
    (d/'selection_results.json').write_text(json.dumps(run(json.loads((d/'selection_bins.json').read_text())),indent=1,allow_nan=False))
