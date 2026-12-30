"""Descriptive paired contrasts for intervention frequency and gain components."""
from pathlib import Path
import json,numpy as np
def run(bins,result):
    m=np.random.default_rng(0).integers(0,32,(2000,32))
    w=np.vstack([np.ones(32),*(np.bincount(row,minlength=32) for row in m)])
    d={}
    for scope,data in bins.items():
        r={}
        estimates=[]
        for key in ['reference','p1']:
            x=np.array([q[:5] for q in data['task'][key]],dtype=float)
            assert x.shape==(32,5)
            sums=w@x
            totals=sums[:,1:]/sums[:,[0]]
            assert np.allclose(totals[:,0],totals[:,2]+totals[:,3])
            estimates.append(totals)
        for k,name in enumerate(['difference','firing','positive','negative']):
            x=estimates[1][:,k]-estimates[0][:,k]
            iv=[x[0],*np.percentile(x[1:],[2.5,97.5])]
            if k==0:assert np.allclose(iv,result[scope]['difference'],atol=1e-10,rtol=1e-10)
            else:
                margin=result[scope]['contributions']
                assert abs(iv[0]-margin['p1'][name][0]+margin['reference'][name][0])<1e-10
                r[name]=iv
        d[scope]=r
    return d
if __name__=='__main__':
    p=Path(__file__).resolve().parents[1]/'evidence'
    data=run(*(json.loads((p/f'object_{k}.json').read_text()) for k in ['bins','expected']))
    (p/'object_delta_results.json').write_text(json.dumps(data,indent=1,allow_nan=False))
