"""Recompute motion contrasts independently from task histograms. Keep the same
draw for all horizons and contrasts. The two labels share one checkpoint."""
from pathlib import Path
import numpy as np
import json
D=Path(__file__).resolve().parents[1]
data=json.loads((D/'evidence/motion_bins.json').read_text())
assert len(data)==40
cells={}
for group in ('H','H150','fixed'):
    tables=[]
    for rows in data:
        s=np.zeros((3,4))
        for weight,code,count in rows:
            y=np.array([int(b) for b in code]).reshape(3,2,2)
            assert (y[:,1]>=y[:,0]).all()
            for i in (0,1):
                h=int(group!='H')
                label=y[0,int(group=='H150'),i]
                observations=np.r_[1,y[:,h,1-i]]*weight*count/2
                s[label]+=observations
                s[2]+=observations
        tables.append(s)
    cells[group]=np.array(tables)
assert sum(r[2] for rows in data for r in rows)==1629
counts=sum(np.array([2-int(r[1][0])-int(r[1][1]),int(r[1][0])+int(r[1][1])])*r[2] for rows in data for r in rows)
assert tuple(counts)==(1935,1323)
n=len(data)
M=np.vstack([np.ones(n),np.random.default_rng(20261226).multinomial(n,[1/n]*n,20000)])
def effects(x):
    s=(M@x.reshape(n,-1)).reshape(-1,3,4)
    rate=s[:,:,1:]/s[:,:,0:1]
    out={}
    for i,t in [(1,'retry'),(2,'pregrasp')]:
        g,minus_l,net=(rate[:,:,i]-rate[:,:,0]).T
        l=-minus_l
        out[t+'_gain']=g
        out[t+'_cost']=l
        out[t+'_net']=net
        out[t+'_threshold']=np.where(g<=0,1,np.where(l<=0,0,l/np.maximum(l+g,1e-12)))
    for i,t in enumerate(['fail','success','all']):
        out['pregrasp_minus_retry_'+t]=rate[:,i,2]-rate[:,i,1]
    assert np.allclose(out['pregrasp_gain']-out['retry_gain'],out['pregrasp_minus_retry_fail'])
    return out
def ci(x):
    return np.round(np.r_[x[0],np.percentile(x[1:],[2.5,97.5])]*100,4).tolist()
a,b,c=[effects(cells[g]) for g in ('H','H150','fixed')]
out={k:{d:ci(y) for d,y in t.items()} for k,t in [('H',a),('H150',b),
    ('H150_minus_H',{j:b[j]-a[j] for j in a}),
    ('change_fixed_groups',{j:c[j]-a[j] for j in a if 'threshold' not in j})]}
for k in out:
    print(k,'reposition minus reset, likely failures',out[k]['pregrasp_minus_retry_fail'])
(D/'evidence/motion_results.json').write_text(json.dumps(out,indent=1))
