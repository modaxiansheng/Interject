"""Task-level sensitivity and paired episode accounting from anonymous cells."""
from pathlib import Path
from scipy.stats import t
import json, numpy as np
def check(data):
    raw=data['cells'];p={};rows={};details={};arm={}
    def ci(x):
        x=np.array(x)
        h=t.ppf(.975,x.size-1)*x.std(ddof=1)/np.sqrt(x.size)
        return [x.mean(),x.mean()-h,x.mean()+h]
    for g,n in [('known',32),('new',8)]:
        a=np.array(raw[g])
        mask=np.array(data['is_object'][g])
        assert np.all((mask==0)|(mask==1)) and mask.sum()==n//4 and mask.size==n
        plain=a[:,:,4:].sum(axis=(-1,-2))
        sup=a[:,:,[2,3,6,7]].sum(axis=(-1,-2))
        denom=a.sum(axis=(-1,-2));assert np.all(denom==denom[0])
        p[g]=100*plain.sum()/denom.sum()
        rows[g]=(100*(sup-plain)/denom)[mask==0]
        for method in (['sup','table'] if g=='known' else ['sup']):
            counts=np.zeros(4,dtype=np.int64)
            for i,total in enumerate(a.sum(axis=(0,1))):
                counts[(i//4)*2+((i//2 if method=='sup' else i)%2)]+=total
            prefix=g+'|'+method+'|'
            for k in ('suite','perturbation','query','action'):
                sub=np.zeros(4,dtype=np.int64)
                for l,x in data['binary'].items():
                    if not l.startswith(prefix+k+'='):continue
                    assert len(x)==4 and min(x)>=0
                    details[l]=[sum(x),x[1],x[2]]
                    sub+=x
                assert np.array_equal(sub,counts)
            assert data['binary'].get(prefix+'action=none')==data['binary'].get(prefix+'query=none')
            silent=np.array(data['binary'].get(prefix+'action=none',[0]*4))
            def numbers(v):
                return list(map(int,[v.sum(),v[2]+v[3],v[1]+v[3],v[1],v[2],v[1]-v[2]]))
            arm[g+'|'+method]=dict(all=numbers(counts),intervention=numbers(counts-silent),silent=numbers(silent))
    split=np.asarray(data['cells']['known']).sum((0,1))
    assert split.shape==(8,) and split.sum()==1024
    paired=dict(shared_rescues=int(split[3]),supervisor_only_rescues=int(split[2]),
        lookup_only_rescues=int(split[1]),shared_losses=int(split[4]),
        supervisor_only_losses=int(split[5]),lookup_only_losses=int(split[6]),
        differing=int(split[[1,2,5,6]].sum()))
    a,b=rows['known'],rows['new']
    aa,bb=np.var(a,ddof=1)/len(a),np.var(b,ddof=1)/len(b)
    df=(aa+bb)**2/(aa**2/(len(a)-1)+bb**2/(len(b)-1)) if aa+bb else 1.
    gap=a.mean()-b.mean();h=t.ppf(.975,df)*np.sqrt(aa+bb)
    drop=dict(known=ci(a),new=ci(b),D=[gap,gap-h,gap+h,df])
    return dict(joint_outcomes=paired,plain_success=p,exploratory_without_object=drop,exploratory_episodes_rescued_broken=details,by_intervention=arm)
if __name__=='__main__':
    e=Path(__file__).resolve().parents[1]/'evidence'
    b=json.loads((e/'episodes_bins.json').read_text())
    b['cells']=json.loads((e/'transfer_bins.json').read_text())
    (e/'episodes_results.json').write_text(json.dumps(check(b),indent=1))
