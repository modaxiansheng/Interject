"""Independent reconstruction of the familiar/held-out paired contrast.
Use only after the frozen analysis, with balanced task-by-perturbation cells."""
from pathlib import Path
import json,math,itertools,random
from scipy.stats import t
import numpy as np
def interval(a):
    x=np.asarray(a,dtype=float)
    h=t.ppf(.975,len(x)-1)*x.std(ddof=1)/math.sqrt(len(x))
    return [x.mean(),x.mean()-h,x.mean()+h]
def transfers(z):
    y={}
    for k,dim,size in [('known',(32,4,8),8),('new',(8,4,8),12)]:
        f=np.asarray(z[k],dtype=float)
        assert f.shape==dim and (f.sum(-1)==size).all() and np.all(f>=0)
        ix=np.arange(8)
        bits=np.column_stack([(ix>>2)&1,(ix>>1)&1,ix&1])
        marg=f@bits
        base,sup,table=np.moveaxis(marg,-1,0)
        if k=='new':assert not np.any(f[:,:,[1,3,4,6]])
        def delta(a,b):
            # Rate within variant, uniform mean over the four variants.
            return 100*((a-b)/f.sum(-1)).mean(1)
        if k=='known':
            a=delta(sup,base)
            sup_t=delta(sup,table);tab_p=delta(table,base)
            y['known_sup_minus_table']=interval(delta(sup,table))
            y['known_table_minus_plain']=interval(delta(table,base))
        else:b=delta(sup,base)
        y[k+'_sup_minus_plain']=interval(delta(sup,base))
    v1,v2=a.var(ddof=1)/len(a),b.var(ddof=1)/len(b)
    df=(v1+v2)**2/(v1**2/(len(a)-1)+v2**2/(len(b)-1)) if v1+v2 else 1.
    effect=a.mean()-b.mean()
    edge=t.ppf(.975,df)*np.sqrt(v1+v2)
    y['D']=[effect,effect-edge,effect+edge,df]
    y['new_signflip_p']=np.mean(np.abs(np.asarray(list(itertools.product([1,-1],repeat=8)))@b)>=abs(b.sum())-1e-9)
    y['verdict']=('a' if y['known_sup_minus_plain'][1]>0 else 'b') if y['D'][1]>0 else ('d' if y['D'][2]<0 else 'c')
    # Reproduce the frozen equal-task bootstrap using separate samples per group.
    def resample(first,second=None):
        rng=random.Random(0);size=len(first)+(len(second) if second is not None else 0)
        u=np.fromiter((rng.random() for _ in range(10000*size)),float).reshape(10000,size)
        means=first[(len(first)*u[:,:len(first)]).astype(int)].mean(1)
        if second is not None:means-=second[(len(second)*u[:,len(first):]).astype(int)].mean(1)
        return np.sort(means)[[250,9749]].tolist()
    for k,v in [('known_sup_minus_plain',a),('new_sup_minus_plain',b),('known_sup_minus_table',sup_t),('known_table_minus_plain',tab_p)]:
        y[k+'_boot']=resample(v)
    y['D_boot']=resample(a,b)
    return y
if __name__=='__main__':
    e=Path(__file__).resolve().parents[1]/'evidence'
    result=transfers(json.loads((e/'transfer_bins.json').read_text()))
    (e/'transfer_results.json').write_text(json.dumps(result,indent=1))
