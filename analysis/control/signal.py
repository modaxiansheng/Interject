"""Independent task-cluster reduction of the equal-budget experiment."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t
C=('AR','BR','BRo')
PAIRS=('BR-AR','BRo-AR','BR-BRo')
def draws(k):
    x=np.random.default_rng(0).integers(k,size=(2000,k))
    y=np.zeros((len(x)+1,k))
    y[0]=1
    np.add.at(y,(np.arange(1,len(y))[:,None],x),1)
    return y
def div(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
def report(y):
    return [float(y[0])]+np.nanquantile(y[1:],[.025,.975]).tolist()
def pair(xs,label):
    u,v=label.split('-')
    return xs[u]-xs[v]
def cohort(case):
    m=draws(40)
    folds=np.asarray(case['fold'])
    assert np.array_equal(np.bincount(folds)[1:],[8]*5)
    v={g:np.asarray(x,float) for g,x in case['groups'].items()}
    ref=v['AR'][:,0,:3];den=ref[:,2]
    assert all(np.allclose(v[g][:,:,:3],ref[:,None,:],rtol=0,atol=1e-10) for g in C)
    assert np.allclose(np.bincount(folds,den)[1:],1.)
    total=m@den
    names=['gain@tau*','rate@tau*','harm@tau*','gain@tau0','rate@tau0','harm@tau0']
    r=dict(episodes=int(sum(ref[:,0])),states=int(sum(ref[:,1])),groups={},diffs={},pairwise={},
           tau_finite={g:[case['active'][g],15] for g in C},seed_diffs={},fold_level={},tasks_and_seeds={})
    stats={};pw={};per_seed={};per_fold={};nested={}
    rng=np.random.default_rng(1)
    for g in C:
        a=v[g].mean(1)
        stats[g]=div(m@a[:,3:9],total[:,None])
        r['groups'][g]={key:report(stats[g][:,j]) for j,key in enumerate(names)}
        per_fold[g]=np.bincount(folds,weights=a[:,3])[1:]
        per_seed[g]=v[g][:,:,3].sum(0)/den.sum()
        r['groups'][g].update({'gain@tau*_by_fold':per_fold[g].tolist(),'gain@tau*_by_seed':per_seed[g].tolist()})
        up,ok_up,down,ok_down=(m@a[:,9:13]).T
        with np.errstate(invalid='ignore',divide='ignore'):
            pw[g]=np.stack([(ok_up/up+ok_down/down)/2,(ok_up+ok_down)/(up+down)],1)
        # Nested draw resamples the three training seeds within each fold separately.
        s=np.zeros(len(m))
        for f in range(1,6):
            mask=folds==f
            picks=rng.integers(3,size=(len(m),3))
            board=m[:,mask]@v[g][mask,:,3]
            s+=np.take_along_axis(board,picks,axis=1).mean(axis=1)
        nested[g]=div(s,total)
        nested[g][0]=stats[g][0,0]
    for p in PAIRS:
        z=pair(stats,p)
        r['diffs'][p]={k:report(z[:,i]) for i,k in enumerate(names)}
        r['seed_diffs'][p]=pair(per_seed,p).tolist()
        a=pair(per_fold,p);half=t.ppf(.975,4)*a.std(ddof=1)/np.sqrt(5)
        r['fold_level'][p]=[a.tolist(),[a.mean()-half,a.mean()+half]]
        r['tasks_and_seeds'][p]=report(pair(nested,p))
        pw[p]=pair(pw,p)
    for g,w in pw.items():
        r['pairwise'][g]=dict(balanced_accuracy=report(w[:,0]),accuracy=report(w[:,1]))
    return r
def extra(x):
    f=np.asarray(x['fold']);sel=f==1
    m=draws(8);v={}
    for g,mat in x['groups'].items():
        a=np.asarray(mat,float).mean(1)
        b=a[sel] if len(a)==40 else a
        v[g]=div(m@b[:,[3,6,4,5]],(m@b[:,2])[:,None])
    for key in (*PAIRS,'D-C','D-BR','D-AR'):v[key]=pair(v,key)
    return {k:{s:report(v[k][:,j]) for j,s in enumerate(['gain@tau*','gain@tau0','rate@tau*','harm@tau*'])} for k in v}
def decision(out):
    # Apply the prespecified reading to values at the precision used in the locked file.
    r=out['main'];p='BR-AR'
    if min(r['tau_finite'][g][0] for g in ('BR','AR'))<10:return 'undecided'
    rnd=lambda y:round(float(y),4)
    a,lo,hi=[rnd(z) for z in r['diffs'][p]['gain@tau*']]
    if hi<.02:return 'no support'
    good=[lo>0,rnd(r['fold_level'][p][1][0])>0,rnd(r['groups']['BR']['gain@tau*'][0])>0,
          rnd(out['sens_no_shared_instruction']['diffs'][p]['gain@tau*'][0])>0,
          sum(rnd(y)>0 for y in r['seed_diffs'][p])>=2]
    return 'support' if all(good) else 'undecided'
def run(data):
    out={c:cohort(x) for c,x in data.items()}
    out['full']=extra(data['main']);out['verdict']=decision(out)
    return out
if __name__=='__main__':
    path=Path(__file__).resolve().parents[1]/'evidence'
    (path/'signal_results.json').write_text(json.dumps(run(json.loads((path/'signal_bins.json').read_text())),indent=1,allow_nan=False))
