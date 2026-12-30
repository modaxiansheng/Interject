"""Matched LIBERO-PRO object-state diagnostic, from anonymous paired task data."""
from pathlib import Path
import numpy as np
import json
def reproduce(data):
    n=32;g=np.random.default_rng(0)
    idx=np.vstack([np.arange(n),g.integers(n,size=(2000,n))])
    def ci(x):return [float(x[0])]+np.nanquantile(x[1:],[.025,.975]).tolist()
    def together(z):
        a,b=z
        return dict(reference=ci(a),p1=ci(b),difference=ci(b-a))
    out={}
    for scope,d in data.items():
        values=[];traces=[];decomposition={}
        for arm in ('reference','p1'):
            x=np.asarray(d['task'][arm],float)
            assert x.shape==(32,10) and np.isfinite(x[:,:9]).all()
            w,z,h,m,c,t,r,e,k,u=x.T
            assert np.isclose(w.sum(),4.) and np.all(w>0)
            assert np.allclose(m+c,z) and np.all((m>=0)&(c<=0)&(m-c<=h+1e-10)&(h<=w+1e-10))
            assert 0<=d['fire'][arm]<=3*d['episodes'] and d['states']>=d['episodes']
            assert np.isclose(d['finite'][arm],int(d['finite'][arm])) and 0<=d['finite'][arm]<=12
            a,b,p,i,j,l,q,v,f=x[idx,:9].sum(1).T
            if values:assert np.allclose(values[0][0],a) and np.allclose(values[0][2],f)
            values.append((a,b,f))
            traces.append([u,l/a,q/a,v/f])
            decomposition[arm]=dict(firing=ci(p/a),positive=ci(i/a),negative=ci(j/a),raw=d['fire'][arm])
        gains=[v[1]/v[0] for v in values]
        d0=together(gains);lo,hi=d0['difference'][1:];bar=max([0.,*d['blind'].values()])
        verdict=1 if d['finite']['p1']<8 else 2 if lo>0. else 3 if hi<.02 else 4
        parts=dict(verdict=verdict,reference_gain=d0['reference'],p1_gain=d0['p1'],difference=d0['difference'],
                   finite_tau=d['finite'],state_blind_bar=bar,contributions=decomposition)
        for key in ['reference','p1']:
            parts[key+'_passes_lto_rule']=bool(d0[key][1]>0 and d0[key][0]>bar+1e-9)
        if scope=='all':
            l,r=[s[0] for s in traces];mask=np.isfinite(l)&np.isfinite(r);assert mask.any()
            auc=[np.nanmean(np.where(mask,z,np.nan)[idx],axis=1) for z in [l,r]]
            aux={'auc_within_task_mean_over_tasks':dict(together(auc),tasks=int(mask.sum()))}
            for i,lab in enumerate(['best_non_continue_action_always_taken_first_checkpoint','best_action_with_continue_as_option_tau_0','best_non_continue_action_mean_over_all_states'],1):
                aux[lab]=together([s[i] for s in traces])
            parts['secondary']=aux
        out[scope]=parts
    return out
if __name__=='__main__':
    p=Path(__file__).resolve().parents[1]/'evidence'
    (p/'object_results.json').write_text(json.dumps(reproduce(json.loads((p/'object_bins.json').read_text())),allow_nan=False,indent=1))
