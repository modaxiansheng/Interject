"""Task sandwich and fold t intervals from anonymous weighted sums."""
import numpy as np
from scipy.stats import t
from pathlib import Path
import json
def run(data):
    x=np.array(data['rows'],float);assert x.shape==(39,12)
    f,n,ok,mass=x[:,:4].T
    assert np.allclose(np.bincount(f.astype(int),n)[1:],[12,53,46,33,42])
    assert n.sum()==186 and ok.sum()==84 and np.allclose(mass,.5888*ok/84+.4112*(n-ok)/102)
    def row(z):
        overall=z.sum()/mass.sum()
        err=np.linalg.norm(z-mass*overall)*np.sqrt(39/38)/mass.sum()
        ti=overall+np.asarray([-1,1])*t.ppf(.975,38)*err
        faces=np.asarray([z[f==h].sum()/mass[f==h].sum() for h in range(1,6)])
        fi=faces.mean()+np.asarray([-1,1])*t.ppf(.975,4)*faces.std(ddof=1)/np.sqrt(5.)
        return dict(value=overall,task_se=err,task_interval=ti.tolist(),fold_values=faces.tolist(),fold_mean=faces.mean(),fold_interval=fi.tolist())
    K,N,L,P,K5,Ko,K3,N3=x[:,4:].T
    out=dict(K=row(K),N=row(N),L=row(L),L_pregrasp_retry_only=row(P),K_minus_L=row(K-L),
        G=row(K-N),three_actions=dict(K=row(K3),N=row(N3),G=row(K3-N3)),
        usual_practice=dict(K=row(Ko),G=row(Ko-N)),version_5=dict(K=row(K5),G=row(K5-N)))
    eps=1e-12
    def limits(k):return np.vstack([out[k]['task_interval'],out[k]['fold_interval']])
    lo,hi=limits('G').T
    claim='undecided'
    if data['finite']>=23:
        if min(lo)>eps and sum(u>eps for u in out['G']['fold_values'])>=4:claim='repeated'
        elif max(hi)<.03-eps:claim='not repeated'
    out['verdict']=claim
    out['table_allowed']=bool(max(limits('K_minus_L')[:,1])<.02-eps and min(limits('K')[:,0])>eps)
    return out
if __name__=='__main__':
    e=Path(__file__).resolve().parents[1]/'evidence'
    (e/'familiarity_results.json').write_text(json.dumps(run(json.loads((e/'familiarity_bins.json').read_text())),allow_nan=False,indent=1))
