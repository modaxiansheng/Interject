"""RoboTwin replay attribution using the two ordered continuations of every checkpoint."""
import json,numpy as np
from pathlib import Path
def reconstruct(data,summary):
    assert set(data)=={'retry','vpregrasp'}
    n=39
    draws=np.random.default_rng(20261226).multinomial(n,[1/n]*n,20000)
    w=np.vstack([np.ones(n),draws])
    def q(g,l):
        return np.where(g<=0,1.,np.where(l<=0,0.,l/np.maximum(g+l,1.e-14)))
    def iv(x):
        return [round(100*u,5) for u in (x[0],*np.quantile(x[1:],[.025,.975]))]
    out={}
    for a,items in data.items():
        assert len(items)==n
        sums=np.zeros((n,9))
        for task,cell in enumerate(items):
            for label,(num,wt) in cell.items():
                assert len(label)==4 and set(label)<={'0','1'} and wt>0 and num>=1
                c=list(map(int,label[:2]));other=list(map(int,label[2:]))
                for i,j in [(0,1),(1,0)]:
                    failed=1-c[i]
                    delta=other[j]-c[j]
                    sums[task]+=np.array([num,wt,wt*failed,wt*failed*c[j],wt*failed*delta,
                                         -wt*c[i]*delta,wt*failed*other[j],
                                         wt*c[i]*(1-other[j]),wt*delta])*.5
        assert np.allclose(np.array(summary['tables']['tasks'][a+'_single']),
                           np.c_[sums[:,0],sums[:,4],sums[:,2],sums[:,5],sums[:,1]-sums[:,2]],atol=1e-10,rtol=1e-10)
        count,total,failed,flip,gain,loss,apparent_gain,apparent_loss,net=(w@sums).T
        passed=total-failed
        assert (passed>0).all() and (failed>0).all()
        assert np.allclose(apparent_gain-gain,flip) and np.allclose(apparent_loss-loss,flip)
        assert np.allclose(net,gain-loss) and np.allclose(net,apparent_gain-apparent_loss)
        gain/=failed;loss/=passed;apparent_gain/=failed;apparent_loss/=passed
        corrected=q(gain,loss);raw=q(apparent_gain,apparent_loss)
        measures=dict(p=failed/total,flip=flip/total,g=gain,cost=loss,raw_g=apparent_gain,raw_cost=apparent_loss,
                      break_even=corrected,raw_break_even=raw,change=corrected-raw,artifact_gain=flip/failed,
                      artifact_cost=flip/passed,net=net/total)
        assert all(np.all(np.isfinite(v)) for v in measures.values())
        out[a]={k:iv(x) for k,x in measures.items()}
        out[a]['n']=int(count[0])
    return out
if __name__=='__main__':
    e=Path(__file__).resolve().parents[1]/'evidence'
    z=reconstruct(*(json.loads((e/(s+'_bins.json')).read_text()) for s in ['replay_rt','robotwin']))
    (e/'replay_rt_results.json').write_text(json.dumps(z,indent=2,allow_nan=False))
