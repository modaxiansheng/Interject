"""Descriptive disaggregation of the first-stall rule on each complete benchmark."""
from pathlib import Path
import json,numpy as np
def run(b,bins,paired):
    key={'LP':'stall_retry','RC':'stall_retry_any','RT':'stall'}[b]
    expected={'LP':dict(lan=8,object=8,swap=8,task=8),
              'RC':dict(atomic_seen=18,composite_seen=16,composite_unseen=16),
              'RT':dict(clean=10,rand=10)}[b]
    size={'LP':50,'RT':100,'RC':50}[b]
    base=np.asarray(paired['fresh_to_'+key])
    assert set(bins)==set(expected)
    assert base.shape==({'LP':8,'RC':50,'RT':10}[b],8)
    assert np.array_equal(np.array(list(bins.values())).sum(0),base)
    out={}
    for tag,n in expected.items():
        raw=np.array(bins[tag])
        assert raw.shape==base.shape and raw.dtype.kind in 'ui' and (raw>=0).all()
        x=raw[raw.sum(1)>0]
        assert len(x)==n and (x.sum(1)==size).all()
        reset=int(x[:,4:].sum())
        m=x[:,:4]+x[:,4:]
        equal0,up,down,equal1=[int(v) for v in m.sum(0)]
        delta=100*(up-down)/(n*size)
        assert abs(delta-(100*(m[:,1]-m[:,2])/size).mean())<1.e-10
        out[tag]=dict(tasks=n,N=n*size,plain=down+equal1,stall=up+equal1,
                      up=up,down=down,retry=reset,delta=delta)
    return out
if __name__=='__main__':
    e=Path(__file__).resolve().parents[1]/'evidence'
    for f in sorted(e.glob('strata_*_bins.json')):
        b=f.stem.split('_')[1]
        v=run(b,json.loads(f.read_text()),json.loads((e/('paired_'+b+'_bins.json')).read_text()))
        (e/('strata_'+b+'_results.json')).write_text(json.dumps(v,indent=2,allow_nan=False))
