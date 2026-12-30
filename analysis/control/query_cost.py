"""Reproduce timing quantiles and verify pooled counts from anonymous integer histograms."""
import numpy as np,json
from pathlib import Path
def run(data):
    z={};values={}
    for name,n,k in [('known',1024,341),('new',384,131),('all',1408,472)]:
        vals={};result={}
        for lab,x in data[name].items():
            a=np.asarray(x);assert a.dtype.kind in 'iu' and a.shape[1]==2
            assert (a[:,1]>0).all() and (np.diff(a[:,0])>0).all()
            arr=np.repeat(a[:,0],a[:,1]);vals[lab]=arr
            result[lab]=[len(arr),int(arr.sum()),float(np.median(arr)),float(np.percentile(arr,95))]
            if name=='all':assert np.array_equal(np.sort(np.r_[values['known'][lab],values['new'][lab]]),arr)
        num=int(sum(vals['times']))
        assert max(vals['times'])<=3 and len(vals['times'])==n
        assert len(vals['act_index'])==n and np.count_nonzero(vals['act_index'])==len(vals['acted_ms'])==k
        assert num==len(vals['continue_ms'])+k
        assert len(vals['sup_steps'])==len(vals['plain_ms'])==len(vals['sup_ms'])==n
        assert sum(vals['extra_ms'])==sum(vals['sup_ms'])-sum(vals['plain_ms'])
        assert sum(vals['query_total_ms'])==sum(vals['wall_s'])
        assert np.array_equal(np.sort(np.r_[vals['continue_ms'],vals['acted_ms']]),vals['wall_s'])
        assert all(len(vals[t])==num for t in ('latency_s','t_candidates_s','t_vpg_s'))
        z[name]=result;values[name]=vals
    return z
if __name__=='__main__':
    p=Path(__file__).resolve().parents[1]/'evidence'
    (p/'query_cost_results.json').write_text(json.dumps(run(json.loads((p/'query_cost_bins.json').read_text())),indent=1,allow_nan=False))
