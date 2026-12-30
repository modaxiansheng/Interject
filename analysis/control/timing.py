"""Compare observable stalls with ordinary checks across tasks at matched times."""
from pathlib import Path
import json
from collections import defaultdict
import numpy as np
from scipy.stats import t

def summarize(bybench):
    out={}
    for benchmark,cells in bybench.items():
        # Task, horizon, step, grid marker, stall flag, count, mass, successes C and R
        group=defaultdict(lambda:np.zeros((2,4)))
        same=defaultdict(lambda:np.zeros((2,4)))
        original=np.zeros((2,4))
        assert len({tuple(row[:5]) for row in cells})==len(cells)
        for key,cap,step,grid,stall,*v in cells:
            assert 0<step<cap and grid+stall>=1 and v[0]>0 and v[1]>0
            assert 0<=v[2]<=v[1]+1e-8 and 0<=v[3]<=v[1]+1e-8
            group[key][stall]+=v
            if grid:same[key,cap,step][stall]+=v
            original[stall if benchmark=='RT' else 1-grid]+=v
        def rates(x):
            assert (x[:,1]>0).all()
            z=100*x[:,2:]/x[:,1:2]
            return np.column_stack([z,z[:,1]-z[:,0]])
        def paired(src):
            tbl=defaultdict(list)
            num=np.zeros(2)
            for k,x in src.items():
                if min(x[:,1])<=0:continue
                task=k if isinstance(k,int) else k[0]
                tbl[task].append(rates(x))
                num+=x[:,0]
            n=len(tbl)
            assert n>=1
            z=np.stack([np.mean(arr,axis=0) for _,arr in sorted(tbl.items())])
            diff=z[:,1,:]-z[:,0,:]
            assert np.allclose(diff[:,1]-diff[:,0],diff[:,2])
            def descript(y):
                mu=float(y.mean());q={'estimate':mu}
                if n>=10:
                    m=t.ppf(.975,n-1)*y.std(ddof=1)/np.sqrt(n)
                    q['ci']=[mu-m,mu+m]
                if n>1:
                    l=(y.sum()-y)/(n-1)
                    q['loo']=[float(l.min()),float(l.max())]
                q['signs']=[int(np.sum(y>1e-8)),int(np.sum(np.abs(y)<=1e-8)),int(np.sum(y< -1e-8))]
                return q
            return {'tasks':n,'matched_cells':sum(map(len,tbl.values())),'checks':num.astype(int).tolist(),
                    'values':z.mean(axis=0).tolist(),'change':{k:descript(y) for k,y in zip(('continue','retry','effect'),diff.T)}}
        flag=sum(group.values())
        assert np.allclose(flag.sum(0),original.sum(0))
        matched_tasks={k[0] for k,x in same.items() if min(x[:,1])>0}
        subset={k:a for k,a in group.items() if k in matched_tasks}
        grid={k:sum(v for t,v in same.items() if t[0]==k) for k in matched_tasks}
        out[benchmark]=dict(same_tasks=paired(subset),same_tasks_grid=paired(grid),original=rates(original).tolist(),flag=rates(flag).tolist(),counts=flag[:,0].astype(int).tolist(),
                            by_task=paired(group),by_task_and_time=paired(same))
    return out
if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'evidence'
    y=summarize(json.loads((root/'timing_bins.json').read_text()))
    (root/'timing_results.json').write_text(json.dumps(y,allow_nan=False))
