"""Check consistency of pooled estimates with fold, seed, action, stall and perturbation summaries."""
from pathlib import Path as P
import json,math,collections
def run(bins,primary):
    D=primary['all']
    assert set(bins)=={f'f{f}_s{s}' for f in range(2,6) for s in range(3)}
    z={};arms=['reference','p1']
    for arm in arms:
        by={k:collections.defaultdict(lambda:[0,0.,0.]) for k in ['action','stalled','perturbation']}
        seeds=[[0,0,0.,0.] for _ in range(3)];runs={}
        for id,ab in bins.items():
            assert len(ab)==2 and ab['reference']['trunks']==ab['p1']['trunks']
            k=int(id[-1]);v=ab[arm];cut=float(v['cut'])
            n=0;w=g=0.
            for a,b,c,count,p,x in v['cells']:
                assert b in ('stalled','not stalled') and int(count)==count>0 and abs(x)<=p+1e-10
                n+=count;w+=p;g+=x
                for what,key in zip(by,[a,b,c]):
                    values=by[what][key]
                    values[0]+=count;values[1]+=p/12;values[2]+=x/12
            assert n<=v['trunks'] and w<=1+1e-10 and (cut<math.inf or n==0)
            runs[id]=[int(cut<math.inf),n,w,g]
            for i,x in enumerate([int(cut<math.inf),n,w/4,g/4]):seeds[k][i]+=x
        assert sum(s[0] for s in seeds)==D['finite_tau'][arm]
        assert sum(s[1] for s in seeds)==D['contributions'][arm]['raw']
        for table in by.values():
            assert sum(r[0] for r in table.values())==sum(s[1] for s in seeds)
            assert abs(sum(r[2] for r in table.values())-D[arm+'_gain'][0])<1e-9
        assert abs(sum(s[2] for s in seeds)/3-D['contributions'][arm]['firing'][0])<1e-9
        assert abs(sum(s[3] for s in seeds)/3-D[arm+'_gain'][0])<1e-9
        z[arm]=dict(by=by,seeds=seeds,runs=runs)
    z['paired_by_seed']=[x[-1]-y[-1] for x,y in zip(z['p1']['seeds'],z['reference']['seeds'])]
    assert abs(sum(z['paired_by_seed'])/3-D['difference'][0])<1e-9
    return z
if __name__=='__main__':
    p=P(__file__).resolve().parents[1]/'evidence'
    z=run(*[json.loads((p/(k+'.json')).read_text()) for k in ['object_profiles_bins','object_expected']])
    (p/'object_profiles_results.json').write_text(json.dumps(z,allow_nan=False,indent=1))
