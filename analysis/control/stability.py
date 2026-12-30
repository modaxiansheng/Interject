"""Exploratory checks on two finished benchmarks. Do the two outcome groupings
agree? On the selected four-repeat subset, do unused runs corroborate the ordering?
All motion contrasts compare the same eligible checkpoints."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t as student
root=Path(__file__).resolve().parents[1]/'evidence'
data=json.loads((root/'check_bins.json').read_text())
def cells(bench,arm,group,subset,score):
    d=data[bench];ts=d['bins']
    out=np.zeros((len(ts),6)); n=0
    wt=(.4112/(d['trunks']-d['trunk_successes']),.5888/d['trunk_successes']) if bench=='LP' else (1.,1/.34)
    for t,tab in enumerate(ts):
        for code,k in tab.items():
            valid='-' not in code[9:11]
            if (arm!='retry' or subset!='all') and not valid:continue
            if subset=='four' and '-' in code: continue
            n+=k;z=int(code[0]);w=wt[z]*k
            def y(a,j):
                return int(code[1+4*a+j])
            for i in (0,1):
                label=y(0,i+2 if score=='late' else i)
                if group=='agree' and z!=label:continue
                js={'cross':[1-i],'unused':[2,3],'late':[3-i]}[score]
                a,b={'retry':(1,0),'pregrasp':(2,0),'difference':(2,1)}[arm]
                delta=sum(y(a,j)-y(b,j) for j in js)/len(js)
                out[t,3*label:3*label+3]+=[k/2,w/2,w*delta/2]
    return out,n
def summarize(bench,arm,group,subset,score,draws):
    z,n=cells(bench,arm,group,subset,score)
    a,b=z[:,1]>0,z[:,4]>0
    keep=a|b;m=int(min(a.sum(),b.sum()))
    assert m>=2
    def estimate(u):
        with np.errstate(divide='ignore',invalid='ignore'):
            g=u[...,2]/u[...,1]; l=-u[...,5]/u[...,4]
        return np.stack([g,l,l-g],axis=-1)
    point=estimate(z.sum(0))
    omit=estimate(z.sum(0)-z[keep])
    assert np.isfinite(omit).all()
    half=student.ppf(.975,m-1)*np.sqrt((keep.sum()-1)/keep.sum()*np.sum((omit-omit.mean(0))**2,axis=0))
    boot=estimate(draws@z)
    def j(y):return np.round(100*np.asarray(y),5).tolist()
    return dict(n=n,tasks=[int(a.sum()),int(b.sum())],point=j(point),jack=j([point-half,point+half]),boot=j(np.nanpercentile(boot,[2.5,97.5],axis=0)),leave_one_out=j([omit.min(0),omit.max(0)]))
def run():
    out={}
    for bench,d in data.items():
        num=len(d['bins']);draws=np.random.default_rng(20261226).multinomial(num,[1/num]*num,20000)
        out[bench]={}
        for group in ['agree','single']:
            for arm in ['retry','pregrasp','difference']:
                if bench=='RC' and arm!='retry':continue
                name=arm+'_'+group
                x=summarize(bench,arm,group,'all','cross',draws)
                out[bench][name]=x
                print(bench,name,x['n'],x['tasks'],np.round(x['point'],2),'jack gap',np.round(np.array(x['jack'])[:,2],2),'boot gain',np.round(np.array(x['boot'])[:,0],2))
        if bench=='LP':
            for score in ['cross','unused','late']:
                x=summarize(bench,'difference','single','four',score,draws)
                out[bench]['topup_'+score]=x
                print(bench,score,x['n'],x['tasks'],np.round(x['point'],2),'boot gain',np.round(np.array(x['boot'])[:,0],2))
    ref=out['LP']
    for name,expected in [('pregrasp_agree',[10.7,39.1,28.4]),('pregrasp_single',[9.0,38.3,29.4]),('retry_agree',[2.6,42.2,39.6]),('retry_single',[.5,41.8,41.3])]:
        assert np.allclose(ref[name]['point'],expected,atol=.051)
    assert np.isclose(ref['difference_single']['point'][0],8.4,atol=.05)
    (root/'stability_results.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':run()
