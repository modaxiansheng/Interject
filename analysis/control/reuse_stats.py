"""Quantify the effect of substituting the grouping run for the scoring run.
The task is the resampling unit. Loss is positive when intervening causes harm.
"""
from pathlib import Path
import json, numpy as np
root=Path(__file__).resolve().parents[1]
r=json.loads((root/'evidence/reuse_agg.json').read_text())
assert r['columns']=='n mass failure_mass flip_mass gain_numer cost_numer raw_gain_numer raw_cost_numer net_numer'.split()
def q(g,l):
 return np.where(g<=0,1.,np.where(l<=0,0.,l/np.maximum(l+g,1e-14)))
def calc(z):
 assert np.allclose(z[:,6]-z[:,4],z[:,3]) and np.allclose(z[:,7]-z[:,5],z[:,3])
 n,t,f,m,g,l,b,k,delta=z.T
 assert np.allclose(g-l,delta) and np.allclose(b-k,delta)
 assert (f>0).all() and (f<t).all()
 p=f/t;mu=m/t;g=g/f;l=l/(t-f);b=b/f;k=k/(t-f)
 correct=q(g,l);naive=q(b,k)
 assert np.allclose(b-g,mu/p) and np.allclose(k-l,mu/(1-p))
 assert np.allclose(p*b-(1-p)*k,p*g-(1-p)*l)
 valid=(g>0)&(l>0)&(mu>0)
 w=(g+l)[valid]/((g+l+mu/(p*(1-p)))[valid])
 assert np.allclose(naive[valid],w*correct[valid]+(1-w)*p[valid])
 return dict(p=p,flip=mu,g=g,cost=l,raw_g=b,raw_cost=k,break_even=correct,raw_break_even=naive,change=correct-naive,artifact_gain=b-g,artifact_cost=k-l,net=delta/t)
def ci(x):
 assert np.isfinite(x).all()
 return [round(100*y,5) for y in (x[0],*np.percentile(x[1:],[2.5,97.5]))]
def run():
 out=dict(seed=20261226,resamples=20000,group='task',units='percentage points, point and paired percentile endpoints')
 expected={'LP':{'pregrasp':(9.0,38.3),'retry':(.5,41.8),'subgoal':(1.1,4.),'rephrase':(.6,.4)},'RC':{'retry':(2.1,29.2),'subgoal':(1.,14.6),'rephrase':(2.9,5.1)}}
 for name,t in [('LP',40),('RC',73)]:
  m=np.vstack([np.ones(t),np.random.default_rng(20261226).multinomial(t,[1/t]*t,20000)])
  out[name]={}
  for arm,v in r[name].items():
   a=np.array(v)
   assert len(a)==t and (a[:,0]>=0).all()
   x=calc(m@a)
   assert max(abs(100*x[k][0]-v0) for k,v0 in zip(('g','cost'),expected[name][arm]))<.055,(name,arm,x['g'][0],x['cost'][0])
   y={k:ci(v) for k,v in x.items()};y['n']=int(a[:,0].sum())
   out[name][arm]=y
   print(name,arm,*(round(y[k][0],1) for k in ['p','flip','raw_g','g','raw_cost','cost','raw_break_even','break_even']),[round(i,1) for i in y['change']])
 (root/'evidence/reuse_results.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':run()
