"""Exploratory comparison on the 816 checkpoints supporting both motions."""
import numpy as np,json
from pathlib import Path as P
def summary(data):
 out={}
 steps,reached,amount,n=np.array(data['motion']).T
 assert n.sum()==1752
 out['motion']=dict(reached=int(reached@n),attempted=int(n.sum()),height_cm=float(np.median(np.repeat(amount,n))/100),
                    steps=np.percentile(np.repeat(steps,n),[10,50,90]).tolist())
 out['repeat_agree']=data['trunks']['00']+data['trunks']['11']
 assert sum(data['trunks'].values())==360
 for g in ('official','extended'):
  cells=np.asarray(data[g])
  assert cells.shape==(40,7) and sum(cells[:,0])==816
  boot=np.random.default_rng(20261226).multinomial(40,[1/40]*40,5000)
  a=np.vstack([np.ones(40),boot])@cells
  def ci(u):
   assert np.isfinite(u).all()
   return (100*np.array([u[0],*np.percentile(u[1:],[2.5,97.5])])).tolist()
  y={};b={}
  for k,i in [('pregrasp',0),('lift',1)]:
   gain=a[:,2+i]/a[:,1]
   cost=a[:,5+i]/a[:,4]
   q=np.where(gain<=0,1,np.where(cost<=0,0,cost/np.maximum(cost+gain,1.e-12)))
   b[k]={'gain':gain,'cost':cost,'precision':q}
   y[k]={v:ci(w) for v,w in b[k].items()}
   y[k]['endpoint_samples']=int(np.sum(q[1:]==1))
  y['difference']={v:ci(b['pregrasp'][v]-b['lift'][v]) for v in b['lift']}
  out[g]=y
 return out
if __name__=='__main__':
 e=P(__file__).resolve().parents[1]/'evidence'
 (e/'liftpair_results.json').write_text(json.dumps(summary(json.loads((e/'liftpair_bins.json').read_text())),allow_nan=False))
