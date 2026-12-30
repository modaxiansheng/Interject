"""The fixed threshold rules, vectorised: first checkpoint above tau; tau = largest trunk-bootstrap 5% bound (500 draws) if > 0, else inf."""
import numpy as np
def BOOT(rng,n,nb=500): return rng.multinomial(n,np.full(n,1/n),nb).astype(np.float32)
def first_gain(mg,dv,t):
    a=mg>t; f=a.argmax(1); an=a.any(1); return np.where(an,dv[np.arange(len(a)),f],0.),an
def find_tau(mg,dv,w,C,maxc=0):
    c=np.unique(mg[mg>-np.inf]); c=np.r_[-np.inf,c]
    if maxc and len(c)>maxc: c=c[np.unique(np.linspace(0,len(c)-1,maxc).astype(int))]
    a=mg[:,:,None]>c; f=a.argmax(1); g=np.where(a.any(1),np.take_along_axis(dv,f,1),0.)*w[:,None]
    nz=np.abs(g).sum(1)>0
    if not nz.any(): return np.inf,0.
    V=C[:,nz]@g[nz].astype(np.float32); k=int(.05*len(C)); lo=np.partition(V,k,0)[k]; i=int(lo.argmax()); return (c[i],lo[i]) if lo[i]>1e-9 else (np.inf,0.)
