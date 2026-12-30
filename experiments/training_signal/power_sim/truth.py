"""Truth model of the simulation: latent checkpoint classes; within a class each arm has its own distribution of the success probability p on a grid (EM on all repeats). Posterior draws of p per action.
Run as a script it checks the model: predicted repeat disagreement and cross-estimates per checkpoint / per episode, against the real ones."""
import numpy as np
from common import *
G=np.array([.002,.03,.1,.25,.5,.75,.9,.97,.998])
def fit(cnt,nr,m,arm,C=10,it=300,seed=0,sm=.02):
    r=np.random.default_rng(seed); st=m[...,0]; c=cnt[st]; N=nr[st]; mm=m[st]; A=np.where(mm,arm[st],0); n=len(c)
    L=np.exp(c[...,None]*np.log(G)+(N-c)[...,None]*np.log(1-G)); L[~mm]=1
    pi=np.full(C,1/C); F=r.dirichlet(np.full(len(G),.5),size=(C,5))
    for _ in range(it):
        q=np.einsum("nkg,zkng->nkz",L,F[:,A].transpose(0,2,1,3)); q=np.where(mm[...,None],q,1); lq=np.log(pi)+np.log(q).sum(1); mx=lq.max(1,keepdims=True); ll=(mx[:,0]+np.log(np.exp(lq-mx).sum(1))).sum(); z=np.exp(lq-mx); z/=z.sum(1,keepdims=True)
        F2=np.full_like(F,sm)
        for a in range(5):
            sel=(A==a)&mm; i,k=np.where(sel); LL=L[i,k]; q_=LL@F[:,a].T; R=(z[i]/q_)[:,:,None]*LL[:,None,:]*F[None,:,a]; F2[:,a]+=R.sum(0)
        F=F2/F2.sum(-1,keepdims=True); pi=z.mean(0)
    return pi,F,z,ll,L,A,mm,st
def sampler(fitres,shape):
    pi,F,z,ll,L,A,mm,st=fitres; cz=z.cumsum(1); W=L[:,None]*F[:,A].transpose(1,0,2,3); W/=W.sum(-1,keepdims=True); CW=W.cumsum(-1)
    def draw(rng):
        n=len(z); k=np.minimum((rng.random((n,1))>cz).sum(1),z.shape[1]-1); g=np.minimum((rng.random((n,K,1))>CW[np.arange(n),k]).sum(-1),len(G)-1); p=np.zeros(shape); p[st]=G[g]; return p
    return draw
def cross(y,m,T="ep"):
    r=[]
    for i in (0,1):
        a=np.where(m,y[...,i]-y[...,i][...,:1],-9); b=y[...,1-i]-y[...,1-i][...,:1]; ax=(-1,-2) if T=="ep" else (-1,); mx=a.max(ax,keepdims=True); s=(a==mx)&m
        mm=mx.reshape(mx.shape[0],-1); v=(s*b).sum(ax)/np.maximum(s.sum(ax),1); r.append(np.where(mm[:,0] >0,v,0) if T=="ep" else np.where(mm>0,v,0).sum(1))
    return (r[0]+r[1])/2
if __name__=="__main__":
    D=load(); O,m,arm,ok,sp=D["O"],D["m"],D["arm"],D["ok"],D["sp"]; ho=sp=="test_unseen"; al=np.ones(len(ok),bool); rng=np.random.default_rng(1)
    S=O.sum(-1); N2=D["N2"]; X2=D["X2"]
    # direct check with the extra repeats: differences seen in repeats 0,1 against the difference in repeats 2,3 (both actions have extras)
    d=(S-S[...,:1])/2; e=X2/np.maximum(N2,1); de=e-e[...,:1]; h=m&(N2>0)&(N2[...,:1]>0); h[...,0]=False
    for v in (-1,-.5,0,.5,1): q=h&(d==v); print("diff in repeats 0,1 = %+.1f: pairs %d, mean diff in repeats 2,3 %+.3f"%(v,q.sum(),de[q].mean() if q.any() else np.nan))
    for C in (1,4,8,12):
        f=max((fit(S,np.where(m,2,0),m,arm,C,200,s) for s in range(2)),key=lambda f:f[3]); dr=sampler(f,m.shape); res=[]
        for _ in range(60):
            p=dr(rng); y=rng.binomial(1,p[...,None],p.shape+(2,)); pd=np.where(m,p-p[...,:1],-9); o=[np.mean(y[...,0][m]!=y[...,1][m])]
            for idx,base in ((ho,.52),(al,.5888)):
                w=weights(ok[idx],base); ns=m[...,0].sum(1)[idx]; o+= [(w*cross(y,m,"st")[idx]).sum()/(w*ns).sum(),(w*cross(y,m)[idx]).sum(),(w*np.where(m[...,0],np.maximum(pd.max(-1),0),0).sum(1)[idx]).sum()/(w*ns).sum(),(w*np.maximum(pd.max((-1,-2)),0)[idx]).sum()]
            res.append(o)
        a=100*np.mean(res,0); print("classes",C,"loglik %.0f"%f[3],"disagree %.1f |"%a[0],"8: cross/ckpt %.1f cross/ep %.1f oracle/ckpt %.1f oracle/ep %.1f |"%tuple(a[1:5]),"40: %.1f %.1f %.1f %.1f"%tuple(a[5:]))
    print("REAL disagree 5.3 | 8: cross/ckpt 5.1 cross/ep 9.7 | 40: 5.2 8.7")
