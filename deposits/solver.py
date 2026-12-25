import numpy as np
from numba import njit
@njit
def wselect(t,w,k,target):
    lo,hi=0,len(t);acc=0.
    while hi-lo>1:
        a,b,c=t[lo],t[(lo+hi)//2],t[hi-1];p=max(min(a,b),min(max(a,b),c));i,j,m=lo,lo,hi;s=0.;e=0.
        while j<m:
            if t[j]<p:
                s+=w[j];t[i],t[j]=t[j],t[i];w[i],w[j]=w[j],w[i];k[i],k[j]=k[j],k[i];i+=1;j+=1
            elif t[j]>p:
                m-=1;t[m],t[j]=t[j],t[m];w[m],w[j]=w[j],w[m];k[m],k[j]=k[j],k[m]
            else: e+=w[j];j+=1
        if acc+s>=target and i>lo: hi=i
        elif acc+s+e>=target or m==hi: return p,k[i]
        else: acc+=s+e;lo=m
    return t[lo],k[lo]
@njit
def edge(X,y,w,tau,g0,B,iters):
    n,p=X.shape;t=np.empty(n);v=np.empty(n);k=np.empty(n,np.int64);r=np.empty(n);u=np.empty(n)
    for it in range(iters):
        D=np.linalg.inv(X[B]);b=D@y[B];G=g0.copy();base=np.zeros(n,np.bool_)
        for j in B: base[j]=True
        for i in range(n):
            a=y[i]
            for c in range(p): a-=X[i,c]*b[c]
            r[i]=0. if base[i] else a
            if not base[i]:
                q=w[i]*(tau if a>0 else tau-1)
                for c in range(p): G[c]+=q*X[i,c]
        best=-1e-10*w.sum();J=-1;S=1.
        for j in range(p):
            a=0.
            for c in range(p): a+=G[c]*D[c,j]
            for s in (-1.,1.):
                f=-s*a+w[B[j]]*(tau if s<0 else 1-tau)
                if f<best: best=f;J=j;S=s
        if J<0: return b,B,True
        m=0
        for i in range(n):
            if base[i]: continue
            a=0.
            for c in range(p): a+=X[i,c]*D[c,J]*S
            if a*r[i]>0: t[m]=r[i]/a;v[m]=w[i]*abs(a);k[m]=i;m+=1
        if m==0: return b,B,False
        B[J]=wselect(t[:m],v[:m],k[:m],-best)[1]
    return b,B,False
def start(X):
    B=[];R=X.copy()
    for _ in range(X.shape[1]):
        i=int(np.argmax((R*R).sum(1)));q=R[i]/np.linalg.norm(R[i]);B.append(i);R=R-np.outer(R@q,q)
    return np.array(B)
def solve(X,y,w,tau,g0):
    n,p=X.shape;y=y+1e-7*np.random.default_rng(0).standard_normal(n)
    if n>4000:
        s=np.random.default_rng(1).choice(n,2000,replace=False);B=s[solve(X[s],y[s],w[s],tau,g0*2000/n)[1]]
    else: B=start(X)
    b,B,ok=edge(X,y,w,tau,g0,B.copy(),2000)
    return b,B,ok
def rq(X,y,w,tau,hi):
    X=np.ascontiguousarray(X,float);y=np.asarray(y,float);w=np.asarray(w,float);m=np.abs(X).max(0);X=X/m;k=hi.copy()
    for _ in range(50):
        l=~k;g0=(tau-1)*(w[l]@X[l]);b,_,ok=solve(X[k],y[k],w[k],tau,g0);bad=l&(y>X@b) if ok else l
        if not bad.any():
            if not ok: raise ValueError('no optimum found')
            return b/m
        k|=bad
    raise ValueError('screening did not settle')
