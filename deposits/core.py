import numpy as np
from scipy import stats
from scipy.optimize import linprog
def pin(y,q,tau): 
    u=y-q; return u*(tau-(u<0))
def kup(v,p):
    n,x=len(v),int(v.sum())
    f=lambda a,b:a*np.log(b) if a>0 else 0.
    lr=-2*(f(x,p)+f(n-x,1-p)-f(x,x/n)-f(n-x,1-x/n)); return 1-stats.chi2.cdf(lr,1),lr
def dm(d,lags=10):
    d=np.asarray(d);n=len(d);e=d-d.mean();s=(e@e)/n
    for l in range(1,lags+1): s+=2*(1-l/(lags+1))*(e[l:]@e[:-l])/n
    return d.mean()/np.sqrt(s/n)
def dual(X,y,w,q):
    n=len(y);Z=np.column_stack([np.ones(n),X])
    r=linprog(-y,A_eq=Z.T,b_eq=(1-q)*(Z.T@w),bounds=np.column_stack([np.zeros(n),w]),method='highs')
    return -r.eqlin.marginals
