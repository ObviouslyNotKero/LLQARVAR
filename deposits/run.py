import os,sys,glob,warnings
HERE=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[HERE,os.path.dirname(HERE)];os.chdir(HERE);warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from core import pin,kup,dm
from solver import rq
DEAL='211 215 216 217 221 222 223 224 230 235 240 260 350 360 712 713 722 724 810 811 812 820 830'.split()
CHARTER='110 150 410 420 430 440'.split()
EDGES=[-np.inf,-10,-5,-2,0,2,5,10,np.inf]
def filings():
    x=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('raw/fin_*'))],ignore_index=True)
    x['q']=pd.PeriodIndex(pd.to_datetime(x.REPDTE.astype(str)),freq='Q').astype('int64')
    return x
def events(codes=None,slack=7):
    h=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('raw/his_*'))],ignore_index=True)
    c=['CERT','ACQ_CERT','OUT_CERT','SUR_CERT'];u=['ACQ_UNINUM','OUT_UNINUM','FI_UNINUM']
    for k in c+u: h[k]=pd.to_numeric(h[k],errors='coerce').fillna(0).astype(int)
    m=h[(h.FI_UNINUM>0)&(h.CERT>0)&(h.FI_UNINUM!=17175)].drop_duplicates('FI_UNINUM').set_index('FI_UNINUM').CERT
    h=h[h.CHANGECODE.isin(codes or DEAL+CHARTER)];d=pd.to_datetime(h.EFFDATE)
    L=[h[k] for k in c]+[h[k].map(m) for k in u];o=[]
    for s in (-slack,0,slack):
        q=(d+pd.Timedelta(days=s)).dt.to_period('Q').astype('int64')
        o+=[pd.DataFrame(dict(CERT=v,q=q)) for v in L]
    o=pd.concat(o).dropna();return o[o.CERT>0].astype(int).drop_duplicates()
def panel():
    x=filings();E=events()
    P=lambda c:x.pivot(index='q',columns='CERT',values=c).astype(float)
    dep=P('DEP');dep=dep.where(dep>0);m=np.zeros(dep.shape,bool)
    e=E[E.CERT.isin(dep.columns)&E.q.isin(dep.index)];m[dep.index.get_indexer(e.q),dep.columns.get_indexer(e.CERT)]=True;bad=pd.DataFrame(m,dep.index,dep.columns)
    g=100*(dep/dep.shift(1)-1);gc=g.where(~bad).clip(-50,50)
    vol=np.sqrt((gc**2).rolling(8,min_periods=4).mean())
    A=P('ASSET');U=P('DEPUNA')/P('DEPDOM');O=P('OFFDOM')
    d=dict(g=g,y=-g.shift(-1),vol=vol,dep=dep,asset=A,unins=U,off=O,offn=O.shift(-1),bad0=bad,bad1=bad.shift(-1,fill_value=True))
    z=pd.DataFrame({k:v.stack(future_stack=True) for k,v in d.items()}).dropna(subset=['g','y']).reset_index()
    z['tq']=z.q+1;z['clean']=~(z.bad0.astype(bool)|z.bad1.astype(bool))
    z.drop(columns=['bad0','bad1']).to_parquet('raw/panel.parquet');print(len(z),z.clean.mean(),z.CERT.nunique())
def load(clean=True,first='1996Q1',last='2015Q4'):
    z=pd.read_parquet('raw/panel.parquet');k=lambda s:pd.Period(s,freq='Q').ordinal
    z=z[(z.tq>=k(first))&(z.tq<=k(last))]
    return z[z.clean] if clean else z
T=np.array([.9,.95,.99,.995]);KEY=['g','vol','asset']
NAMES='FIXED LQR1 ABS1 QUAD1 BIN1 LGB1 LLQAR1 LQR3 ABS3 VOLSC BIN2 LGB3 LLQAR2'.split()
def prep(z,sub=0):
    z=z[(z.dep>=25e3)&z.vol.notna()&(z.asset>=sub)].copy();z['vol']=z.vol.clip(lower=.5);z['y']=z.y.clip(lower=-100);z['size']=np.log(z.asset);z['s1']=np.arcsinh(z.g/2);z['lv']=np.log(z.vol)
    return z.reset_index(drop=True)
def cells(Q,E): 
    return np.ravel_multi_index([np.searchsorted(e,q) for e,q in zip(E,Q)],[len(e)+1 for e in E])
def edges(v,k): return np.unique(np.quantile(v,np.arange(1,k)/k))
def above(Q,y,tau,k=(20,6)):
    c=cells(Q,[edges(q,j) for q,j in zip(Q,k)]);t=pd.Series(y).groupby(c).quantile(1-2.5*(1-tau));return y>t.reindex(c).values
def grow(g,how,lim): return np.arcsinh(g/2) if how=='asinh' else np.clip(g,*lim[how])
def design(z,kind,how,lim):
    x=grow(z.g.values,how,lim);c=[np.ones(len(z)),x]
    if kind[:3]=='ABS': c.append(np.abs(x))
    if kind[:4]=='QUAD': c.append(x**2)
    if kind[-1]=='3': c+=[z.vol.values,z['size'].values]
    return np.column_stack(c)
def linear(a,b,kind,how,taus):
    lim={'c1':np.quantile(a.g,[.01,.99]),'c2.5':np.quantile(a.g,[.025,.975])}
    X,Z=design(a,kind,how,lim),design(b,kind,how,lim);y=a.y.values;o=[]
    for t in taus: o.append(Z@rq(X,y,np.ones(len(y)),t,above([a.g.values,a.vol.values],y,t)))
    return np.column_stack(o)
def table(a,b,cols,k,taus):
    E=[edges(a[c],j) for c,j in zip(cols,k)];t=a.y.groupby(cells([a[c] for c in cols],E)).quantile(list(taus)).unstack()
    r=t.reindex(cells([b[c] for c in cols],E));return r.fillna(a.y.quantile(list(taus))).values
def gbm(a,b,cols,leaves,taus):
    import lightgbm as lgb;o=[]
    for t in taus:
        m=lgb.LGBMRegressor(objective='quantile',alpha=t,n_estimators=100,learning_rate=.1,max_bin=127,num_leaves=leaves,min_child_samples=500,n_jobs=1,verbose=-1,random_state=0).fit(a[cols].values,a.y.values)
        o.append(m.predict(b[cols].values))
    return np.column_stack(o)
def surface(a,cols,h,taus,floor=1000):
    from itertools import product
    S=a[cols].values;y=a.y.values;sd=S.std(0);P=[.001,.0025,.005,.01,.0175,.025,.0375,.05,.075,.1,.15,.2,.25,.3,.4,.5,.6,.7,.75,.8,.85,.9,.925,.95,.9625,.975,.9825,.99,.995,.9975,.999] if len(cols)==1 else [.001,.004,.01,.03,.06,.1,.175,.275,.4,.5,.6,.725,.825,.9,.94,.97,.99,.996,.999]
    G=[np.unique(np.quantile(S[:,j],P if j==0 else [.005,.02,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.98,.995])) for j in range(len(cols))]
    H=[above([S[:,j] for j in range(len(cols))],y,t) for t in taus];o=[];ne=[]
    for x0 in product(*G):
        c=h
        while True:
            U=(S-x0)/(c*sd);w=np.exp(-.5*(U**2).sum(1));n=w.sum()
            if n>=floor: break
            c*=1.25
        k=w>1e-4;X=np.column_stack([np.ones(k.sum()),U[k]]);ne.append(n)
        o.append([rq(X,y[k],w[k],t,u[k])[0] for t,u in zip(taus,H)])
    return G,np.array(o).reshape([len(g) for g in G]+[len(taus)]),np.array(ne).reshape([len(g) for g in G])
def read(G,V,b,cols):
    from scipy.interpolate import RegularGridInterpolator as R
    return R(G,V)(np.column_stack([np.clip(b[c],g[0],g[-1]) for c,g in zip(cols,G)]))
def local(a,b,cols,h,taus):
    G,V,n=surface(a,cols,h,taus);return read(G,V,b,cols)
def fit(name,a,b,p,taus=T):
    if name=='FIXED': return np.tile(np.quantile(a.y,taus),(len(b),1))
    if name=='VOLSC': return np.outer(b.vol,np.quantile(a.y/a.vol,taus))
    if name in('BIN1','BIN2'): return table(a,b,['g','vol'][:len(p)],p,taus)
    if name in('LGB1','LGB3'): return gbm(a,b,['g'] if name=='LGB1' else ['g','vol','size'],p,taus)
    if name=='LLQAR1': return local(a,b,['s1'],p,taus)
    if name=='LLQAR2': return local(a,b,['s1',p[0]],p[1],taus)
    return linear(a,b,name,p,taus)
GRID={'FIXED':[0],'VOLSC':[0],'BIN1':[[10],[20],[40],[80],[160],[320]],'BIN2':[[10,5],[20,5],[20,10],[40,10],[40,20]],'LGB1':[7,15,31],'LGB3':[7,15,31],'LLQAR1':[.1,.2,.35,.6],'LLQAR2':[[s,h] for s in ('lv','size') for h in (.1,.2,.35,.6)]}
for k in ('LQR1','ABS1','QUAD1','LQR3','ABS3'): GRID[k]=['c1','c2.5','asinh']
def tune(sub=0,budget=220):
    import json,time;t0=time.time();f=f'raw/tune_{sub}.json';D=json.load(open(f)) if os.path.exists(f) else {}
    z=prep(load(),int(sub));yr=1970+z.tq.values//4;todo=0
    for k in range(5):
        v=(yr>=1996+4*k)&(yr<2000+4*k);a,b=z[~v].reset_index(drop=True),z[v].reset_index(drop=True)
        for m in NAMES:
            for p in GRID[m]:
                q=f'{m}|{json.dumps(p)}|{k}'
                if q in D: continue
                if time.time()-t0>budget: todo+=1;continue
                D[q]=float(pin(b.y.values,fit(m,a,b,p,np.array([.99]))[:,0],.99).mean());json.dump(D,open(f,'w'))
    r=pd.Series(D);r.index=pd.MultiIndex.from_tuples([tuple(i.split('|')) for i in r.index]);r=r.unstack()
    r['mean']=r.mean(axis=1);r['vs_fixed_pct']=100*(r['mean']/r['mean']['FIXED'].iloc[0]-1);best={m:json.loads(r.loc[m]['mean'].idxmin()) for m in NAMES};json.dump(best,open(f'raw/pick_{sub}.json','w'));print('left',todo);print(r.round(4).to_string());print(best)
def test(sub=0,budget=225):
    import json,time;t0=time.time();P=json.load(open(f'raw/pick_{sub}.json'));z=prep(load(last='2026Q3'),int(sub));yr=1970+z.tq.values//4;os.makedirs('raw/pred',exist_ok=True);todo=0
    for Y in range(2016,2027):
        a,b=z[yr<Y].reset_index(drop=True),z[yr==Y].reset_index(drop=True)
        for m in NAMES:
            f=f'raw/pred/{sub}_{Y}_{m}.npy'
            if os.path.exists(f): continue
            if time.time()-t0>budget: todo+=1;continue
            np.save(f,np.maximum.accumulate(fit(m,a,b,P[m]),axis=1))
    print('left',todo,'rows',(yr>=2016).sum(),flush=True)
ROLE={**{m:'institutional' for m in ('FIXED','LQR1','LQR3')},**{m:'simple_baseline' for m in ('ABS1','QUAD1','BIN1','ABS3','VOLSC','BIN2')},**{m:'ml_baseline' for m in ('LGB1','LGB3')},'LLQAR1':'llqar','LLQAR2':'llqar_variant'}
TIER={m:'LQR3' if m in ('LQR3','ABS3','VOLSC','BIN2','LGB3','LLQAR2') else 'LQR1' for m in NAMES}
def preds(sub=0):
    z=prep(load(last='2026Q3'),int(sub));yr=1970+z.tq.values//4;z=z[yr>=2016].reset_index(drop=True);yr=1970+z.tq.values//4;Q={}
    for m in NAMES:
        q=np.empty((len(z),4))
        for Y in range(2016,2027): q[yr==Y]=np.load(f'raw/pred/{sub}_{Y}_{m}.npy')
        Q[m]=q
    return z,Q
def cover(v,c,q,p):
    from scipy import stats
    d=pd.DataFrame(dict(v=v.astype(int),c=c,q=q)).sort_values(['c','q']);k=((d.c==d.c.shift(1))&(d.q==d.q.shift(1)+1)).values;a,b=d.v.shift(1).values[k],d.v.values[k]
    f=lambda c,q:c*np.log(q) if c>0 else 0.;n=np.array([[((a==i)&(b==j)).sum() for j in (0,1)] for i in (0,1)]);r=n[:,1]/np.maximum(n.sum(1),1);u=n[:,1].sum()/n.sum()
    lr=-2*sum(f(n[i,0],1-u)+f(n[i,1],u)-f(n[i,0],1-r[i])-f(n[i,1],r[i]) for i in (0,1))
    return 1-stats.chi2.cdf(lr+kup(v,p)[1],2)
WM={}
def weights(n,B=2000):
    if n not in WM: WM[n]=np.random.default_rng(0).multinomial(n,np.ones(n)/n,B).astype(np.float32)
    return WM[n]
def boot(la,lb,key):
    k,u=pd.factorize(key);n=len(u);a,b=np.bincount(k,la,n),np.bincount(k,lb,n);W=weights(n)
    r=100*((W@a)/(W@b)-1);return 100*(a.sum()/b.sum()-1),*np.percentile(r,[2.5,97.5])
def score():
    o,pr,br,cu=[],[],[],[];D={s:preds(s) for s in (0,1000000)};qs=lambda s:pd.Period(s,freq='Q').ordinal
    import time;t0=time.time()
    for nm,sub,lo in (('all banks',0,0),('above $1bn, pooled model',0,1e6),('above $10bn, pooled model',0,1e7),('above $1bn, own model',1000000,0),('above $10bn, own model',1000000,1e7)):
        WM.clear();print(nm,round(time.time()-t0),flush=True);z,Q=D[sub];big=z.asset.values>=lo;yr=1970+z.tq.values//4
        for ex,w in (('2016Q1-2026Q3',yr>0),('2020',yr==2020),('2023',yr==2023),('2023Q1',z.tq.values==qs('2023Q1'))):
            k=big&w;y=z.y.values[k];tq=z.tq.values[k];c=z.CERT.values[k];N=len(np.unique(tq))
            for i,t in enumerate(T):
                L={m:pin(y,Q[m][k,i],t) for m in NAMES}
                for m in NAMES:
                    v=y>Q[m][k,i];r=TIER[m];d=pd.Series(L[m]-L[r]).groupby(tq).mean().values
                    note='';
                    if N>1:
                        F=boot(L[m],L['FIXED'],tq);note=f'vs FIXED {F[0]:.1f}% [{F[1]:.1f}, {F[2]:.1f}] by quarter'
                    o.append((ex,nm,m,ROLE[m],t,len(y),100*v.mean(),100*(1-t),kup(v,1-t)[0],cover(v,c,tq,1-t),L[m].mean(),100*(L[m].sum()/L[r].sum()-1),dm(d,4) if N>5 and m!=r else np.nan,(f'institutional = {r}; '+note).strip('; ')))
                    if m in ('LLQAR1','LLQAR2') and N>1:
                        for r in NAMES:
                            if r!=m: a=boot(L[m],L[r],tq);b=boot(L[m],L[r],c) if ex[:4]=='2016' else [np.nan]*3;pr.append((ex,nm,t,m,r,ROLE[r],TIER[m]==TIER[r],a[0],a[1],a[2],b[1],b[2]))
                if t==.99 and ex[:4]=='2016':
                    B=pd.cut(z.g.values[k],EDGES);kk=pd.factorize(tq)[0];W=weights(N)
                    for m in NAMES:
                        v=y>Q[m][k,i]
                        for j,b in enumerate(B.categories):
                            h=B.codes==j;n=np.bincount(kk[h],minlength=N);e=np.bincount(kk[h],v[h],N);r=100*(W@e)/np.maximum(W@n,1);br.append((nm,m,ROLE[m],str(b),h.sum(),100*v[h].mean(),*np.percentile(r,[2.5,97.5])))
                    if nm in ('all banks','above $1bn, own model'):
                        g=z.g.values[k];E=np.unique(np.quantile(g,np.r_[.0025,.005,.01,.02,.04,.07,np.arange(.1,1,.1),.93,.96,.98,.99,.995,.9975]));h=np.searchsorted(E,g)
                        for j in range(len(E)+1):
                            u=h==j;row=dict(dataset=nm,last_change_median=np.median(g[u]),n=u.sum(),actual_99=np.quantile(y[u],.99));row.update({m:Q[m][k,i][u].mean() for m in NAMES});cu.append(row)
    pd.DataFrame(o,columns='experiment,dataset,model,role,level,n_test,breach_pct,target_pct,kupiec_p,christoffersen_p,pinball,vs_institutional_pct,dm_t_vs_institutional,notes'.split(',')).round(5).to_csv('results.csv',index=False)
    pd.DataFrame(pr,columns='experiment,dataset,level,model,against,role,same_tier,diff_pct,quarter_lo,quarter_hi,bank_lo,bank_hi'.split(',')).round(3).to_csv('chart_pairs.csv',index=False)
    pd.DataFrame(br,columns='dataset,model,role,last_change_bucket,n,breach_pct,lo,hi'.split(',')).round(3).to_csv('chart_breach_by_bucket.csv',index=False)
    pd.DataFrame(cu).round(3).to_csv('chart_curve_99.csv',index=False)
def context():
    U=[]
    for w,a,b in (('train 1996-2015','1996Q1','2015Q4'),('test 2016-2026','2016Q1','2026Q3')):
        for c in (False,True):
            z=load(c,a,b);B=pd.cut(z.g,EDGES)
            for k,v in z.groupby(B): U.append((w,'after cleaning' if c else 'before cleaning',str(k),len(v),100*(v.y>3).mean(),100*(v.y>10).mean(),*v.y.quantile([.95,.99])))
    pd.DataFrame(U,columns='window,cleaning,last_change_bucket,n,share_over_3pct,share_over_10pct,q95,q99'.split(',')).round(2).to_csv('chart_ushape.csv',index=False)
    z,Q=preds(0);y=z.y.values
    for nm,k in (('all',z.asset>0),('above $1bn',z.asset>=1e6),('above $10bn',z.asset>=1e7)): print(nm,k.sum(),'share losing over 3%',round(100*(y[k]>3).mean(),2),'over 10%',round(100*(y[k]>10).mean(),2))
    W=weights(z.tq.nunique());t=pd.factorize(z.tq)[0];n=np.bincount(t)
    for m in NAMES: b=100*(W@np.bincount(t,y>Q[m][:,2]))/(W@n);print(m,'99% breach',round(100*(y>Q[m][:,2]).mean(),2),np.percentile(b,[2.5,97.5]).round(2))
    x=filings();f=pd.read_parquet('raw/fail.parquet');f['CERT']=pd.to_numeric(f.CERT,errors='coerce');f['fq']=pd.to_datetime(f.FAILDATE,format='mixed').dt.to_period('Q').astype('int64');lo=pd.Period('1996Q1').ordinal;hi=pd.Period('2026Q3').ordinal
    f=f[(f.fq>=lo)&(f.fq<=hi)&f.CERT.notna()&(f.RESTYPE=='FAILURE')];have=set(zip(x.CERT,x.q));f['report']=[(c,q) in have for c,q in zip(f.CERT,f.fq)];f['test']=f.fq>=pd.Period('2016Q1').ordinal
    print('failures by window and whether a report exists for the failure quarter');print(f.groupby(['test','report']).size())
    E=events();bad=set(zip(E.CERT,E.q));d=x[x.CERT.isin(f.CERT)].pivot(index='q',columns='CERT',values='DEP').astype(float);o=[]
    for r in f[f.test&~f.report].itertuples():
        q=r.fq-1;c=int(r.CERT)
        if (c,q) not in have or (c,q-1) not in have: continue
        g=100*(d.at[q,c]/d.at[q-1,c]-1);h=[100*(d.at[u,c]/d.at[u-1,c]-1) for u in range(q-7,q+1) if u-1 in d.index and (c,u) not in bad];h=np.clip([v for v in h if np.isfinite(v)],-50,50)
        if len(h)<4 or d.at[q,c]<25e3: continue
        v=max(.5,np.sqrt(np.mean(np.square(h))));o.append((c,r.NAME,r.FAILDATE,g,v,d.at[q,c],1970+r.fq//4))
    o=pd.DataFrame(o,columns='CERT,NAME,FAILDATE,g,vol,dep,yr'.split(','));yr=1970+z.tq.values//4;A={m:[] for m in NAMES}
    for r in o.itertuples():
        k=np.where(yr==r.yr)[0];j=k[np.argmin((z.s1.values[k]-np.arcsinh(r.g/2))**2+(z.lv.values[k]-np.log(r.vol))**2+(.3*(np.log(z.dep.values[k])-np.log(r.dep)))**2)]
        for m in NAMES: A[m].append(Q[m][j,2])
    P=pd.DataFrame(A);print(len(o),'test failures missing from the main sample');print(pd.concat([o,P[['FIXED','LQR3','LGB3','LLQAR1','LLQAR2']].round(1)],axis=1).round(1).to_string())
    for m in NAMES: L=pin(y,Q[m][:,2],.99).sum()+pin(np.full(len(o),100.),P[m].values,.99).sum();print(m,'pinball with failures as 100% outflow',round(L/(len(y)+len(o)),4),'breach',round(100*((y>Q[m][:,2]).sum()+len(o))/(len(y)+len(o)),2))
    k=(z.CERT==59017)&(z.tq==pd.Period('2023Q1').ordinal);print('First Republic 2023Q1 outflow',y[k],{m:Q[m][k.values,2].round(1).tolist() for m in ('FIXED','LQR3','LGB3','LLQAR1','LLQAR2')})
if __name__=='__main__': globals()[sys.argv[1]](*sys.argv[2:])
