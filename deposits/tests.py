import os,sys;HERE=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[HERE,os.path.dirname(HERE)]
from run import *
from solver import rq
from core import dual
os.chdir(HERE);R=[]
def ok(name,c,info=''): R.append(bool(c));print('PASS' if c else 'FAIL',name,info,flush=True)
x=filings();ok('136 quarters and no duplicate bank rows',x.q.nunique()==136 and not x.duplicated(['CERT','q']).any(),len(x))
v=x[(x.CERT==24735)&(x.q==pd.Period('2022Q4').ordinal)].iloc[0];ok('Silicon Valley Bank end 2022 domestic deposits near $161.5bn as the scout read',abs(v.DEPDOM/1e6-161.5)<.1,v.DEPDOM/1e6)
E=events();P=lambda s:pd.Period(s,freq='Q').ordinal
has=lambda c,q:((E.CERT==c)&(E.q==P(q))).any()
ok('JPMorgan (628) flagged for the First Republic deal in 2023Q2',has(628,'2023Q2'));ok('Truist/BB&T (9846) flagged at the 2019Q4 merger',has(9846,'2019Q4'));ok('TD Bank (18409) branch closing alone is not an event code','721' not in DEAL+CHARTER)
r=pd.read_parquet('raw/panel.parquet');s=r[(r.tq>=P('2010Q3'))&(r.tq<=P('2014Q4'))&(r.y<100)&(r.y>-100)&(r.g>-100)&(r.g<100)]
q=s.groupby(pd.cut(s.g,EDGES)).y.quantile(.99).values;ok('scout numbers 47.2, 7.9 and 25.8 reproduced on raw data within 2 points',np.all(np.abs(q[[0,4,7]]-[47.2,7.9,25.8])<2),q.round(1))
k=x[x.CERT==628].set_index('q').DEP;w=r[(r.CERT==628)].iloc[5];ok('growth and target recomputed by hand for one bank',np.isclose(w.g,100*(k[w.q]/k[w.q-1]-1)) and np.isclose(w.y,-100*(k[w.q+1]/k[w.q]-1)))
z=prep(load());g=np.random.default_rng(0);e=[]
for i in range(12):
    s=z.sample(2500,random_state=i).reset_index(drop=True);x0=g.choice([-3,-1,0,1,3]);h=g.choice([.5,1.5]);w=np.exp(-.5*((s.s1-x0)/h)**2).values;c=w>1e-4;s=s[c].reset_index(drop=True);w=w[c]
    X=np.column_stack([np.ones(len(s)),s.s1-x0,s.lv]);y=s.y.values
    for t in (.9,.99,.995):
        f=lambda b:(w*pin(y,X@b,t)).sum();e.append(f(rq(X,y,w,t,above([s.g.values],y,t,(10,))))/f(dual(X[:,1:],y,w,t))-1)
ok('solver objective equals the exact linear program on 36 weighted fits',np.max(np.abs(e))<1e-5,np.max(np.abs(e)))
from scipy import stats
for nm,F,lim in (('flat',lambda s,l:1+0*s,.01),('strongly curved',lambda s,l:np.exp(.3*np.abs(s)+.2*l),.03)):
    B=[]
    for i in range(4):
        g=np.random.default_rng(i);n=200000;s1=g.normal(0,1.4,n);lv=g.normal(1,.6,n);a=pd.DataFrame(dict(s1=s1,lv=lv,y=F(s1,lv)*g.standard_t(4,n)));b=pd.DataFrame(dict(s1=g.normal(0,1.2,500),lv=g.normal(1,.5,500)))
        B.append((local(a,b,['s1','lv'],.1,T[:3])/(F(b.s1,b.lv).values[:,None]*stats.t.ppf(T[:3],4))-1).mean(0))
    B=np.mean(B,0);ok(f'synthetic {nm} tail with known answer: mean bias within {lim:.0%} at 90, 95 and 99%',np.all(np.abs(B)<lim),B.round(4))
c=(z.tq<P('2010Q1')).values;a=z[c].reset_index(drop=True);b=z[(z.tq==P('2010Q1')).values].reset_index(drop=True);b2=b.assign(y=g.permutation(b.y.values));t=np.array([.99])
for m,p in (('LLQAR1',.2),('LQR3','c1'),('VOLSC',0),('BIN2',[20,10])): ok(f'{m}: shuffling the future outcome leaves the forecast unchanged',np.array_equal(fit(m,a,b,p,t),fit(m,a,b2,p,t)))
d=x.pivot(index='q',columns='CERT',values='DEP').astype(float);i=z.sample(200,random_state=0);bad=events();bad=set(zip(bad.CERT,bad.q));o=[]
for j in i.itertuples():
    q=[u for u in range(j.q-7,j.q+1) if (j.CERT,u) not in bad];G=[100*(d.at[u,j.CERT]/d.at[u-1,j.CERT]-1) for u in q if u-1 in d.index];G=np.clip([u for u in G if np.isfinite(u)],-50,50);o.append(max(.5,np.sqrt(np.mean(G**2)))-j.vol)
ok('volatility rebuilt from quarters up to the state quarter only',np.max(np.abs(o))<1e-8,np.max(np.abs(o)))
ok('no flagged quarter left in the sample',not any((u,v) in bad or (u,v+1) in bad for u,v in zip(z.CERT.sample(5000,random_state=0),z.q.sample(5000,random_state=0))))
ok('training rows end in 2015Q4',z.tq.max()==P('2015Q4'))
if os.path.exists('results.csv'):
    a=prep(load());n=prep(load(last='2026Q3'));b=n[n.tq.between(P('2016Q1'),P('2016Q4'))].reset_index(drop=True)
    for m,p in (('LQR3','c1'),('VOLSC',0),('LLQAR1',.1)): ok(f'{m}: 2016 test forecast rebuilt from a file that ends in 2015',np.allclose(np.maximum.accumulate(fit(m,a,b,p),axis=1),np.load(f'raw/pred/0_2016_{m}.npy')))
    r=pd.read_csv('results.csv').set_index(['experiment','dataset','model','level']);w=n[n.tq>=P('2016Q1')];yr=1970+w.tq.values//4
    q=np.concatenate([np.tile(np.quantile(n.y[n.tq<P(f'{Y}Q1')],.99),(yr==Y).sum()) for Y in range(2016,2027)]);v=np.concatenate([w.y.values[yr==Y] for Y in range(2016,2027)]);u=v-q
    e=r.loc[('2016Q1-2026Q3','all banks','FIXED',.99)];ok('fixed quantile pinball and breach rate recomputed by hand',np.isclose(np.where(u>0,.99*u,-.01*u).mean(),e.pinball,atol=1e-4) and np.isclose(100*(u>0).mean(),e.breach_pct,atol=1e-3),(e.pinball,e.breach_pct))
    f=np.load('raw/pred/0_2023_LLQAR2.npy');ok('forecasts are finite and ordered across levels',np.isfinite(f).all() and (np.diff(f,axis=1)>=0).all())
print(sum(R),'of',len(R),'passed')
