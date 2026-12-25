import json
from run import *
def state(target):
    q=pd.Period(target,freq='Q').ordinal-1;x=filings();x=x[x.q<=q]
    dep=x.pivot(index='q',columns='CERT',values='DEP').astype(float);dep=dep.where(dep>0)
    e=events();e=e[e.CERT.isin(dep.columns)&e.q.isin(dep.index)]
    bad=np.zeros(dep.shape,bool);bad[dep.index.get_indexer(e.q),dep.columns.get_indexer(e.CERT)]=True
    g=100*(dep/dep.shift(1)-1);vol=np.sqrt((g.where(~bad).clip(-50,50)**2).rolling(8,min_periods=4).mean())
    z=pd.DataFrame(dict(g=g.loc[q],vol=vol.loc[q],dep=dep.loc[q],asset=x[x.q==q].set_index('CERT').ASSET.astype(float),y=0.))
    return prep(z[~bad[dep.index.get_loc(q)]].dropna(subset=['g']).rename_axis('CERT').reset_index())
def make(target='2026Q4'):
    b=state(target);a=prep(load(last='2026Q3'));a=a[1970+a.tq//4<int(target[:4])].reset_index(drop=True);P=json.load(open('raw/pick_0.json'))
    o=b[['CERT','dep','g','vol']].rename(columns=dict(dep='deposits_usd_thousands',g='growth_last_quarter_pct',vol='volatility_pct'))
    for m in NAMES: o[m]=np.maximum.accumulate(fit(m,a,b,P[m]),axis=1)[:,2]
    os.makedirs('forecasts',exist_ok=True);o.round(4).to_csv(f'forecasts/{target}.csv',index=False)
    print(target,len(o),'banks, trained on',len(a),'bank-quarters');print(o[NAMES].describe().loc[['min','50%','mean','max']].round(2).to_string())
def score(target='2026Q4'):
    q=pd.Period(target,freq='Q').ordinal;f=pd.read_csv(f'forecasts/{target}.csv');x=filings();x=x[x.q==q].set_index('CERT').DEP.astype(float);e=events()
    f['y']=(100*(1-f.CERT.map(x)/f.deposits_usd_thousands)).clip(lower=-100);print('no report',f.y.isna().sum(),'deal in the quarter',f.CERT.isin(e.CERT[e.q==q]).sum())
    f=f[f.y.notna()&~f.CERT.isin(e.CERT[e.q==q])];L={m:pin(f.y.values,f[m].values,.99) for m in NAMES}
    r=pd.DataFrame([(m,len(f),100*(f.y>f[m]).mean(),L[m].mean(),*boot(L[m],L['FIXED'],f.CERT.values),*boot(L[m],L[TIER[m]],f.CERT.values)) for m in NAMES],columns='model,banks,breach_pct,pinball,vs_fixed_pct,fixed_lo,fixed_hi,vs_line_pct,line_lo,line_hi'.split(',')).round(4)
    r.to_csv(f'forecasts/{target}_score.csv',index=False);print(r.to_string(index=False))
if __name__=='__main__': globals()[sys.argv[1]](*sys.argv[2:])
