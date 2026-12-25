import os,sys,time,requests,pandas as pd
B='https://api.fdic.gov/banks/'
F='CERT,REPDTE,DEP,DEPDOM,DEPUNA,DEPINS,ASSET,BRO,OFFDOM,BKCLASS,SPECGRP,ESTYMD'
H='CERT,EFFDATE,CHANGECODE,CHANGECODE_DESC,REPORT_TYPE,OFF_NUM,ORG_ROLE_CDE,ACQ_CERT,OUT_CERT,SUR_CERT,ACQ_UNINUM,OUT_UNINUM,UNINUM,FI_UNINUM,TRANSNUM,PROCDATE'
s=requests.Session()
def get(p,**k):
    for i in range(6):
        try:
            r=s.get(B+p,params=dict(format='json',**k),timeout=90)
            if r.ok: return r.json()
        except requests.RequestException: pass
        time.sleep(2**i)
    raise SystemExit(f'failed {p} {k}')
def quarters(last='2026Q3'):
    for q in pd.period_range('1992Q4',last,freq='Q'):
        f=f'raw/fin_{q}.parquet'
        if os.path.exists(f): continue
        n,L=1,[]
        while sum(map(len,L))<n:
            j=get('financials',filters=f'REPDTE:{q.end_time:%Y%m%d}',fields=F,limit=10000,offset=sum(map(len,L)),sort_by='CERT',sort_order='ASC')
            n=j['meta']['total'];L.append([x['data'] for x in j['data']]);time.sleep(.3)
        t=pd.DataFrame(sum(L,[])).drop(columns='ID',errors='ignore');assert len(t)==n and t.CERT.is_unique
        t.to_parquet(f)
    print('quarters',len([f for f in os.listdir('raw') if f.startswith('fin_')]))
def block(a,b):
    j=get('history',filters=f'EFFDATE:[{a:%Y-%m-%d} TO {b:%Y-%m-%d}]',fields=H,limit=10000);time.sleep(.3)
    d=[x['data'] for x in j['data']]
    if j['meta']['total']<=10000: assert len(d)==j['meta']['total'];return d
    m=a+(b-a)//2
    if m<=a: m=a
    return block(a,m)+block(m+pd.Timedelta(days=1),b)
def history(last=2026):
    for y in range(1992,int(last)+1):
        f=f'raw/his_{y}.parquet'
        if os.path.exists(f): continue
        L=[]
        for q in pd.period_range(f'{y}Q1',f'{y}Q4',freq='Q'): L+=block(q.start_time.normalize(),q.end_time.normalize())
        t=pd.DataFrame(L);print(y,len(t),flush=True);t.astype(str).to_parquet(f)
def failures():
    j=get('failures',fields='CERT,NAME,FAILDATE,RESTYPE,RESTYPE1,QBFDEP,QBFASSET',limit=10000)
    t=pd.DataFrame([x['data'] for x in j['data']]);assert len(t)==j['meta']['total'];t.astype(str).to_parquet('raw/fail.parquet');print('failures',len(t))
{'q':quarters,'h':history,'f':failures}[sys.argv[1]](*sys.argv[2:])
