"""Research 28 feasibility: event COUNTS of the draft rules on the dev window (2020-07..2022-12).

No return after a signal is read. The only outcome-side number is the UNCONDITIONAL sd of holding-period returns
(all hours, no signal), used for the minimum detectable effect."""
import json, sys
import numpy as np, numba as nb
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
P=str(ROOT/'data/derived/binance_2026-10-03/lab_intraday_5m')+'/'
m=json.load(open(P+'meta.json')); SY=m['symbols']
END=(np.datetime64('2023-01-01')-np.datetime64('2020-01-01')).astype(int)*288
S0=(np.datetime64('2020-07-01')-np.datetime64('2020-01-01')).astype(int)*288
L=lambda n: np.load(P+n+'.npy',mmap_mode='r')[:END]
qvM=L('qv'); D=END//288
dq=np.zeros((D,len(SY)))
for d in range(0,D,64):
    e=min(d+64,D); dq[d:e]=np.nan_to_num(np.asarray(qvM[d*288:e*288])).reshape(e-d,288,-1).sum(1)
days=np.datetime64('2020-01-01')+np.arange(D); mon=days.astype('datetime64[M]')
memb=np.zeros((D,len(SY)),bool)
for M in np.unique(mon):
    ix=np.where(mon==M)[0]; d0=ix[0]
    if d0<30: continue
    memb[np.ix_(ix,np.argsort(-dq[d0-30:d0].mean(0))[:10])]=True
def rs(x,n):
    c=np.concatenate([[0.],np.cumsum(x)]); r=np.full(len(x),np.nan); r[n-1:]=c[n:]-c[:-n]; return r
def z(x,n):                                      # trailing z incl. current bar excluded
    ok=np.isfinite(x); y=np.where(ok,x,0.); k=rs(ok.astype(float),n); mu=rs(y,n)/k; sd=np.sqrt(np.maximum(rs(y*y,n)/k-mu*mu,1e-18))
    mu=np.roll(mu,1); sd=np.roll(sd,1); k=np.roll(k,1); return np.where(k>=.75*n,(x-mu)/sd,np.nan)
@nb.njit
def book(sig,hold,ok,s0):
    n=0;free=0;lg=0
    for k in range(s0,len(sig)):
        if k>=free and sig[k]!=0 and ok[k]:
            n+=1;lg+=sig[k]>0;free=k+hold
    return n,lg
@nb.njit
def div(c,cvd,N,gap,step):
    out=np.zeros(len(c),np.int8)
    for k in range(N,len(c)):
        if (k+1)%step: continue
        hi=k-N;lo=k-N;mx=-1e300;mn=1e300
        for j in range(k-N,k-gap+1):
            if c[j]>mx: mx=c[j];hi=j
            if c[j]<mn: mn=c[j];lo=j
        a=True;b=True
        for j in range(k-gap+1,k):
            if c[j]>=c[k]: a=False
            if c[j]<=c[k]: b=False
        if a and c[k]>mx and cvd[k]<cvd[hi]: out[k]=-1
        elif b and c[k]<mn and cvd[k]>cvd[lo]: out[k]=1
    return out
def roll(c,n,mx):
    # trailing extreme of the previous n values
    return _roll(c,n,mx)
@nb.njit
def _roll(c,n,mx):
    out=np.full(len(c),np.nan); dq=np.empty(len(c),np.int64); h=0;t=0
    for k in range(len(c)):
        if k>=n and t>h: out[k]=c[dq[h]]
        while t>h and ((c[dq[t-1]]<=c[k]) if mx else (c[dq[t-1]]>=c[k])): t-=1
        dq[t]=k;t+=1
        while dq[h]<=k-n: h+=1
    return out
def run(js):
    res={}; sds={}
    for j in js:
        c=np.asarray(L('c')[:,j],float); q=np.nan_to_num(np.asarray(qvM[:,j],float)); b=np.nan_to_num(np.asarray(L('tbq')[:,j],float))
        f=np.where(c>0)[0]
        if not len(f): continue
        c[:f[0]]=np.nan; dl=2*b-q; ok=np.repeat(memb[:,j],288)&(q>0)
        hr=((np.arange(END)+1)%12==0); lc=np.log(c); maj=SY[j] in('BTCUSDT','ETHUSDT')
        imb={h:np.where(rs(q,12*h)>0,rs(dl,12*h)/np.maximum(rs(q,12*h),1),np.nan) for h in(1,4,24)}
        zi={h:z(imb[h],8640) for h in imb}
        def add(id,s,H,only=0,mj=False):
            if mj and not maj: return
            s=np.where(np.isnan(s),0,s).astype(np.int8)
            if only: s=np.where(s==only,s,0).astype(np.int8)
            r=book(s,H*12,ok,S0); a=res.setdefault(id,[0,0,0]); a[0]+=r[0];a[1]+=r[1];a[2]+=r[0]>0
        def th(x,t): return np.where(hr,(x>=t).astype(int)-(x<=-t).astype(int),0)
        add('FMOM L1 z2.5 H4',th(zi[1],2.5),4); add('FMOM L4 z2 H24',th(zi[4],2),24); add('FMOM L4 z3 H24',th(zi[4],3),24)
        add('FMOM L4 z2 H72',th(zi[4],2),72); add('FMOM L24 z2 H24',th(zi[24],2),24); add('FMOM L24 z2 H72',th(zi[24],2),72)
        add('FMOM L4 z2 H24 MAJ',th(zi[4],2),24,mj=True); add('FMOM L4 z2 H24 LONG',th(zi[4],2),24,1)
        for h in(1,4,24):
            r=np.full(END,np.nan); r[12*h:]=lc[12*h:]-lc[:-12*h]; zr=z(r,8640); x=zi[h]
            w=8640; g=np.isfinite(zr)&np.isfinite(x); xx=np.where(g,x,0);yy=np.where(g,zr,0)
            be=np.roll(rs(xx*yy,w)/np.maximum(rs(xx*xx,w),1e-9),1); e=z(zr-be*x,8640)
            for t in(1.5,2):
                s=np.where(hr&(x>=1)&(e<=-t),-1,np.where(hr&(x<=-1)&(e>=t),1,0))
                for H in(24,72): add(f'ABS L{h} e{t} H{H}',s,H); add(f'ABS L{h} e{t} H{H} MAJ',s,H,mj=True)
        cvd=np.cumsum(dl)
        for N in(24,72,168):
            s=div(np.where(np.isnan(c),0,c),cvd,N*12,N*2,12)
            for H in(24,72): add(f'DIV N{N} H{H}',s,H)
        add('DIV N72 H72 LONG',div(np.where(np.isnan(c),0,c),cvd,72*12,144,12),72,1)
        i5=np.where(q>0,dl/np.maximum(q,1),0); md=z(np.log1p(q),288)
        res.setdefault('_imb5_abs_q80_q90_q95',[]).append((SY[j],*np.round(np.quantile(np.abs(i5[ok]),[.8,.9,.95]),2))) if ok.sum()>50000 else None
        for t in(.15,.2,.3):
            for mm in(3,5,6):
                up=rs(((i5>=t)&(md>0)).astype(float),mm)==mm; dn=rs(((i5<=-t)&(md>0)).astype(float),mm)==mm
                r=np.full(END,0.); r[mm:]=lc[mm:]-lc[:-mm]
                s=np.where(up&(r>0),1,np.where(dn&(r<0),-1,0))
                for H in(4,24): add(f'STACK m{mm} t{t} H{H}',s,H)
        for N in(24,72,480):
            cc=np.where(np.isnan(c),0,c); hi=roll(cc,N*12,True); lo=roll(cc,N*12,False); lo=np.where(lo<=0,np.nan,lo)
            H={24:24,72:72,480:168}[N]
            for t in(1,2): add(f'BRK N{N} z{t} H{H}',np.where(hr&(c>hi)&(zi[4]>=t),1,np.where(hr&(c<lo)&(zi[4]<=-t),-1,0)),H)
            add(f'BRK N{N} unconf fade H24',np.where(hr&(c>hi)&(zi[4]<=0),-1,np.where(hr&(c<lo)&(zi[4]>=0),1,0)),24)
        for H in(4,24,72):
            x=lc[H*12:]-lc[:-H*12]; g=ok[:-H*12]&hr[:-H*12]&np.isfinite(x); g[:S0]=False
            if g.sum(): sds.setdefault(H,[]).append((g.sum(),x[g].std(),maj))
    return res,sds
if __name__=='__main__':
    from multiprocessing import Pool
    js=[j for j in range(len(SY)) if memb[:,j].any()]
    with Pool(3) as p: out=p.map(run,[js[i::3] for i in range(3)])
    R={}
    for r,_ in out:
        for k,v in r.items():
            if k[0]=='_': R.setdefault(k,[]).extend(v)
            else: R[k]=[a+b for a,b in zip(R.get(k,[0,0,0]),v)]
    for k in sorted(R):
        if k[0]!='_': print(f'{k:28s} n={R[k][0]:6d} long={R[k][1]:6d} sym={R[k][2]}')
    print(R['_imb5_abs_q80_q90_q95'][:12])
    for H in(4,24,72):
        a=[x for _,s in out for x in s[H]]; print(H,'sd all %.4f maj %.4f'%tuple(np.sqrt(sum(n*v*v for n,v,mj in a if (mj or not o))/sum(n for n,v,mj in a if (mj or not o))) for o in(0,1)))
    print('members',len(js))
    (ROOT/'docs/research28/results/feasibility_1.json').write_text(json.dumps({k:dict(zip(('n','long','symbols'),map(int,v))) for k,v in sorted(R.items()) if k[0]!='_'},indent=1))
