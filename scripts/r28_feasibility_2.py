"""Feasibility part 2: demeaned delta (DIV, STACK), spot vs perp, vol-scaled unconditional sd. Dev window, counts only."""
import sys, warnings, io, zipfile, glob
warnings.filterwarnings('ignore')
from r28_feasibility import *
def spot(sym):
    import polars as pl
    out=np.zeros((END,2)); t0=1577836800000
    for f in sorted(glob.glob(f'{ROOT}/data/raw/binance_2026-10-03/spot_5m/{sym}/{sym}-5m-202[012]-*.zip')):
        zf=zipfile.ZipFile(f); raw=zf.read(zf.namelist()[0]); a=pl.read_csv(raw,has_header=not raw[:1].isdigit()).to_numpy()
        i=((a[:,0].astype(float)-t0)//300000).astype(int); g=(i>=0)&(i<END); out[i[g],0]=a[g,7]; out[i[g],1]=a[g,10]
    return out
def run2(js):
    res={}; sds={}
    for j in js:
        c=np.asarray(L('c')[:,j],float); q=np.nan_to_num(np.asarray(qvM[:,j],float)); b=np.nan_to_num(np.asarray(L('tbq')[:,j],float))
        f=np.where(c>0)[0]
        if not len(f): continue
        c[:f[0]]=np.nan; dl=2*b-q; ok=np.repeat(memb[:,j],288)&(q>0); lc=np.log(c); hr=((np.arange(END)+1)%12==0); maj=SY[j] in('BTCUSDT','ETHUSDT')
        def add(id,s,H,only=0,mj=False):
            if mj and not maj: return
            s=np.nan_to_num(s).astype(np.int8)
            if only: s=np.where(s==only,s,0).astype(np.int8)
            r=book(s,H*12,ok,S0); a=res.setdefault(id,[0,0,0]); a[0]+=r[0];a[1]+=r[1];a[2]+=r[0]>0
        mu=np.nan_to_num(np.roll(rs(dl,8640)/np.maximum(rs(q,8640),1),1)); dd=dl-mu*q; cvd=np.cumsum(dd)
        for N in(24,72,168):
            s=div(np.where(np.isnan(c),0,c),cvd,N*12,N*2,12)
            for H in(24,72): add(f'DIV N{N} H{H}',s,H); add(f'DIV N{N} H{H} LONG',s,H,1)
        i5=np.where(q>0,dl/np.maximum(q,1),np.nan); z5=z(i5,8640); md=z(np.log1p(q),288)
        for t in(.5,1,1.5):
            for mm in(3,4,6):
                up=rs(((z5>=t)&(md>0)).astype(float),mm)==mm; dn=rs(((z5<=-t)&(md>0)).astype(float),mm)==mm
                r=np.full(END,0.); r[mm:]=lc[mm:]-lc[:-mm]; s=np.where(up&(r>0),1,np.where(dn&(r<0),-1,0))
                for H in(4,24): add(f'STACK m{mm} z{t} H{H}',s,H)
        if maj:
            sp=spot(SY[j]); sq,sd=sp[:,0],2*sp[:,1]-sp[:,0]
            for h in(4,24,72):
                w=12*h; A=rs(sd,w)/np.maximum(rs(sq,w),1); B=rs(dl,w)/np.maximum(rs(q,w),1); zd=z(A-B,8640); zs=z(A,8640); zp=z(B,8640)
                for t in(1,1.5,2):
                    s=np.where(hr&(zd>=t),1,np.where(hr&(zd<=-t),-1,0))
                    for H in(24,72): add(f'SPOT L{h} z{t} H{H}',s,H)
                    s=np.where(hr&(zp>=t)&(zs<=0),-1,np.where(hr&(zp<=-t)&(zs>=0),1,0))
                    for H in(24,72): add(f'PERPONLY L{h} z{t} H{H}',s,H)
        r1=np.zeros(END); r1[12:]=np.nan_to_num(lc[12:]-lc[:-12]); v=np.sqrt(np.maximum(rs(r1*r1,8640)/8640,1e-12))*np.sqrt(8760); w=np.minimum(1,.4/v)
        for H in(4,24,72):
            x=(lc[H*12:]-lc[:-H*12])*w[:-H*12]; g=ok[:-H*12]&hr[:-H*12]&np.isfinite(x); g[:S0]=False
            if g.sum(): sds.setdefault(H,[]).append((g.sum(),x[g].std(),maj)); sds.setdefault('w',[]).append((g.sum(),w[:-H*12][g].mean(),maj))
    return res,sds
if __name__=='__main__':
    from multiprocessing import Pool
    js=[j for j in range(len(SY)) if memb[:,j].any()]
    with Pool(3) as p: out=p.map(run2,[js[i::3] for i in range(3)])
    R={}
    for r,_ in out:
        for k,v in r.items(): R[k]=[a+b for a,b in zip(R.get(k,[0,0,0]),v)]
    for k in sorted(R): print(f'{k:24s} n={R[k][0]:6d} long={R[k][1]:6d} sym={R[k][2]}')
    for H in(4,24,72):
        a=[x for _,s in out for x in s[H]]; print(H,'vol-scaled sd all %.4f maj %.4f'%tuple(np.sqrt(sum(n*v*v for n,v,mj in a if (mj or not o))/sum(n for n,v,mj in a if (mj or not o))) for o in(0,1)))
    a=[x for _,s in out for x in s['w']]; print('mean vol weight all %.2f maj %.2f'%tuple(sum(n*v for n,v,mj in a if (mj or not o))/sum(n for n,v,mj in a if (mj or not o)) for o in(0,1)))
    (ROOT/'docs/research28/results/feasibility_2.json').write_text(json.dumps({k:dict(zip(('n','long','symbols'),map(int,v))) for k,v in sorted(R.items())},indent=1))
