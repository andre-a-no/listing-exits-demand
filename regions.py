"""Simultaneous exit-probability bands and conservative projections, artificial panels.
Closed k bins cover (0,1). The filters are necessary conditions only. The method is
defined over the reals. We use floating point with tolerances, not interval certificates.
"""
from pathlib import Path
import numpy as np
from scipy.special import betaincinv
import csv
import experiment as simple
import shifted
OUT=Path(__file__).parent/'results'
OUT.mkdir(exist_ok=True)
alpha=.05
h=simple.h
B=8.
K=np.tanh(B*h/2)
NBINS=500
R=2000
plans=['fixed12','shifted12','extra13']
def bands(y,n,kind):
    m=y.shape[1]
    if kind=='CP':
        lo=np.where(y==0,0,betaincinv(y,n+1-y,alpha/(2*m)))
        hi=np.where(y==n,1,betaincinv(y+1,n-y,1-alpha/(2*m)))
    else:
        t=np.sqrt(np.log(2*m/alpha)/(2*n))
        lo=np.maximum(0,y/n-t)
        hi=np.minimum(1,y/n+t)
    assert np.all((lo>=0)&(lo<hi)&(hi<=1))
    with np.errstate(divide='ignore'):
        return -np.log1p(-lo),-np.log1p(-hi)
def contrast(L,H):
    # All experiments have finite transformed endpoints.
    assert np.isfinite(L+H).all()
    al=np.maximum(0.,L[...,0]-H[...,1]); ah=H[...,0]-L[...,1]
    bl=np.maximum(0.,L[...,1]-H[...,2]); bh=H[...,1]-L[...,2]
    ok=(ah>0)&(bh>0)
    zl=(al-bh)/np.where(ok,al+bh,1)
    zh=(ah-bl)/np.where(ok,ah+bl,1)
    return ok,zl,zh,al,ah,bl,bh
def off(z,kl,kh,lower):
    # U_b(z) increases in z, and |U_b(z)| decreases with k=tanh(b*h/2).
    # If the smaller k crosses a singularity use the appropriate infinite endpoint.
    k=np.where(z>=0,kh if lower else kl,kl if lower else kh)
    with np.errstate(all='ignore'):
        v=h*np.arctanh(np.clip(z/k,-1.,1.))/np.arctanh(k)
    return np.where(z==0,0,np.where(np.isnan(v),-np.inf if lower else np.inf,v))
def project(L,H,plan,offer=82.5,nb=NBINS,truth_k=K):
    if not 0<truth_k<1: raise ValueError("truth_k must lie in (0,1)")
    n=len(L)
    finite=np.isfinite(H).all(axis=1)
    if not finite.all():
        full=[np.ones(n),np.zeros(n,bool),np.ones(n,bool),np.zeros(n,bool),np.ones(n,bool),np.full(n,-np.inf),np.full(n,np.inf)]
        if finite.any():
            for a,x in zip(full,project(L[finite],H[finite],plan,offer,nb,truth_k)): a[finite]=x
        return tuple(full)
    u=L[:,:12].reshape(n,4,3);v=H[:,:12].reshape(n,4,3)
    ok,zl,zh,al,ah,bl,bh=contrast(u,v)
    kl=np.arange(nb)[None,:]/nb; kh=kl+1/nb
    good=np.broadcast_to(ok.all(1)[:,None],(n,nb)).copy()
    if plan=='extra13':
        ok1,y,z,*_=contrast(L[:,[1,2,12]],H[:,[1,2,12]])
        # k^2=(1+z_0)*z_1-z_0, increasing in z_1, decreasing in z_0.
        good &= ok1[:,None]&(kh**2>=((1+zh[:,0])*y-zh[:,0])[:,None]-1e-12)
        good &= kl**2<=((1+zl[:,0])*z-zl[:,0])[:,None]+1e-12
    ul=[];uh=[]
    for i in range(4):
        good &= (zl[:,i,None]<kh+1e-12)&(zh[:,i,None]>-kh-1e-12)
        ul.append(off(zl[:,i,None],kl,kh,True))
        uh.append(off(zh[:,i,None],kl,kh,False))
        # Central purchase rate decreases in A and k, increases in B.
        d=(1+kh)*ah[:,i,None]-(1-kh)*bl[:,i,None]
        good &= d>=-1.e-12
        lower=2*ah[:,i,None]*bl[:,i,None]/np.where(d>1e-13,d,np.inf)
        good &= lower<=v[:,i,1,None]+1.e-12
        if not i:
            dl=lower
            den=(1+kl)*al[:,0,None]-(1-kl)*bh[:,0,None]
            du=np.minimum(v[:,0,1,None],np.where(den>1e-13,
                  2*al[:,0,None]*bh[:,0,None]/np.maximum(den,1e-13),np.inf))
    sh=shifted.shifts if plan=='shifted12' else [0.,0.]
    with np.errstate(invalid="ignore"):
        ga=np.maximum(sh[0]-uh[2]+ul[0],sh[1]-uh[3]+ul[1])
        gb=np.minimum(sh[0]-ul[2]+uh[0],sh[1]-ul[3]+uh[1])
    good &= (ga<=gb+1e-12)|np.isnan(ga)|np.isnan(gb)
    empty=~good.any(1)
    width=np.where(empty,np.nan,((nb-good[:,::-1].argmax(1))-good.argmax(1))/nb)
    dl=np.min(np.where(good,dl,np.inf),axis=1)
    du=np.max(np.where(good,du,-np.inf),axis=1)
    f=lambda x:-np.expm1(-(x+.025))/(x+.025)
    def value(d,r):return 80+(20*d-2)*f(r)
    vl=np.minimum(value(dl,u[:,0,1]),value(dl,v[:,0,1]))
    vu=np.maximum(value(du,u[:,0,1]),value(du,v[:,0,1]))
    ambiguous=(~empty)&(vl<=offer)&(offer<=vu)
    return width,empty,ambiguous,(~empty)&(vu<offer),good[:,int(truth_k*nb)],vl,vu
def simulate():
    rng=np.random.default_rng(2026122407)
    rows=[]
    for N in (156000,1248000):
     for g,slope in [(0.,0.),(-.08,0.),(.02,.025)]:
      for plan in plans:
        V=simple.pop(g,.2,85.)
        r=shifted.rates_from_u(np.log(shifted.centers/V),B,simple.a0,simple.l0) if plan=='shifted12' else simple.rates(V)[:,:3]
        r=(r+slope*np.arange(-1,2)).reshape(-1)
        if plan=='extra13':r=np.r_[r,simple.rates(V)[0,3]+2*slope]
        n=N//len(r)
        y=rng.binomial(n,-np.expm1(-r),(R,len(r)))
        for method in ('H','CP'):
            L,H=bands(y,n,method)
            truth=np.all((r>=L)&(r<=H),axis=1)
            w,empty,amb,wrong,retained,vl,vu=[np.concatenate(z) for z in zip(*[project(L[i:i+100],H[i:i+100],plan,truth_k=K) for i in range(0,R,100)])]
            if not slope:
                d=simple.l0[0]/(1+(100/85)**8)
                x=simple.a0[0]+d+.025
                val=80+(20*d-2)*(-np.expm1(-x))/x
                assert val>82.5
                assert np.all(retained[truth] & (vl[truth]<=val) & (vu[truth]>=val))
            row=[N,g,slope,plan,method,R,truth.sum(),empty.sum(),amb.sum(),wrong.sum(),R-empty.sum()-amb.sum()-wrong.sum(),
                 np.nanmedian(w) if (~empty).any() else np.nan,retained.sum()]
            rows.append(row)
            print(*row,flush=True)
    with (OUT/'regions.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('budget,G,slope,plan,method,runs,all_rates_inside,empty,ambiguous,sell,wait,median_k_span,retains_k'.split(','))
        w.writerows(rows)
if __name__=='__main__':simulate()
