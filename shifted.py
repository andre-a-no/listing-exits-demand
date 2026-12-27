"""Uniform design guarantee. Shifted triples with asymmetric centers. Synthetic data only."""
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
from experiment import a0, l0, pop, h, out, NREP, B, Z
import csv

centers=np.array([100.,100.,90.,110.])
shifts=np.log(centers[2:]/centers[:2])
def rates_from_u(u,b,c,lam):
    return c[...,None]+lam[...,None]*expit(-b*(u[...,None]+h*np.arange(-1,2)))
def estimate(r):
    # Only use the two extreme columns with observed bracketing signs.
    # Bisection interval for k = tanh(beta*h/2) is open. Skip ill-conditioned endpoints.
    z=Z(r)
    ok=(np.diff(r,axis=2)<0).all((1,2))&(r[:,:,2]>0).all(1)&(z[:,2]<=z[:,0])&(z[:,3]>=z[:,1])
    ok&=(z[:,2]<z[:,0])|(z[:,3]>z[:,1])
    def margins(k):
        return h*np.arctanh(z/k[:,None])/np.arctanh(k[:,None])
    def diff(k):
        u=margins(k)
        G=shifts[None,:]-(u[:,2:]-u[:,:2])
        return G[:,0]-G[:,1]
    lo=np.nextafter(np.max(np.abs(z),axis=1),1.)
    hi=np.full(len(r),np.nextafter(1.,0.))
    with np.errstate(all='ignore'):
        ok&=(lo<hi)&(diff(lo)>0)&(diff(hi)<0)
        for _ in range(56):
            mid=(hi+lo)/2
            left=diff(mid)>0
            lo=np.where(left,mid,lo)
            hi=np.where(left,hi,mid)
        k=(lo+hi)/2
        beta=2*np.arctanh(k)/h
        u=margins(k)
        V=centers*np.exp(-u)
        v=np.exp(beta[:,None]*u)
        q=(1+k[:,None])/(1-k[:,None])
        R=(1+z)/(1-z)
        c=(q*R*r[:,:,2]-r[:,:,0])/(q*R-1)
        lam=(r[:,:,1]-c)*(1+v)
        ok&=(np.abs(diff(k))<1e-8)&(c>=0).all(1)&(lam>0).all(1)&(V>0).all(1)
        ok&=np.isfinite(lam+c+V+beta[:,None]).all(1)
    return ok,beta,V,lam,c
def inversion(z,b):
    v=np.exp(2*np.arctanh(z/np.tanh(b*h/2)))
    q=np.exp(b*h)
    R=(1+z)/(1-z)
    tau=0.005
    r=np.stack([1+tau*(1+z),np.ones_like(z),1-tau*(1-z)],axis=-1)
    c=(q*R*r[...,2]-r[...,0])/(q*R-1)
    lam=(1-c)*(1+v)
    assert np.min(c)>0 and np.min(lam)>0
    u=np.log(v)/b
    np.testing.assert_allclose(r,rates_from_u(u,b,c,lam),rtol=0,atol=2e-14)
    return u
def check():
    # Verify both endpoints, a grid of interior values and flat age effects.
    for g in np.linspace(*shifts,51):
        for d in [0.,.20,-.15]:
            V0=pop(g,d,95.)
            r=rates_from_u(np.log(centers/V0),B,a0,l0)
            # Round-off may flip an endpoint sign. At equality the two exact z coincide.
            z=Z(r)
            if np.min(abs(g-shifts))>1.e-10:
                ok,b,v,l,c=estimate(r[None])
                assert ok[0] and abs(b[0]-B)<1.e-9
                for m,y in [(v[0],V0),(l[0],l0),(c[0],a0)]:
                    np.testing.assert_allclose(m,y,rtol=0,atol=5.e-10)
            def Gf(b):
                u=2*np.arctanh(z/np.tanh(b*h/2))/b
                return shifts-u[2:]+u[:2]
            assert max(abs(Gf(B)-g))<1.e-12
            for b in [B*(1+1e-4),9.,12.,16.]:
                assert Gf(b)[0]<Gf(b)[1]
    print('153 exact-input cases including the two endpoints. Interior inversions passed.')
    for g in [-.20,.20]:
        s=shifts-g
        rho=np.sign(s[0])
        eps=.01
        b=8.05
        T=lambda u:2/b*np.arctanh(np.tanh(B*h/2)/np.tanh(b*h/2)*np.tanh(B*u/2))
        v=np.array([brentq(lambda v:T(v+sj)-T(v)-sj+rho*eps,0,10) for sj in s])
        u=np.r_[v,v+s]
        z=np.tanh(B*h/2)*np.tanh(B*u/2)
        for cand,g0 in [(B,g),(b,g+rho*eps)]:
            logs=np.log(centers)-inversion(z,cand)
            np.testing.assert_allclose(logs[2:]-logs[:2],g0,atol=1.e-11,rtol=0)
            print('same observations for G outside:',g,'candidate beta',cand,'G',g0,'V',np.exp(logs))
    z=np.array([-.12,.21,-.12,.21])
    assert abs(inversion(z,B)[0]-inversion(z,10.)[0])>1.e-4
    print('Two equal shifts matching growth. The level is ambiguous.')

if __name__=='__main__':
    check()
