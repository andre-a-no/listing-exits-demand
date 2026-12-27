"""Reproducible inverse problem on two dates x two physical ages.
All data synthetic. Rates are per window. No purchase/withdrawal flags observed.
"""
from pathlib import Path
import numpy as np
from scipy.special import expit
from itertools import combinations
import csv
root=Path(__file__).resolve().parent
out=root/'results';out.mkdir(exist_ok=True)
h=np.log(1.25)
B=8.
a0=np.array([.14,.20,.10,.18])
l0=np.array([1.45,1.10,1.30,1.55])
prices=np.exp(h*np.arange(-1,3))*100
NREP=3000
seed=23122026
def rates(V,confound=0):
    return a0[:,None]+confound*np.arange(-1,3)+l0[:,None]*expit(B*np.log(V[:,None]/prices))
def Z(R):
    y0,y1,y2=np.moveaxis(R[...,:3],-1,0)
    return (y0-2*y1+y2)/(y0-y2)
def square(z):
    x=z*np.array([1.,-1.,-1.,1.])
    L=x.sum(-1)
    G=sum(x[...,i]*x[...,j]*x[...,k] for i,j,k in combinations(range(4),3))
    return L,G
def fit(r,use4):
    # First three prices in each cell. The fourth is a calibration in cell (0,0) only.
    valid=(np.diff(r[:,:,:3],axis=2)<0).all((1,2))&(r[:,:,2]>0).all(1)
    with np.errstate(all='ignore'):
        z=Z(r)
        if use4:
            a,b,c,d=r[:,0].T
            valid &= (c>d)&(d>0)
            X=(a-c)*(b-d)/((a-b)*(c-d))
            w=np.sqrt(X/(X-4))
        else:
            L,G=square(z)
            w=np.sqrt(-L/G)
        q=(w+1)/(w-1)
        beta=np.log(q)/h
        valid&=np.isfinite(w)&(w>1)&(np.abs(w[:,None]*z)<1).all(1)
        v=(1+w[:,None]*z)/(1-w[:,None]*z)
        V=100*np.exp(-np.log(v)/beta[:,None])
        Q=q[:,None]
        lam=(r[:,:,0]-r[:,:,1])*(Q+v)*(1+v)/(v*(Q-1))
        c=r[:,:,1]-lam/(1+v)
        valid&=(c>=0).all(1)&(lam>0).all(1)&np.isfinite(V).all(1)
        valid &= (V>0).all(1)&np.isfinite(beta)&(beta>0)
        valid &= np.isfinite(lam).all(1)&np.isfinite(c).all(1)
        if use4:
            # One redundant condition remains. Recover calendar trend at the reference age.
            gap=np.log(V[:,0]*V[:,3]/(V[:,1]*V[:,2]))
        else:
            gap=np.full(len(r),np.nan)
    return valid,beta,V,lam,c,gap
def pop(trend,dep,start):
    return start*np.array([1,np.exp(-dep),np.exp(trend),np.exp(trend-dep)])
