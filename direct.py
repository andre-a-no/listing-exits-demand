"""Finite binomial sums for the menu-only decision, no contact-shape assumption in the bound."""
from pathlib import Path
import numpy as np
from scipy.special import betaincinv
from scipy.stats import binom
import csv
root=Path(__file__).parent/'results'
root.mkdir(exist_ok=True)
def rate(price):return .14+1.45/(1+(price/85.)**8)
def factor(r):return -np.expm1(-r-.025)/(r+.025)
def lower(r,s):return 80+(20*np.maximum(0,r-s)-2)*factor(r)
def probability(n,other,tail):
    # Observations at p=100 and p=other have equal independent sample sizes.
    x=np.arange(n+1)
    ell=np.r_[0.,-np.log1p(-betaincinv(x[1:],n-x[1:]+1,tail))]
    # Complementary quantile construction avoids upper-tail cancellation.
    high=np.r_[-np.log(betaincinv(n-x[:-1],x[:-1]+1,tail)),np.inf]
    assert (np.diff(ell)>0).all() and (np.diff(high)>0).all()
    # lower(ell[x], high[y])>82.5 iff high[y]<threshold[x].
    threshold=ell-(2+2.5/factor(ell))/20
    cut=np.searchsorted(high,threshold,side='left')-1
    assert np.all(lower(ell,high[cut+1])<=82.5+1e-12)
    assert np.all(lower(ell[cut>=0],high[cut[cut>=0]])>82.5-1e-12)
    p=-np.expm1(-rate(100));q=-np.expm1(-rate(other))
    weight=binom.pmf(x,n,p)
    assert abs(weight.sum()-1)<2e-10
    good=binom.cdf(cut,n,q)
    # Independent summation in the other order.
    y0=np.searchsorted(threshold,high,side='right')
    prob=float(weight@good)
    check=float(binom.pmf(x,n,q)@binom.sf(y0-1,n,p))
    assert abs(prob-check)<2e-10
    return min(1.,prob)
if __name__=='__main__':
    rows=[]
    for N in [15600,156000,1248000]:
        for m,highest in [(12,125.),(13,156.25)]:
            v=lower(rate(100),rate(highest))
            assert abs(v-(82.3415681 if m==12 else 83.17488295))<1e-6
            common=probability(N//m,highest,.025/m)
            dedicated=probability(N//m,highest,.025)
            assert common<=dedicated+1.e-10
            rows.append([N,m,N//m,highest,v,common,dedicated])
            print(rows[-1])
    with (root/'direct.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('N groups per_group maximum_price infimum simultaneous_CP targeted_CP'.split())
        w.writerows(rows)
