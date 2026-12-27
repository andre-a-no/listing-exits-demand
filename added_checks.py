"""Numerical cross-checks of the decision formulas, singular examples and design bound."""
import numpy as np
from math import tanh, atanh, sinh, expm1, exp, log, sqrt
from itertools import product
from pathlib import Path
import math
import experiment as simple
import regions
import csv
import sympy as sy
from scipy.optimize import linprog

def check_six_cycles():
    t,W=sy.symbols('t W')
    R=sy.Rational
    for z,expected in [
        ([-R(1,3),-R(71,166),-R(1,12),-R(1,6),R(1,4),R(5,12)],(W-4)*(599*W-1584)/573696),
        ([-R(3,14),-R(1,4),-R(3,14),-R(1,8),-R(1,22),-R(1,10)],3*(W-4)**2/49280)]:
        f=sy.Poly(sy.prod(1+t*b*(-1)**i for i,b in enumerate(z)),t)
        p=sum(W**i*f.nth(2*i+1) for i in range(3))
        assert sy.expand(p-expected)==0
        for w2 in sy.solve(p,W):
            w=sy.sqrt(w2)
            assert w>1
            q=(w+1)/(w-1)
            for x in z:
                assert abs(w*x)<1
                rate_low=1+R(1,40)*(1+x)
                rate_high=1-R(1,40)*(1-x)
                assert rate_high*q*(1+x)/(1-x)>rate_low
        print('Exact feasible cycle polynomial',sy.factor(p))
    c=R(4,7)
    assert R(3,4)+3*c/16==1-c/4==R(6,7)<R(9,10)<R(15,16)

def check_flat():
    r=simple.rates(simple.pop(0.,.20,85.))[:,:3]
    R=(r[:,0]-r[:,1])/(r[:,1]-r[:,2])
    z=simple.Z(r)
    for beta,target in [(8.,83.3506),(24.,82.3680),(120.,82.3416)]:
        q=1.25**beta
        w=(q+1)/(q-1)
        v=(1+w*z)/(1-w*z)
        V=100*v**(-1/beta)
        c=r[:,2]-(r[:,0]-r[:,2])/(q*R-1)
        lam=(r[:,1]-c)*(1+v)
        assert np.all(c>0) and np.all(lam>0)
        np.testing.assert_allclose(V[:2],V[2:])
        recovered=c[:,None]+lam[:,None]/(1+(np.array([80.,100.,125.])/V[:,None])**beta)
        np.testing.assert_allclose(r,recovered,rtol=0,atol=2e-13)
        x=.025+r[0,1]
        value=80+(20*(r[0,1]-c[0])-2)*(-expm1(-x)/x)
        print('Flat market',beta,c[0],value)
        assert round(value,4)==target
        if beta==24:assert round(c[0],5)==.20173

def check_menu():
    rows=list(csv.DictReader((Path(__file__).parent/'results'/'decision.csv').open()))
    Q=80.5
    pay=np.array([float(row['value112']) for row in rows])
    A=-expm1(-(.025+29/30))/(.025+29/30)
    assert np.allclose([80+(32*(29/30-float(row['c']))-2)*A for row in rows],pay,rtol=0,atol=2e-12)
    g=pay.max()-Q
    loss=Q-pay.min()
    u=g/(g+loss)
    val=g*loss/(g+loss)
    lp=linprog([0.,1.],A_ub=[[loss,-1.],[-g,-1.]],b_ub=[0.,-g],bounds=[(0,1),(0,None)],method='highs')
    assert lp.success and max(abs(lp.x-[u,val]))<1e-11
    assert round(u,4)==.2364 and round(val,4)==.1994
    print('Wait probability and maximum regret',u,val)

def check_multiplicity():
    t,W=sy.symbols('t W')
    for m in range(1,6):
        k=m+1
        a=[5+3*j for j in range(k)]
        even=sy.prod(1-t*t/s**2 for s in a)
        odd=t*(t*t-4)**m
        endpoints=[s+j for s in a for j in (-1,1)]
        eps=min(abs(even.subs(t,x)/odd.subs(t,x)) for x in endpoints)/2
        f=sy.Poly(even+eps*odd,t)
        # 2k disjoint brackets, checked exactly. Hence the associated contrasts are feasible for small tau.
        assert all(f.eval(sign*s-1)*f.eval(sign*s+1)<0 for sign,s in product([-1,1],a))
        p=sum(f.nth(2*i+1)*W**i for i in range(k))
        assert sy.simplify(p-eps*(W-4)**m)==0
        print('Cycle',2*k,'multiplicity',m,'positive epsilon',eps)

def check_design():
    h=log(1.25)
    rng=np.random.default_rng(20261224)
    count=0
    for _ in range(5000):
        beta=rng.uniform(1,9); b=rng.uniform(1,10)
        L=rng.uniform(.02,.5); g=rng.uniform(0,L)
        a=tanh(beta*h/2)/tanh(b*h/2)
        def T(u):return 2/b*atanh(a*tanh(beta*u/2))
        d1,d2=L-g,g
        x1,x2=rng.uniform(-.45,.45,2)
        ends=[x1,x1+d1,x2,x2+d2]
        if max(abs(a*tanh(beta*x/2)) for x in ends)>=1:continue
        obs=abs(L-T(x1+d1)+T(x1)-T(x2+d2)+T(x2))
        center=abs(L-2*T(d1/2)-2*T(d2/2))
        mid=abs(L-4*T(L/4))
        linear=L*abs(1-beta*a/b)
        assert obs+1.e-10>=center and center+1.e-10>=mid and mid+1.e-10>=linear
        count+=1
    assert count>1500
    print('Separation checks',count)
def numerical_guard():
    q=(1+.000101)/(1-.000101)
    r=.1+1/(1+2*q**np.arange(-1,3,dtype=float))
    assert not simple.fit(np.tile(r,(1,4,1)),True)[0][0]
    # The diagnostic for retaining a generating bin must accept an explicit coordinate.
    truth=.25
    rates=simple.rates(simple.pop(0.,.20,85.)).ravel().reshape(4,4)[:,:3].reshape(1,-1)
    lo,hi=rates-.000001,rates+.000001
    v=regions.project(lo,hi,'fixed12',truth_k=truth)
    assert len(v)==7
    assert not v[4][0] and regions.project(lo,hi,'fixed12',truth_k=regions.K)[4][0]
    all_rates=simple.rates(simple.pop(0.,.20,85.))[0]
    r=all_rates[1]
    a=-expm1(-r-.025)/(r+.025)
    tolerance=r-all_rates[3]-(2+2.5/a)/20
    assert round(tolerance,5)==.04240
    print('Critical withdrawal allowance',tolerance)
if __name__=='__main__':
    check_six_cycles();check_flat();check_menu();check_multiplicity();check_design();numerical_guard()
    print('Additional checks passed.')
