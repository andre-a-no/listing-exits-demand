"""Six-cycle decision example. Illustrative cash units."""
import sympy as sp
from math import exp,expm1, log
from scipy.optimize import minimize_scalar,brentq
from scipy.integrate import quad
from solve_graph import solve
from pathlib import Path
import csv
out=Path(__file__).parent/'results'
out.mkdir(exist_ok=True)
q=sp.Rational
def triple(z):return 1+(1+z)/40,1,1-(1-z)/40
data=dict(zip([(1,1),(2,1),(2,2),(3,2),(3,3),(1,3)],map(triple,[-q(1,3),-q(71,166),-q(1,12),-q(1,6),q(1,4),q(5,12)])))
ans=solve(data)
assert ans['status']=='multiple'
print('cycle polynomial',ans['polynomials'])
assert {s['W'] for s in ans['solutions']}=={'4','1584/599'}
S=80; Q=80.5; rho=.025; H=1
rows=[]
for sol in ans['solutions']:
    beta=sol['beta'];V=sol['M'][1];c=sol['c'][1,1];lam=sol['arrival'][1,1]
    err=[]
    for e,rs in data.items():
        i,j=e
        for p,r in zip([100/1.12,100,112],rs):
            fit=sol['c'][e]+sol['arrival'][e]/(1+(p/sol['M'][i]*exp(sol['d'][j]))**beta)
            err.append(abs(float(r)-fit))
    assert max(err)<1.e-12
    D=lambda p:lam/(1+(p/V)**beta)
    def value(p):
        a=rho+c+D(p)
        return S+((p-S)*D(p)-rho*S)*(-expm1(-a*H))/a
    def integral(p):
        a=rho+c+D(p)
        return quad(lambda t:(p*D(p)+S*c)*exp(-a*t),0,H)[0]+S*exp(-a*H)
    for p in (10,80,100,112,150,300):assert abs(value(p)-integral(p))<1e-10
    fit=minimize_scalar(lambda p:-value(p),bounds=(60,250),method='bounded')
    t=(lam*V/(rho*S*beta))**(1/(beta-1))
    bound=lam*(V*t*(1-1/beta)-S)-rho*S
    best=-fit.fun
    if sol['W']=='4':
        assert value(112)>Q and best>Q
        assert abs(D(112)-.1)<1.e-13
    else:
        assert lam<.103 and V<111 and 12<beta<13 and t<.95
        assert bound<0 and best<S
        assert q(103,1000)*111/24<q(95,100)**12
        assert q(103,1000)*(111*q(12,13)*q(95,100)-80)<2
    print(sol['W'],'residual',max(err),'V112',value(112),'max sign numerator',bound,'numerical optimum',fit.x,best)
    rows.append([sol['W'],beta,V,c,lam,D(112),D(112)+c,value(112),fit.x,best,bound,D(100*1.12**2)+c,max(err)])
with (out/'decision.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow('W,beta,V,c,lambda,d112,r112,value112,optimizer_60_250,maxvalue_60_250,analytic_sign_max,extra_rate,residual'.split(','));w.writerows(rows)
assert abs(rows[0][11]-rows[1][11])>.001
print('two predictions at fourth price',rows[0][11],rows[1][11])
