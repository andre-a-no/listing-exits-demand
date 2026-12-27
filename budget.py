"""Common exposure budgets across three designs. No market data."""
from pathlib import Path
import numpy as np, csv
import experiment as simple
import shifted
OUT=Path(__file__).parent/'results'
OUT.mkdir(exist_ok=True)
N=10000
seed=24122601
gaps=[-.08,0.,.02,.08]
plans=['fixed12','shifted12','extra13']
rows=[]
def trial(trend,plan,total,spread,rng):
    V0=simple.pop(trend,.20,85.)
    n=total//(13 if plan=='extra13' else 12)
    assert n*(13 if plan=='extra13' else 12)==total
    if plan=='shifted12':
        rates=shifted.rates_from_u(np.log(shifted.centers/V0),simple.B,simple.a0,simple.l0)
    else:
        rates=simple.rates(V0)[:,:3]
    assert rates.shape==(4,3)
    # Sensitivity: within each triple the withdrawal hazard shifts with price rank.
    rates=rates+spread*np.arange(-1,2)
    assert rates.min()>0
    def obs(r,size):
        cnt=rng.binomial(n,-np.expm1(-r),size)
        return -np.log1p(-(cnt+.5)/(n+1))
    R=obs(rates,(N,4,3))
    if plan=='extra13':
        r4=simple.rates(V0)[0,3]+2*spread
        R=np.pad(R,((0,0),(0,0),(0,1)),constant_values=np.nan)
        R[:,0,3]=obs(r4,N)
    if plan=='shifted12':
        valid,beta,V,la,c=shifted.estimate(R)
    else:
        valid,beta,V,la,c,_=simple.fit(R,plan=='extra13')
    with np.errstate(all='ignore'):
        deltaV=np.max(np.abs(V/V0-1),axis=1)
        deltaLam=np.max(np.abs(la/simple.l0-1),axis=1)
        deltaG=np.abs(np.log(V[:,2]/V[:,0])-trend)
    ok=valid&(deltaV<=.10)&(deltaLam<=.20)&(deltaG<=.05)
    assert not np.any(ok&(~valid))
    row=[total,trend,spread,plan,n,N,int(valid.sum()),int(ok.sum()),valid.mean()*100,ok.mean()*100,100*np.sqrt(ok.mean()*(1-ok.mean())/N)]
    row += [np.median(x[valid])*100 if valid.any() else np.nan for x in [deltaV,deltaLam,deltaG]]
    return row
for total in [15600,156000,1248000]:
 for i,(g,spread) in enumerate([(g,0.) for g in gaps]+[(.02,.025)]):
    for j,k in enumerate(plans):
        rng=np.random.default_rng([seed,total,i,j])
        rows.append(trial(g,k,total,spread,rng))
assert len(rows)==45
with (OUT/'budget.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow('budget,G,slope,plan,n_per_rate,trials,valid,success,valid_pct,success_pct,mc_se_pp,median_max_V_error_pct,median_max_lambda_error_pct,median_log_change_error_x100'.split(','))
 w.writerows(rows)
for row in rows:
 if row[0]==1248000:print(*row[:4],*(round(t,2) for t in row[8:10]))
