"""Exact cycle test for rational triples on a connected bipartite graph.

Use pairs (date, physical_age) as keys. The first age in the input is the
reference. Supply exact integers, Fraction, sympy.Rational or decimal strings,
not empirical point estimates. Conditional on known rates (per time unit).
The polynomial and admissibility tests are exact; reconstruction prints floats.
"""
from collections import defaultdict,deque
from math import log,exp
import sympy as sp

W=sp.Symbol("W")
def rational(x):
    if isinstance(x,float):
        raise TypeError("Use exact rational input; noisy samples need estimation.")
    return sp.Rational(x)
def solve(data,p0=100.,ratio=1.12):
    if not data or p0<=0 or ratio<=1:raise ValueError("Check data, price and spacing")
    graph=defaultdict(list)
    R={};z={};edges={};r={}
    def empty(reason):return dict(status="incompatible",reason=reason)
    bound=sp.oo
    for e,raw in data.items():
        i,j=e
        a,b,c=r[e]=tuple(map(rational,raw))
        if not (a>b>c>0): return empty("rates must strictly decrease and be positive")
        R[e]=(a-b)/(b-c)
        z[e]=(R[e]-1)/(R[e]+1)
        if z[e]:bound=min(bound,1/z[e]**2)
        A=('date',i);B=('age',j)
        edges[e]=(A,B)
        graph[A].append((B,e));graph[B].append((A,e))
    root=next(iter(edges.values()))[1]
    queue=deque([root]);seen={root};tree=[];adj=defaultdict(list)
    while queue:
        a=queue.popleft()
        for b,e in graph[a]:
            if b in seen:continue
            seen.add(b);queue.append(b);tree.append((a,b,e))
            adj[a].append((b,e));adj[b].append((a,e))
    if len(seen)!=len(graph):raise ValueError("Disconnected effects: use a normalization in each component")
    def path(source,target):
        todo=deque([(source,[])]);done={source}
        while todo:
            u,path0=todo.popleft()
            if u==target:return path0
            for v,e in adj[u]:
                if v not in done:
                    done.add(v);todo.append((v,path0+[e]))
        raise RuntimeError
    P=[];on_tree={e for _,_,e in tree}
    for e,(a,b) in edges.items():
        if e in on_tree: continue
        cycle=[e]+path(b,a)
        coeff=[sp.Integer(1)]
        for ix,t in enumerate(cycle):
            y=z[t]*(-1)**ix
            coeff=[s+y*j for s,j in zip(coeff+[0],[0]+coeff)]
        P.append(sp.Poly(sum(c*W**u for u,c in enumerate(coeff[1::2])),W,domain=sp.QQ))
    def admissible(ww):
        if not (ww>1 and ww<bound):return False
        for e,(a,b,c) in r.items():
            # q >= a/(R*c). For a > R*c this bounds W from above.
            if a>R[e]*c and ww>((a+R[e]*c)/(a-R[e]*c))**2:return False
        return True
    D=sp.Poly(0,W,domain=sp.QQ)
    for poly in P:D=sp.gcd(D,poly)
    output=dict(polynomials=[str(p.as_expr()) for p in P])
    if D.is_zero:
        incl=min([((a+R[e]*c)/(a-R[e]*c))**2 for e,(a,b,c) in r.items() if a>R[e]*c]+[sp.oo])
        return dict(**output,status='continuum',lower_open='1',upper=str(min(bound,incl)),upper_included=bool(incl<bound))
    roots=[u for u in D.sqf_part().real_roots() if admissible(u)]
    if not roots:return empty('no common admissible root')
    solutions=[]
    for u in roots:
        w=sp.sqrt(u);q=(w+1)/(w-1)
        beta=float(sp.log(q).evalf(40))/log(ratio)
        v={e:(1+w*z[e])/(1-w*z[e]) for e in edges}
        val={root:0.}
        for a,b,e in tree:val[b]=float(sp.log(v[e]).evalf(40))-val[a]
        M={i:p0*exp(-s/beta) for (key,i),s in val.items() if key=='date'}
        d={j:s/beta for (key,j),s in val.items() if key=='age'}
        cc={e:(q*R[e]*c-a)/(q*R[e]-1) for e,(a,b,c) in r.items()}
        lam={e:float(((r[e][1]-cc[e])*(1+v[e])).evalf(40)) for e in edges}
        solutions.append(dict(W=str(u),beta=beta,M=M,d=d,
            c={k:float(vv.evalf(40)) for k,vv in cc.items()},arrival=lam))
    return dict(**output,status='unique' if len(roots)==1 else 'multiple',solutions=solutions)

if __name__=='__main__':
    Q=sp.Rational
    def from_z(a):
        return 1+(1+a)/40,1,1-(1-a)/40
    example=dict(zip([(1,1),(2,1),(2,2),(3,2),(3,3),(1,3)],map(from_z,[
        -Q(1,3),-Q(71,166),-Q(1,12),-Q(1,6),Q(1,4),Q(5,12)])))
    check=solve(example)
    assert {sol['W'] for sol in check['solutions']}=={'4','1584/599'}
    print('six-cycle example:',check)
    # Reveal missing cell (1,2) under W=4.
    v=lambda z:(1+2*z)/(1-2*z)
    val=v(-Q(1,3))*v(-Q(1,12))/v(-Q(71,166))
    filled={**example,(1,2):from_z((val-1)/(2*(val+1)))}
    result=solve(filled)
    assert result['status']=='unique' and result['solutions'][0]['W']=='4'
    print('with cell (1,2):',result)
    tree=dict(list(example.items())[:-1])
    assert solve(tree)['status']=='continuum'
    assert solve({key:from_z(Q(1,10)) for key in example})['status']=='continuum'
    assert solve({**example,(1,2):from_z(Q(0))})['status']=='incompatible'
    print('tree, degenerate cycle and incompatible panel: OK')
