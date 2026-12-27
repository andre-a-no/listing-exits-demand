"""Recompute all manuscript tables on a temporary copy."""
from pathlib import Path
import csv, math, sys, os, subprocess, shutil, tempfile
if not __debug__:raise SystemExit("Run Python without -O.")
root=Path(__file__).resolve().parent
def table(p):
    with p.open(newline='') as f:return list(csv.reader(f))
def same(a,b):
    if a==b:return True
    try:return math.isclose(float(a),float(b),rel_tol=1.e-8,abs_tol=1.e-9)
    except ValueError:return False
with tempfile.TemporaryDirectory() as name:
    dest=Path(name)
    for p in root.glob('*.py'):shutil.copyfile(p,dest/p.name)
    for script in ('solve_graph','decision_pair','shifted','budget','regions','added_checks','direct'):
        print('Running',script,flush=True)
        subprocess.run([sys.executable,script+'.py'],cwd=dest,check=True,stdout=subprocess.DEVNULL,
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    for fn,n in [('decision.csv',2),('budget.csv',45),('regions.csv',36),('direct.csv',6)]:
        a,b=[table(t/'results'/fn) for t in (root,dest)]
        assert len(a)==len(b)==n+1
        for line,(r,s) in enumerate(zip(a,b),1):
            assert len(r)==len(s) and all(same(x,y) for x,y in zip(r,s)),(fn,line,r,s)
        print(fn,n,'rows OK')
print('All checks passed.')
