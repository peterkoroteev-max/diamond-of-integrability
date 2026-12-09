"""Certify cubic and quartic net shifts in the three-particle KS current.

First run verify_dell_omega3_boundary.py for the six outer orbits. The simple
shifted-diagonal pole bound is proved in the manuscript. It is used only to
choose the needed cusp order. The Laurent checks use the unreduced denominator
and exact signed integer arithmetic. For the fourth order the independent
two-winding recurrence leaves four shifts. A negative Jacobi degree disposes
of these at every order k >= 4 at which a first obstruction could occur.
No samples or external data are used.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import reduce
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess

from verify_dell_rank_three_second import paths_at_order, factored_program, gram, encode


def prepared(rows):
    signed = Counter()
    for s, d, n in rows:
        signed[tuple(sorted(d.elements())), tuple(sorted(n.elements()))] += s
    terms = [(s, Counter(d), Counter(n)) for (d,n),s in signed.items() if s]
    if not terms:
        return [], Counter()
    lcd = reduce(lambda x,y: x|y, (d for _,d,_ in terms))
    nums = [n+(lcd-d) for _,d,n in terms]
    common = reduce(lambda x,y: x&y, nums)
    return [(s,n-common) for (s,_,_),n in zip(terms,nums)], lcd


def simple_denominator(m, survivors, lcd):
    roots = {(1,0):(0,1), (1,1):(0,2), (0,1):(1,2)}
    den = []
    for v in sorted(lcd):
        a,b,k,_ = v
        i,j = roots[a,b]
        m2 = list(m)
        m2[i],m2[j] = m[j]+k,m[i]-k
        if tuple(m2) != m and tuple(sorted(m2,reverse=True)) in survivors:
            den.append(v)
    return den


def cusp_bound(paths, vs):
    shifts = []
    for _,d,n in paths:
        a = gram(list(n.elements()))
        b = gram(list(d.elements()))
        shifts.append(tuple(i-j for i,j in zip(a,b)))
    assert len(set(shifts)) == 1
    G = [x+y for x,y in zip(gram(vs), shifts[0])]
    def norm(v):
        return sum(v[i]*v[j]*G[4*i+j] for i in range(4) for j in range(4))
    # These two shears, together with the original first and second rows,
    # always have determinant one. Break ties by taking the shortest shear.
    shear = []
    diag = [G[0], G[5]]
    for c,d in [(1,0),(0,1)]:
        _,_,a,b = min((norm((a,b,c,d)),abs(a)+abs(b),a,b)
                      for a,b in product(range(-4,5),repeat=2))
        shear.append((a,b))
        diag.append(norm((a,b,c,d)))
    return len(vs),diag,shear,(sum(diag)-len(vs))//12


def make_job(m,rows,bound):
    choices = [a for a in range(-bound-2,bound+3) if a*(a-1)//2<=bound]
    max_abs = max(map(abs, choices))
    degree = sum(rows[0][1].values())
    # A bound on every partial sum of the factored program through this order.
    counts = [1]+[0]*bound
    for _ in range(degree):
        counts=[sum(counts[k-j] for a in choices if (j:=a*(a-1)//2)<=k)
                for k in range(bound+1)]
    assert sum(abs(s) for s,v in rows)*sum(counts)<2**127
    for _,f in rows:
        vs=list(f.elements())
        assert len(vs)==degree
        assert all(2*max_abs*sum(abs(v[i]) for v in vs)<1024 for i in range(4))
    pp=factored_program(rows)
    return '\n'.join([','.join(map(str,m))+f' {bound} {len(pp)}']
                    +[f'{op} {v}' for op,v in pp])


def main():
    base=Path(__file__).parent
    compiler=shutil.which('clang++') or shutil.which('g++')
    if not compiler: raise SystemExit('A C++17 compiler is required.')
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--order', type=int, choices=(3,4), default=3)
    order=parser.parse_args().order
    paths=paths_at_order(order)
    survivors={m for m in paths if m[0]-m[-1] < (6 if order==3 else 4)}
    if order==4:
        assert survivors=={(3,0,0),(2,2,-1),(2,1,0),(1,1,1)}
        for m in sorted(survivors, reverse=True):
            _,lcd=prepared(paths[m])
            vs=simple_denominator(m,survivors,lcd)
            direction=(m[1]-m[0],m[2]-m[1],2,1)
            def norm(v):
                return sum(a*b for a,b in zip(v,direction))**2
            den_degree=sum(map(norm,vs))
            for _,d,n in paths[m]:
                assert sum(map(norm,n.elements()))-sum(map(norm,d.elements()))==-(6*order+4)
            assert den_degree-(6*order+4)<0
            print(m,'degree at quartic order',den_degree-(6*order+4),
                  '; decreases by 6 per subsequent winding',flush=True)
            survivors.remove(m)
        print('Quartic obstruction excluded. The same signs hold in every higher order.')
        return
    assert len(paths)==13 and len(survivors)==7
    with TemporaryDirectory() as tmp:
        binary=Path(tmp)/'dell_theta'
        subprocess.run([compiler,'-std=c++17','-O3',str(base/'dell_theta_polynomials.cpp'),
                        '-o',str(binary)],check=True)
        for m in sorted(survivors, key=lambda v:(v[0]-v[-1],v), reverse=True):
            rows,lcd=prepared(paths[m])
            vs=simple_denominator(m,survivors,lcd)
            M,diag,shear,bound=cusp_bound(paths[m],vs)
            assert 0<=bound<={3:2,4:5}[order]
            job=make_job(m,rows,bound)
            rr=subprocess.run([str(binary)],input=job+'\n',text=True,capture_output=True,check=True)
            assert rr.stdout.strip()==','.join(map(str,m))
            print(m,'words',len(paths[m]),'simple divisors',M,'diagonal',diag,
                  'cusp order',bound,'shears',shear,flush=True)
            survivors.remove(m)
        assert not survivors
    print(f'All interior orbits at momentum order {order} certified.')

if __name__=='__main__':
    if not __debug__: raise SystemExit('Run without -O.')
    main()
