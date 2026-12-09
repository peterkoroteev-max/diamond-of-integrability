"""Exact normal-ordered commutator coefficients on the p=0 boundary.

The positional variables x_i/x_{i+1}, Q, and t are independent Laurent
indeterminates. The C++ integer polynomial engine is shared with the
position-elliptic check. Its series order here is zero, so each factor
is exactly 1 minus its Laurent monomial. No numerical samples.
"""
from collections import Counter, defaultdict
from functools import reduce
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import shutil
import subprocess


def compositions(k, n):
    if n == 1:
        yield (k,)
    else:
        for d in range(k+1):
            for tail in compositions(k-d,n-1):
                yield (d,)+tail


def paths(N, r, s, order):
    modes = defaultdict(list)
    options = [n for n in range(-order-1,order+3) if n*(n-1)//2<=order]
    for n in product(options, repeat=N):
        w = sum(a*(a-1)//2 for a in n)
        if w<=order:
            modes[w,sum(n)].append(n)
    ans = defaultdict(Counter)
    pairs = list(combinations(range(N),2))
    for h in range(order+1):
        for ds in compositions(order,h+2):
            if 0 in ds[1:-1]:
                continue
            for a,b,sign in ((r,s,1),(s,r,-1)):
                for path in product(*(modes[d,l] for d,l in zip(ds,(a,)+(0,)*h+(b,)))):
                    m = tuple(map(sum,zip(*path)))
                    if any(i<j for i,j in zip(m,m[1:])):
                        continue
                    prefix = (0,)*N
                    den,num = [],[]
                    for n in path:
                        for i,j in pairs:
                            u = n[i]-n[j]
                            if u:
                                v = tuple(int(i<=l<j) for l in range(N-1))+(prefix[i]-prefix[j],)
                                num.append(v+(u,))
                                den.append(v+(0,))
                        prefix = tuple(x+y for x,y in zip(prefix,n))
                    ans[m][tuple(sorted(den)),tuple(sorted(num))]+=sign*(-1)**h
    return ans


def program(rows, enc):
    common = reduce(lambda a,b:a&b,(f for _,f in rows))
    if common:
        return program([(s,f-common) for s,f in rows],enc)+[('mul',enc(v)) for v in common.elements()]
    freq = Counter()
    for _,f in rows:
        freq.update(f.keys())
    if not freq:
        return [('const',sum(s for s,_ in rows))]
    v = max(freq,key=freq.get)
    return program([(s,f) for s,f in rows if f[v]],enc)+program([(s,f) for s,f in rows if not f[v]],enc)+[('add',0)]


def verify(N,r,s,k,binary,stats_only=False):
    orbits = paths(N,r,s,k)
    max_length = 0
    jobs = []
    for m, raw in sorted(orbits.items()):
        terms = [(sign,Counter(d),Counter(n)) for (d,n),sign in raw.items() if sign]
        if not terms:
            continue
        lcd = reduce(lambda a,b:a|b,(d for _,d,_ in terms))
        rows = [(sign,n+(lcd-d)) for sign,d,n in terms]
        common = reduce(lambda a,b:a&b,(f for _,f in rows))
        rows = [(s,f-common) for s,f in rows]
        # Mixed-radix encoding is linear. Two possible exponents differ by
        # less than the radix in each digit, also in intermediate products.
        abs_bound = [max(sum(abs(v[i])*n for v,n in f.items()) for _,f in rows) for i in range(N+1)]
        steps=[1]
        for b in abs_bound[:-1]:
            steps.append(steps[-1]*(2*b+1))
        enc=lambda v:sum(a*b for a,b in zip(v,steps))
        assert sum(a*b for a,b in zip(abs_bound,steps))<2**63
        degree=max(f.total() for _,f in rows)
        assert sum(abs(sign)*2**f.total() for sign,f in rows)<2**127
        max_length=max(max_length,degree)
        if not stats_only:
            ops=program(rows,enc)
            jobs.append(' '.join(map(str,m)).replace(' ','.')+' 0 '+str(len(ops))+'\n'+'\n'.join(f'{op} {v}' for op,v in ops))
    if not stats_only:
        run=subprocess.run([binary], input='\n'.join(jobs)+'\n',text=True,capture_output=True,check=True)
        assert len(run.stdout.splitlines())==len(jobs)
    print(f'N={N} modes {r},{s} order {k}, {len(orbits)} orbits, max {max_length} factors',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',nargs='*',help='N,r,s,k (repeatable)')
    p.add_argument('--stats',action='store_true')
    args=p.parse_args()
    cases=[tuple(map(int,a.split(','))) for a in args.case] if args.case else [(3,1,2,3),(3,1,2,4),(4,1,2,1),(4,1,3,1),(4,2,3,1)]
    with TemporaryDirectory() as tmp:
        binary=str(Path(tmp)/'laurent')
        if not args.stats:
            source=Path(__file__).with_name('dell_theta_polynomials.cpp')
            subprocess.run([shutil.which('clang++') or 'g++','-std=c++17','-O3',str(source),'-o',binary],check=True)
        for case in cases:
            verify(*case,binary,args.stats)
