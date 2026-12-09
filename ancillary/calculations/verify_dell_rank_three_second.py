"""Certify the full position-elliptic rank-three commutator at order omega^2.

Run with Python 3 and a C++17 compiler supporting signed __int128.
No parameter evaluations, third-party libraries or external data are used.
"""
from collections import Counter, defaultdict
from functools import reduce
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from check_dell_rank_three_elliptic import PAIRS, encode, gram, winding


def paths_at_order(order):
    modes = defaultdict(list)
    for row in product(range(-order-1, order+3), repeat=3):
        if winding(row) <= order:
            modes[winding(row), sum(row)].append(row)
    result = defaultdict(list)
    # Expand D_r (1+(D_0-1))^{-1} D_s by the formal geometric series.
    for inner in range(order+1):
        for orders in product(range(order+1), repeat=inner+2):
            if sum(orders) != order or any(d == 0 for d in orders[1:-1]):
                continue
            for r, s, sign in ((1, 2, 1), (2, 1, -1)):
                totals = (r,) + (0,)*inner + (s,)
                for path in product(*(modes[key] for key in zip(orders,totals))):
                    m = tuple(map(sum, zip(*path)))
                    if m != tuple(sorted(m,reverse=True)):
                        continue
                    den, num = Counter(), Counter()
                    prefix = [0]*3
                    for n in path:
                        for i,j in PAIRS:
                            d = n[i]-n[j]
                            if d:
                                v = int(i==0), int(j==2), prefix[i]-prefix[j]
                                den[v+(0,)] += 1
                                num[v+(d,)] += 1
                        prefix = [a+b for a,b in zip(prefix,n)]
                    same = den & num
                    result[m].append((sign*(-1)**inner,den-same,num-same))
    return result


def factored_program(rows):
    """Produce a postfix expression with the same signed sum of products."""
    common = reduce(lambda a,b:a&b, (f for _,f in rows))
    if common:
        reduced = [(s,f-common) for s,f in rows]
        return factored_program(reduced) + [('mul',encode(v)) for v in common.elements()]
    if len(rows)==1:
        return [('const',rows[0][0])]
    frequency = Counter()
    for _,f in rows:
        frequency.update(f.keys())
    if not frequency:
        return [('const',sum(s for s,_ in rows))]
    pivot = max(frequency,key=frequency.get)
    with_pivot = [(s,f) for s,f in rows if f[pivot]]
    without = [(s,f) for s,f in rows if not f[pivot]]
    return factored_program(with_pivot)+factored_program(without)+[('add',0)]


def certificate(net_shift,paths):
    signed = Counter()
    for sign,den,num in paths:
        signed[tuple(sorted(den.elements())),tuple(sorted(num.elements()))] += sign
    terms = [(s,Counter(d),Counter(n)) for (d,n),s in signed.items() if s]
    info = {'shift':net_shift,'initial_terms':len(paths),'distinct_terms':len(terms)}
    if not terms:
        return info,None
    lcd = reduce(lambda a,b:a|b,(d for _,d,_ in terms))
    numerators = [n+(lcd-d) for _,d,n in terms]
    common = reduce(lambda a,b:a&b,numerators)
    rows = [(s,n-common) for (s,_,_),n in zip(terms,numerators)]
    factors = list(rows[0][1].elements())
    degree = len(factors)
    G = gram(factors)
    linear_sum = tuple(map(sum,zip(*factors)))
    order = (sum(G[::5])-degree)//12
    assert order >= 0
    choices = [n for n in range(-order-1,order+3) if n*(n-1)//2<=order]
    max_abs = max(map(abs,choices))
    # At every intermediate step each coefficient is bounded by the total
    # number of expanded products, counted with multiplicity. Signed 128-bit
    # integer accumulation is therefore exact, also for partial sums.
    assert sum(abs(s) for s,_ in rows)*len(choices)**degree < 2**127
    for _,numerator in rows:
        factors = list(numerator.elements())
        assert len(factors)==degree and gram(factors)==G
        assert tuple(map(sum,zip(*factors)))==linear_sum
        for i in range(4):
            assert 2*max_abs*sum(abs(v[i]) for v in factors)<1024
    info.update(degree=degree,diagonal=G[::5],position_order=order)
    ops = factored_program(rows)
    name = ','.join(map(str,net_shift))
    data = [f'{name} {order} {len(ops)}']+[f'{op} {v}' for op,v in ops]
    return info,'\n'.join(data)


def main():
    compiler = shutil.which('clang++') or shutil.which('g++')
    if not compiler:
        raise SystemExit('Use clang++ or g++ to compile the integer-polynomial verifier.')
    checks = [certificate(m,paths) for m,paths in sorted(paths_at_order(2).items())]
    jobs = [job for _,job in checks if job is not None]
    source = Path(__file__).with_name('dell_theta_polynomials.cpp')
    with TemporaryDirectory() as tmp:
        binary = Path(tmp)/'dell_theta_polynomials'
        subprocess.run([compiler,'-std=c++17','-O3',str(source),'-o',str(binary)],check=True)
        run = subprocess.run([str(binary)],input='\n'.join(jobs)+'\n',
                             text=True,check=True,capture_output=True)
        assert len(run.stdout.splitlines())==len(jobs)
    print(json.dumps([info for info,_ in checks],indent=2))


if __name__=='__main__':
    main()
