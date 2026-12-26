"""Tests for the December 20 v2 representation audit. Python 3.9+, no dependencies.

The wall computations use exact rational arithmetic at generic sample points.
The descent computation enumerates all subset paths in the stated degree range,
counting paths without cancellations. Neither check substitutes for the proofs.
"""
from fractions import Fraction as F
from itertools import combinations, product, accumulate
from collections import Counter
from math import prod


def delta(x):
    return prod(u-v for u, v in combinations(x, 2))


def elementary(x, r):
    return sum(prod(b) for b in combinations(x, r))


def cost(n):
    return sum(i*(i-1)//2 for i in n)


def vectors(N, r, order):
    return [n for n in product(range(-1, 3), repeat=N)
            if sum(n) == r and cost(n) == order]


def walls(N):
    edge = (1,-1)+(0,)*(N-2)
    target = (2,-1)+(0,)*(N-2)
    Q, t = F(2), F(3)
    h, g = F(5), F(3)
    X = [F(1), t] + [F(13+6*j) for j in range(N-2)]
    c = [F(0), g] + [F(31+13*j) for j in range(N-2)]
    B = vectors(N, 0, 1)
    L = vectors(N, 1, 0)
    D = vectors(N, 1, 1)
    neg = vectors(N, -1, 1)
    sub = lambda n,m: tuple(i-j for i,j in zip(n,m))
    for mult in [True, False]:
        x, step, coupling = (X,Q,t) if mult else (c,h,g)
        shift = lambda u,n,d: [xi*d**ni if mult else xi+d*ni for xi,ni in zip(u,n)]
        weight = lambda u,n: delta(shift(u,n,coupling))/delta(u)
        raw = sum(weight(x,n) for n in D if n == target)
        corr = sum(weight(x,n)*weight(shift(x,n,step),sub(target,n))
                   for n in B if sub(target,n) in L)
        if mult:
            ans = (Q**2-1)/(Q**2/t-1)*prod((t*Q-v)/(Q-v) for v in X[2:])
            Y = sum(xi*(Q**ni-1)/(Q-1) for xi,ni in zip(X,target))
        else:
            ans = 2*h/(2*h-g)*prod(1+g/(h-v) for v in c[2:])
            Y = sum(ni*xi for xi,ni in zip(c,target))+h*(sum(i*i for i in target)-1)/2
        assert raw-corr == ans != 0
        assert prod(Y-v for v in x) != 0
    # Solve D(z) B_r(z) = D_with_insertion(z) in the bidegrees needed
    # for [omega z^0]. Use (-z) as variable, so all path signs below
    # are those of left inversion.
    shiftX = lambda x,n,q: [xi*q**ni for xi,ni in zip(x,n)]
    wt = lambda x,n: delta(shiftX(x,n,t))/delta(x)
    for r in range(1,N+1):
        def single(x,n):
            return wt(x,n)*(elementary(shiftX(x,n,t),r)-elementary(shiftX(x,n,Q),r))
        value = single(X,edge)
        for n in L + neg:
            m = sub(edge,n)
            if m in (neg if n in L else L):
                value -= wt(X,n)*single(shiftX(X,n,Q),m)
        expected = (Q-1)*(1/t-1/Q)*X[1]*elementary(X[2:],r-1)
        assert value == expected and (value == 0) == (r == N)


def compositions(N,d):
    if N == 1:
        yield (d,)
        return
    for i in range(d+1):
        for rest in compositions(N-1,d-i):
            yield (i,)+rest


def order(n):
    return tuple(sorted(range(len(n)), key=lambda i: (-n[i],i)))


def inversions(s):
    return sum(a>b for a,b in combinations(s,2))


def triangular(N,limit):
    count = 0
    for d in range(limit+1):
        for n in compositions(N,d):
            if min(n) != 0:
                continue
            count += 1
            s = order(n)
            a = [0]*N
            for j in reversed(range(N-1)):
                a[s[j]] = a[s[j+1]] + (s[j]>s[j+1])
            lam = [n[i]-a[i] for i in s]
            assert lam[-1] == 0 and lam == sorted(lam,reverse=True)
            paths = Counter({tuple(a):1})
            for r in range(1,N):
                for _ in range(lam[r-1]-lam[r]):
                    new = Counter()
                    for u, multiplicity in paths.items():
                        for I in combinations(range(N),r):
                            v = tuple(x+(i in I) for i,x in enumerate(u))
                            new[v] += multiplicity
                    paths = new
            assert paths[n] == 1
            for v in paths:
                if v == n or min(v)>0:
                    continue
                if sorted(v) == sorted(n):
                    assert inversions(order(v)) > inversions(s)
                else:
                    assert all(x<=y for x,y in zip(accumulate(sorted(v,reverse=True)),
                                                   accumulate(sorted(n,reverse=True))))
    return count



def additive(N,limit):
    """Compute every shift in B_i B_j, degree by degree at a sample point."""
    from functools import lru_cache
    from collections import defaultdict
    from math import isqrt
    h,g = F(5),F(3)
    zero = (0,)*N
    moves = [[] for _ in range(limit+1)]
    for n in product(range(-isqrt(limit),isqrt(limit)+1),repeat=N):
        order = sum(k*k for k in n)
        if order<=limit:
            moves[order].append(n)
    def add(a,b):
        return tuple(i+j for i,j in zip(a,b))
    @lru_cache(None)
    def coords(x):
        return tuple(a+h*k for a,k in zip(base,x))
    @lru_cache(None)
    def raw(r,j,x):
        c = coords(x)
        result = {}
        for n in moves[j]:
            shifted = tuple(u+g*v for u,v in zip(c,n))
            result[n] = (-1)**(sum(n)%2)*delta(shifted)*elementary(shifted,r)/delta(c)
        return result
    @lru_cache(None)
    def op(r,j,x):
        # L_0 B_r = L_r. Left coefficients shift all arguments on their right.
        values = defaultdict(F,raw(r,j,x))
        for k in range(1,j+1):
            for n,a in raw(0,k,x).items():
                for m,b in op(r,j-k,add(x,n)).items():
                    values[add(n,m)] -= a*b
        return {n:a for n,a in values.items() if a}
    def compose(i,j,d):
        values = defaultdict(F)
        for k in range(d+1):
            for n,a in op(i,k,zero).items():
                for m,b in op(j,d-k,n).items():
                    values[add(n,m)] += a*b
        return {n:a for n,a in values.items() if a}
    base = tuple(F(i*i+12*i+2)+F(i+1,7) for i in range(N))
    for i,j in combinations(range(1,N+1),2):
        for d in range(limit+1):
            assert compose(i,j,d)==compose(j,i,d),(N,i,j,d)
    base = (F(0),g)+base[2:]
    for func in (op,raw,coords):
        func.cache_clear()
    for r in range(2,N+1):
        assert op(r,2,zero)[(1,-1)+zero[2:]] == h*(g-h)*elementary(base[2:],r-2)
    print('N =',N,'additive coordinates, all commutators through s^'+str(limit),'and wall values passed.')

if __name__ == '__main__':
    for N in range(2,7):
        walls(N)
        print('N =', N, 'both wall tests and all strip tests passed.')
    for N,limit in [(2,12),(3,9),(4,7),(5,6)]:
        print('N =', N, 'degree <=',limit, 'triangular basis labels checked:',triangular(N,limit))
    for N,d in [(2,6),(3,5),(4,4)]:
        additive(N,d)
