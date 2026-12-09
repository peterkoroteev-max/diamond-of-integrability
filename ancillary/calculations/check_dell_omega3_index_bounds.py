"""Finite obstruction orbits for [H_1,H_s] from elliptic indices at first winding failure.

The two-variable expansion bounds the spread of a first obstruction by three.
Each pass retains orbits for which no principal minor of the cleared theta
index is proved negative. The optional tail test certifies negativity on the
whole half-line, not merely at its endpoint. Uses integer arithmetic.
"""

from argparse import ArgumentParser
from itertools import combinations, combinations_with_replacement


def candidates(n, s):
    # The mean (s+1)/n is positive and at most one.
    # With spread at most three each entry lies in [-2,3].
    return {m for m in combinations_with_replacement(range(-2, 4), n)
            if sum(m) == 1+s and m[-1]-m[0] <= 3}


def twice_gram(m, active, k, s):
    n = len(m)
    g = [[0]*(n+1) for _ in range(n+1)]
    L = 2*n*k + n-1 + s*(n-s)
    B = 0
    for i, j in combinations(range(n), 2):
        d = m[i]-m[j]
        B += d*d
        v = [int(i<=r<j) for r in range(n-1)]
        for h in range(-3,4):
            if h == d:
                continue
            w = list(m)
            w[i], w[j] = m[j]+h, m[i]-h
            if tuple(sorted(w)) not in active:
                continue
            u = v+[h]
            for a in range(n):
                for b in range(n):
                    g[a][b] += 2*u[a]*u[b]
        for a, x in enumerate(v):
            g[a][n] += 2*x*d
            g[n][a] = g[a][n]
    g[n-1][n] = g[n][n-1] = B-L
    g[n][n] = 2*L
    return g


def det(a):
    """Fraction-free Gaussian elimination, including row pivots."""
    n = len(a)
    if not n:
        return 1
    a = [list(u) for u in a]
    p, sign = 1, 1
    for j in range(n-1):
        pivot = next((i for i in range(j,n) if a[i][j]), None)
        if pivot is None:
            return 0
        if pivot != j:
            a[j], a[pivot] = a[pivot], a[j]
            sign = -sign
        for i in range(j+1,n):
            for h in range(j+1,n):
                num = a[i][h]*a[j][j]-a[i][j]*a[j][h]
                assert num % p == 0
                a[i][h] = num//p
        p = a[j][j]
    return sign*a[-1][-1]


def witness(m, active, k, s, tail):
    gs = [twice_gram(m, active, k+i, s) for i in range(3 if tail else 1)]
    N = len(m)+1
    for q in range(1,N+1):
        for I in combinations(range(N),q):
            vals = [det([[g[a][b] for b in I] for a in I]) for g in gs]
            if vals[0] >= 0:
                continue
            # Winding dependence is confined to the final row and column.
            # Every determinant is quadratic at most; the indicated finite
            # differences certify strict negativity on k,k+1,... .
            if not tail or (vals[1]-vals[0] <= 0 and vals[2]-2*vals[1]+vals[0] <= 0):
                return I, vals
    return None


def eliminate(n, s, k, tail):
    active = candidates(n, s)
    while active:
        dropped = set()
        for m in sorted(active):
            w = witness(m, active, k, s, tail)
            if w:
                dropped.add(m)
                print('  remove', m[::-1], 'principal minor', w[0], 'values', w[1])
        if not dropped:
            break
        active -= dropped
    return sorted(m[::-1] for m in active)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('rank', type=int, nargs='?', default=3)
    p.add_argument('mode', type=int, nargs='?', default=2)
    p.add_argument('winding', type=int, nargs='?', default=4)
    p.add_argument('--at-order', action='store_true', help='single order instead of every higher winding')
    opt = p.parse_args()
    if not 1 < opt.mode < opt.rank or opt.winding < 1:
        p.error('require 1 < mode < rank and positive winding')
    print('surviving orbits:', eliminate(opt.rank, opt.mode, opt.winding, not opt.at_order))
