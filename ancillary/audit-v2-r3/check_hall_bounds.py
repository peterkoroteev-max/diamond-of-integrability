"""Exact finite examples for Theorem 1.48 and Lemma 10.15. Python 3.10+.

The commuting alternant is tested at distinct integer letters. Replacing p
by p times their product makes every coefficient integral. The shift check
uses rational numbers and compares a coefficient in the actual ordered
product with its two shuffle factors. No assertion of generic injectivity
is inferred from these examples.
"""
from fractions import Fraction as F
from itertools import permutations, combinations
from math import prod


def partitions(n, cap):
    if not n:
        yield ()
    for k in range(min(cap, n), 0, -1):
        for tail in partitions(n-k, k):
            yield (k,) + tail


def det(rows):
    """Fraction-free elimination on an integer matrix."""
    a = [list(row) for row in rows]
    n = len(a)
    sign = prev = 1
    for i in range(n):
        k = next((k for k in range(i, n) if a[k][i]), None)
        if k is None:
            return 0
        if k != i:
            a[i], a[k] = a[k], a[i]
            sign = -sign
        for u in range(i+1, n):
            for v in range(i+1, n):
                a[u][v], rem = divmod(a[u][v]*a[i][i]-a[u][i]*a[i][v], prev)
                assert rem == 0
        prev = a[i][i]
    return sign*prev


def elementary(z):
    e = [1]
    for x in z:
        e = [a+x*b for a, b in zip(e+[0], [0]+e)]
    return e


def alternants(n, degree, counts):
    z = (2, 3, 5, 7, 11, 13, 17)[:n]
    e = elementary(z)
    u = prod(z)
    vand = prod(a-b for a, b in combinations(z, 2))
    series = [0]*(degree+1)
    for k in range(degree+1):
        for lam in partitions(k, k):
            b, d = len(lam), max(lam, default=0)
            assert b+d <= k+1
            dual = [sum(v >= j for v in lam) for j in range(1, d+1)]
            h = [lam[i-1]-i for i in range(b, 0, -1)]
            h += [n+j-1-dual[j-1] for j in range(1, d+1)]
            # Multiply each negative row by u, hence e_r(z^-1) becomes e_{n-r}(z).
            rows = [[e[n+s-gap] if 0 <= n+s-gap <= n else 0
                     for s in range(-b, d)] for gap in h]
            minor = det(rows)
            if len(set(h)) < len(h):
                counts[0] += 1
                assert minor == 0
            else:
                counts[1 if sorted(h) != h else 2] += 1
                indices = [i for i in reversed(range(-b, n+d)) if i not in h]
                alt = det([[x**(i+b) for i in indices] for x in z])
                assert minor*vand == (-1)**sum(a > c for a, c in combinations(h, 2))*alt
            series[k] += (-1)**k*minor*u**(k-b)

    # Direct product including all ordered pairs and n-1 diagonal copies.
    direct = [1]+[0]*degree
    for l in range(1, degree+1):
        factors = [u**l]*(n-1) + [u**l*a//c for a in z for c in z if a != c]
        for value in factors:
            for k in range(degree, l-1, -1):
                direct[k] -= value*direct[k-l]
    assert series == direct


def strip_maximum(lam):
    """Maximize the sum of initial strip sizes by subset recursion.

    Keep nonnegative sizes. Do not impose a finite particle number.
    """
    b, d = len(lam), lam[0]
    dual = [sum(v >= j for v in lam) for j in range(1, d+1)]
    rows = [(v-i, -1) for i, v in enumerate(lam, 1)]
    rows += [(v-j, 1) for j, v in enumerate(dual)]
    best = {0: 0}
    for base, sign in rows:
        new = {}
        for mask, score in best.items():
            for i in range(b+d):
                s = i-b
                size = base+sign*s
                bit = 1 << i
                if mask & bit or size < 0:
                    continue
                new[mask | bit] = max(new.get(mask | bit, -1), score+size)
        best = new
    return best[(1 << (b+d))-1]


def shifts(r, s, q, t, offset):
    x = tuple(map(F, (11, 17, 23, 29, 37, 41, 47)))[:r+s+1]
    a = tuple(range(r))
    b = tuple(range(r, r+s))
    powers = [((i+offset) % 3)-1 for i in a+b]

    def h(z, direction):
        return (1-t**direction*z)/(1-z)

    def R(z):
        return (1-t*z)*(1-q*z/t)/((1-z)*(1-q*z))

    def direct(order):
        current = list(x)
        term = F(1)
        for m, i in zip(powers, order):
            sign = 1 if i in a else -1
            term *= (current[i] if sign == 1 else current[i]/q)**m
            term *= prod(h(current[i]/y, sign) for j, y in enumerate(current) if i != j)
            current[i] *= q**sign
        return term

    def shuffle(group, modes, sign):
        def value(order):
            monomial = prod((x[i] if sign == 1 else x[i]/q)**m
                            for i, m in zip(order, modes))
            return monomial*prod(t**sign*R((x[i]/x[j])**sign)
                                 for i, j in combinations(order, 2))
        return sum(value(order) for order in permutations(group))

    actual = sum(direct(i+j) for i in permutations(a) for j in permutations(b))
    cross = prod(h(x[i]/x[j], 1)*h(x[j]/(q*x[i]), -1) for i in a for j in b)
    spectator = prod(h(x[i]/x[-1], 1 if i in a else -1) for i in a+b)
    factored = cross*spectator*shuffle(a, powers[:r], 1)*shuffle(b, powers[r:], -1)
    assert actual == factored


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    counts = [0, 0, 0]
    for n in range(1, 8):
        alternants(n, 10, counts)
    print("Alternants and theta product, N=1..7, degrees 0..10:", sum(counts))
    print("Repeated, distinct unsorted, distinct sorted gaps:", *counts)
    tested = 0
    for k in range(1, 11):
        for lam in partitions(k, k):
            assert strip_maximum(lam) == 2*k
            tested += 1
    print("Maximal initial strip sums, nonempty partitions through size 10:", tested)
    tested = 0
    for q, t in [(F(2), F(3)), (F(3, 5), F(7, 4))]:
        for r in range(1, 6):
            for s in range(1, 7-r):
                for i in range(3):
                    shifts(r, s, q, t, i)
                    tested += 1
    print("Mixed shift comparisons, one spectator and at most six roots:", tested)
