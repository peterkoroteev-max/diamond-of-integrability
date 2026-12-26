#!/usr/bin/env python3
"""Numerical tests of position periods for the elliptic CM interlacing wave.

Run with Python 3.9 or later. No third-party packages are needed. Each row
is a sparse linear combination of *distinct* terminal branches. Integer
shift counters retain the label orbit exactly. Coefficients use complex
floating point. These are algebra checks, not quadrature or a proof.
"""
from cmath import exp, sin, pi
from collections import defaultdict
from itertools import permutations, product
from math import prod

k = 1.0 + 2**0.5/7
b = k-1
K = exp(1j*pi*k)
gamma = exp(2j*pi*b)
L = -0.91 + 0.23j
U = (0.031+0.049j, 0.302-0.038j, 0.501+0.118j, 0.792-0.097j)


def a(d):
    return sin(pi*(d+k))/sin(pi*d)


def value(slot):
    j, n = slot
    return U[j] - n*b


def change(slot, dn):
    j, n = slot
    return j, n+dn


def z(slot):
    return exp(2j*pi*value(slot))


def swap(w, i):
    return w[:i] + (w[i+1], w[i]) + w[i+2:]


def B(i, sign=1):
    def step(w):
        d = value(w[i])-value(w[i+1])
        yield w, exp(-sign*1j*pi*d)*sin(pi*k)/sin(pi*d)
        yield swap(w, i), a(d)
    return step


def M(i):
    return lambda w: ((w, z(w[i])),)


def C(w):
    # The common factor Y_1^b is treated separately.
    t = change(w[-1], 1)
    yield (t,)+w[:-1], exp(L*value(w[-1]))/prod(a(value(t)-value(s)) for s in w[:-1])


def inverse(w):
    t = change(w[0], -1)
    yield w[1:]+(t,), exp(-L*value(t))*prod(a(value(w[0])-value(s)) for s in w[1:])


def V(i, n):
    # The omitted factor is Y_i^b. Different i leave each other's factors fixed.
    return [B(r) for r in range(i,n-1)]+[C]+[B(r,-1) for r in range(i)]


def apply(row, word):
    for op in word:
        out = defaultdict(complex)
        for w, coeff in row.items():
            for v, c in op(w):
                out[v] += coeff*c
        row = out
    return row


def monomial(m, w):
    return prod(z(s)**r for s,r in zip(w,m))


def check(n):
    stats = defaultdict(float)
    count = 0
    def compare(title, left, right):
        nonlocal count
        count += 1
        for v in left.keys() | right.keys():
            x, y = left.get(v,0), right.get(v,0)
            err = abs(x-y)/max(1,abs(x),abs(y))
            assert err < 2e-10, (title,v,x,y,err)
            stats[title] = max(stats[title],err)

    slots = tuple((i,0) for i in range(n))
    basis = list(permutations(slots))
    joint = sum((V(i,n) for i in range(n)), [])
    for w in basis:
        def words(title, lhs, rhs, factor=1):
            compare(title, apply({w:1},lhs), apply({w:factor},rhs))
        words('inverse',[C,inverse],[])
        words('inverse',[inverse,C],[])
        for i in range(n-1):
            words('inverse',[B(i),B(i,-1)],[])
            words('mixed',[C,M(i+1)],[M(i),C])
            words('mixed',[M(i),B(i)],[B(i,-1),M(i+1)])
            if i+2<n:
                words('braid',[B(i),B(i+1),B(i)],[B(i+1),B(i),B(i+1)])
                words('braid',[B(i),C],[C,B(i+1)])
            for j in range(i+2,n-1):
                words('braid',[B(i),B(j)],[B(j),B(i)])
        words('mixed',[C,M(0)],[M(n-1),C],1/gamma)
        for i in range(n):
            for j in range(i+1,n):
                words('parallel',V(i,n)+V(j,n),V(j,n)+V(i,n))
        expected = {tuple(change(s,1) for s in w): exp(L*sum(map(value,w)))}
        compare('joint',apply({w:1},joint),expected)
        compare('cyclic',apply({w:1},[C]*n),expected)

    # Independent comparison with the polynomial formulas, including the
    # inverse rotation and the gamma^|m| resulting from the shifted basis.
    for m in product(*(range(i+1) for i in range(n))):
        row = {w:monomial(m,w) for w in basis}
        for i in range(n-1):
            for sign in (1,-1):
                expected = {}
                for w in basis:
                    x,y = z(w[i]), z(w[i+1])
                    expected[w] = (K**(-sign)*row[w]+
                        (x/K-K*y)/(x-y)*(row[swap(w,i)]-row[w]))
                compare('polynomial B',apply(row,[B(i,sign)]),expected)
        for sign, op in ((1,C),(-1,inverse)):
            expected = {}
            for s in slots:
                t = change(s,sign)
                interp = prod((z(t)-z(r))/(z(s)-z(r)) for r in slots if r != s)
                pref = K**(sign*(n-1))*exp(sign*L*value(s if sign==1 else t))
                for tail in permutations(tuple(r for r in slots if r != s)):
                    if sign==1:
                        target, source = (t,)+tail, tail+(s,)
                    else:
                        target, source = tail+(t,), (s,)+tail
                    expected[target] = pref*interp*monomial(m,source)
            compare('interpolation',apply(row,[op]),expected)
        scalar = exp(L*sum(map(value,slots)))*gamma**sum(m)
        expected = {}
        for w in basis:
            t = tuple(change(s,1) for s in w)
            expected[t] = scalar*monomial(m,t)
        compare('gamma',apply(row,[C]*n),expected)
        compare('gamma',apply(row,joint),expected)

    print(f'N={n}: {count} row identities, max scaled error {max(stats.values()):.3g}')
    print('  '+'  '.join(f'{name} {err:.2g}' for name,err in sorted(stats.items())))


if __name__ == '__main__':
    for rank in (2,3,4):
        check(rank)
