"""Checks for the deck action at ovals 4 and 6. Requires mpmath.

Use logarithmic lifts x=log Y, L=log omega and the conjugation
G_m U_i G_{-m}=omega**m_i U_i. Compare individual shift terms in
all omitted columns. Only the spectral theta convolution is truncated.
"""
from collections import Counter
from itertools import combinations
from math import prod
from mpmath import mp

mp.dps = 72
h, g = mp.mpf("1.3"), mp.mpf("1.8")
b = (g-h)/h
L = mp.mpc("-2.8", ".62")
omega, s = mp.exp(L), mp.exp(L/2)
period = 2j*mp.pi
counts = Counter()
errors = []


def check(name, a, z):
    err = abs(a-z)/max(1, abs(a), abs(z))
    assert err < mp.mpf("1e-52"), (name, a, z, err)
    counts[name] += 1
    errors.append(err)


def add(x, v, scale=1):
    return tuple(u+scale*i for u, i in zip(x, v))


def dot(x, y):
    return sum(a*z for a, z in zip(x, y))


def d(n):
    return (dot(n, n)-sum(n))//2


def G(m, f, c):
    return mp.exp(-L*(dot(m, c)/h+b*dot(m, m)/2))*f(add(c, m, g-h))


def gauge(m, x, exponent=b):
    # D_s(Y)/D_s(omega^m Y) on a fixed logarithmic lift.
    return mp.exp(exponent*(dot(m, x)+sum(m)*mp.log(-s)+L*d(m)))


def spectral(x):
    a = {0: 1}
    for u in x:
        row = {j: mp.exp(u*j+L*j*(j-1)/2) for j in range(-14, 15)}
        z = {}
        for i, v in a.items():
            for j, w in row.items():
                z[i+j] = z.get(i+j, 0)+v*w
        a = z
    return a


def delta(c):
    return prod(u-v for u, v in combinations(c, 2))


def column(n, r, f, c):
    w = add(c, n, g)
    e = sum(prod(subset) for subset in combinations(w, r))
    return (-s)**sum(n)*omega**d(n)*delta(w)/delta(c)*e*f(add(c, n, h))


def test(N):
    c = tuple(mp.mpc(2*i+1, (i+1)**2)/5 for i in range(N))
    x = tuple(mp.mpc(1-i, 2*i-1)/6 for i in range(N))
    m = (-2, 1, -1, 2)[:N]
    n = (1, -1, 2, 1)[:N]
    ell = (1, 1, 0, -1)[:N]
    inv = tuple(-i for i in m)
    f = lambda y: 1+sum((j+1)*u*u for j, u in enumerate(y))
    Q = lambda y: mp.exp(period*dot(ell, y)/h)
    check("G cocycle", G(m, lambda y: G(n, f, y), c), G(add(m, n), f, c))
    check("gauge cocycle", gauge(m, x)*gauge(n, add(x, m, L)), gauge(add(m, n), x))
    check("two periods", Q(c)*gauge(m, x)*G(inv, f, c),
          gauge(m, add(x, ell, period))*G(inv, lambda y: Q(y)*f(y), c))

    # The conjugated reflection fixes the shifted diagonal with multiplier one.
    swap = lambda y: (y[1], y[0])+y[2:]
    wall = (c[1]-(g-h)*(m[0]-m[1]),)+c[1:]
    for y in (c, wall):
        reflected = G(m, lambda z: G(inv, f, swap(z)), y)
        check("reflection", reflected, G(add(m, swap(m), -1), lambda z: f(swap(z)), y))
        if y == wall:
            check("collision", reflected, f(y))

    # Include both signs of the total lift and repeated spectral points.
    for labels in (x, (x[0],)*N):
        a = spectral(labels)
        for v in (m, inv, n):
            M = sum(v)
            z = spectral(add(labels, v, L))
            for j in range(-N, N+1):
                check("theta", z[j], mp.exp(-dot(v, labels)-L*d(v))*a[j+M])
                check("ratios", z[j]/z[0], a[j+M]/a[M])
            value = lambda row: sum(t*(-s)**i for i, t in row.items())
            check("theta gauge", value(z)*gauge(v, labels, 1), value(a))

    pref = omega**(-d(m))*(-s)**(-sum(m))*delta(add(c, m, -h))/delta(add(c, m, g-h))
    for v in ((0,)*N, m, inv, n, add(m, n)):
        for r in range(N+1):
            lhs = G(m, lambda y: column(v, r, lambda z: G(inv, f, z), y), c)
            rhs = pref*column(add(v, m), r, f, add(c, m, -h))
            check("columns", lhs, rhs)


if __name__ == "__main__":
    for rank in (2, 3, 4):
        test(rank)
    print("Ranks 2-4:", sum(counts.values()), "checks passed", dict(counts))
    print("Maximum scaled error", mp.nstr(max(errors), 6))
