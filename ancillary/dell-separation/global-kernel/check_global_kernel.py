"""Independent tests of the N=3 normalized separation kernel.
Python 3 with mpmath. All inputs are synthetic. Run from this directory.
Finite tests of the recursion (4), translated ratios and marked minors.
"""

import mpmath as mp
from functools import lru_cache

mp.mp.dps = 85
m = mp.mpf
b, a, h, y = map(m, ("0.171", "0.344", "0.0173", "0.131"))
p = m("0.047")
g = y - h


@lru_cache(None)
def th(x):
    return sum(
        (-1) ** i * p ** (i * (i + 1) // 2) * mp.sin((2 * i + 1) * mp.pi * x)
        for i in range(15)
    )


@lru_cache(None)
def f(c, u):
    return th((c + u) / 2) * th((c - u) / 2)


@lru_cache(None)
def R(i, j, n):
    assert (i + j) % 2 == 0
    if n < 0:
        return 0
    if i == 0 and j == 0:
        return int(n == 0)
    if i >= 2:
        return even(i - 1, j, n, -1)[0]
    if i <= -1:
        return even(i + 1, j, n, 1)[0]
    if j == 0:
        raise ValueError()
    # (i,j) is reached from odd system at (i+1, j-sign(j))
    l = 1 if j > 0 else -1
    pp = odd(i + 1, j - l, n, l)
    return byP(i + 1, j, n, -1, pp)


@lru_cache(None)
def P(i, j, n):
    if n < 0:
        return 0
    return even(i, j, n, -1)[1]


@lru_cache(None)
def tail(i, j, n, e, c):
    aa = a + h * j
    bb = b + h * i
    val = 0
    for d in range(-6 * n - 3, 6 * n + 4):
        if d % 2 != e:
            if d % 3 == 0:
                continue
            deg = (d * d - 1 - 3 * e) // 12
            if deg > 0 and deg <= n:
                val -= (
                    (-1) ** e
                    * (3 - 2 * (d % 3))
                    * f(c, bb + y * d)
                    * R(i + d, j, n - deg)
                )
        else:
            deg = (d * d - e) // 4
            if deg > 0 and deg <= n:
                val -= f(c, aa + g * d) * th(aa + g * d) * P(i, j - d, n - deg)
    return val


def even(i, j, n, s):  # use R(i+s) to give R(i-s),P
    C = a + j * h
    u = b + i * h
    r = R(i + s, j, n)
    v = (f(C, u + y * s) * r - s * tail(i, j, n, 0, C)) / f(C, u - y * s)
    z = u - y * s
    pp = (-s * f(z, u + y * s) * r + tail(i, j, n, 0, z)) / (f(z, C) * th(C))
    return v, pp


def byP(i, j, n, s, pp):
    C = a + j * h
    u = b + i * h
    z = u - y * s
    return (tail(i, j, n, 0, z) - f(z, C) * th(C) * pp) / (s * f(z, u + y * s))


def odd(i, j, n, l):
    c = a + h * j + g * l
    bb = b + i * h
    d = a + h * j - g * l
    return (
        f(c, bb - 2 * y) * even(i - 1, j, n, 1)[0]
        - f(c, bb + 2 * y) * even(i + 1, j, n, -1)[0]
        + tail(i, j, n, 1, c)
    ) / (f(c, d) * th(d))


from itertools import product


def worst(tag, res, bound=m("1e-56")):
    w = max(res)
    print(tag, ":", len(res), "tests, max scaled error", mp.nstr(w, 6), flush=True)
    assert w < bound


def residual(terms):
    return abs(mp.fsum(terms)) / max(m(1), mp.fsum(map(abs, terms)))


def change(bb, aa, hh):
    global a, b, h, g
    a, b, h = aa, bb, hh
    g = y - h
    for routine in (R, P, tail, f, th):
        routine.cache_clear()


def four():
    res = []
    for c, n, e, i, j in product(
        [m(".28"), m(".41")], range(6), range(2), range(-2, 3), range(-2, 3)
    ):
        if (i + j + e) % 2 != 1:
            continue
        terms = []
        for d in range(-11, 12):
            if d % 2 == e:
                k = n - (d * d - e) // 4
                if k >= 0:
                    z = a + h * j + g * d
                    terms.append(f(c, z) * th(z) * P(i, j - d, k))
            elif d % 3:
                k = n - (d * d - 1 - 3 * e) // 12
                if k >= 0:
                    terms.append(
                        (-1) ** e
                        * (3 - 2 * (d % 3))
                        * f(c, b + h * i + y * d)
                        * R(i + d, j, k)
                    )
        res.append(residual(terms))
    worst("All four theta equations, orders 0..5", res)


def periods():
    x = (b, a, h)
    tau = mp.log(p) / (2j * mp.pi)
    vec = [(1, 1), (-1, 1), (2, 0), (4, 2), (-3, -1), (0, 2)]
    base = {(i, j, k): R(i, j, k) for i, j in vec for k in range(4)}
    res = []
    for u, v in [(1, 1), (-1, 1), (2, 0), (0, 2)]:
        change(x[0] + tau * u, x[1] + tau * v, x[2])
        for (i, j, k), r in base.items():
            res.append(
                residual(
                    [R(i, j, k), -r * mp.exp(mp.pi * 1j * y * (u * i - 3 * v * j))]
                )
            )
    worst("Poincare periods", res)
    change(*x)


def e(n):
    return n * (n - 1) // 2


# Work directly with V and particle shifts. End point of H_j is fixed.
W = m(".632")


@lru_cache(None)
def V(l, d):
    s = W - 3 * g + h * l
    aa = a + h * d
    return th((s + aa) / 2) * th((s - aa) / 2) * th(aa)


@lru_cache(None)
def vectors(j, n):
    ans = []
    for r, s in product(range(-n - 2, n + 3), repeat=2):
        t = j - r - s
        if e(r) + e(s) + e(t) == n:
            ans.append((s + t - 2 * r, s - t))
    return ans


def ratio(l, d, dl, dd):
    s = W - 3 * g + h * l + y * dl
    aa = a + h * d + y * dd
    return th((s + aa) / 2) * th((s - aa) / 2) * th(aa) / V(l, d)


@lru_cache(None)
def entries(j, n, l, d):
    if j == 0:
        return {(l, d): 1} if n == 0 else {}
    ans = {(l - L, d - r): ratio(l - L, d - r, L, r) for L, r in vectors(j, n)}
    for m1 in range(1, n + 1):
        for (u, v), c in entries(j, n - m1, l, d).items():
            for L, r in vectors(0, m1):
                pos = (u - L, v - r)
                ans[pos] = ans.get(pos, 0) - ratio(*pos, L, r) * c
    return ans


def direct():
    res = []
    for n, sigma, level in product(
        range(4), [-1, 1], range(-3 * (nmax + 1), 3 * nmax + 1, 3)
    ):
        z = (W + sigma * b) / 2
        r = level % 2
        terms = []
        for j, m1 in product(range(3), range(-4, 5)):
            k = j + 3 * m1
            wt = j * m1 + 3 * e(m1)
            for u in range(n - wt + 1):
                for (l, d), c in entries(j, u, level, r).items():
                    if l == -k:
                        terms.append(
                            (-1) ** k * th(z - y * k) * R(-sigma * k, d, n - wt - u) * c
                        )
        if terms:
            res.append(residual(terms))
    worst("Original rows B U H, orders 0..3", res)


def classical():
    change(b, a, m(0))
    om = m("1e-8")
    res = []
    for sign in (-1, 1):
        u, v = [mp.fsum(R(-sign, j, k) * om**k for k in range(8)) for j in (-1, 1)]
        x1 = a / 2 - y / 2 - sign * b / 6
        x2 = -a / 2 - y / 2 - sign * b / 6

        # Sum three degree-three theta sections in each of the two columns.
        def col(x, u):
            return [
                mp.fsum(
                    (-1) ** (k + n)
                    * p ** (j * k + 3 * e(k))
                    * om ** e(n)
                    * u**n
                    * mp.exp(2j * mp.pi * (j + 3 * k - m("1.5")) * (x + n * y))
                    for k, n in product(range(-8, 9), range(-5, 7))
                )
                for j in range(3)
            ]

        A, B = col(x1, u), col(x2, v)
        for i, j in [(0, 1), (1, 2), (0, 2)]:
            res.append(residual([A[i] * B[j], -A[j] * B[i]]))
    worst(
        "Classical retained minors at both points, omega=1e-8, order 7", res, m("1e-38")
    )


def base_formula():
    u = (a + b) / 2
    z = (
        th(a - y)
        * th(a - h)
        / (th(a + g) * th(a))
        * th(u + g / 2)
        / th(u - (y + h) / 2)
    )
    res = [residual([R(-1, -1, 0), -z])]
    # Gamma representative for non-real h. Periodic theta product via qtheta.
    initial = (b, a, h)
    change(b + 1j * m(".027"), a - 1j * m(".034"), h + 1j * m(".31"))
    E = lambda x: mp.exp(2j * mp.pi * x)
    Q = E(h)

    def G(x):
        z = E(x)
        return mp.fprod(
            mp.qp(p ** (r + 1) * Q / z, Q) / mp.qp(p**r * z, Q) for r in range(52)
        )

    tq = lambda z: mp.qp(z, Q) * mp.qp(Q / z, Q)

    @lru_cache(None)
    def wave(i, j):
        c, d = b + h * i, a + h * j
        return (
            th(d)
            * G(d + y)
            / G(d - g)
            * tq(E(d + g / 2))
            / tq(E(d))
            * mp.fprod(
                G(w - g / 2) / G(w + (y + h) / 2) for w in ((d + c) / 2, (d - c) / 2)
            )
        )

    for i, j in ((2, 0), (1, -1), (-1, 1), (1, 1), (-1, -1)):
        res.append(residual([R(i, j, 0), -wave(i, j) / wave(0, 0)]))
    worst("Leading gamma ratios", res, m("1e-50"))
    change(*initial)


def momentum():
    # Reindex each side independently at generic nonzero h and omega.
    # Compare individual terms including the putative wave factors, without
    # requiring a convergent wave. The same multiplier must work on BOTH sides.
    om = m(".031")
    c = m(".239")
    res = []
    for u, v in ((1, 1), (-1, 1), (0, 2), (2, 0), (1, -1)):
        disc = 3 * u * u - v * v

        def factor(i, j, prime):
            return (-1) ** (prime * u) * om ** (
                (u * (b + i * h) - v * (a + j * h)) / (2 * h)
                + (y if prime else g) * disc / (4 * h)
            )

        for parity in (0, 1):
            other = (parity + u) % 2
            common = (
                (-1) ** u
                * om ** (m(3 * u * u + other - parity) / 4)
                * factor(0, 0, False)
            )
            for d in range(-3, 5):
                if d % 2 != parity:
                    if d % 3 == 0:
                        continue

                    def lhs(t, r, x):
                        return (
                            (-1) ** r
                            * (3 - 2 * (t % 3))
                            * om ** (m(t * t - 1 - 3 * r) / 12)
                            * f(c, x + y * t)
                        )

                    k = d + 3 * u
                    term = lhs(d, parity, b + 3 * y * u) * factor(k, 0, False)
                    expect = common * lhs(k, other, b)
                else:

                    def rhs(t, r, x):
                        return (
                            om ** (m(t * t - r) / 4) * f(c, x + g * t) * th(x + g * t)
                        )

                    k = d + v
                    term = rhs(d, parity, a + g * v) * factor(0, -k, True)
                    expect = common * rhs(k, other, a)
                res.append(abs(term / expect - 1))
    worst("Mixed momentum period reindexing", res)


if __name__ == "__main__":
    nmax = 3
    four()
    periods()
    base_formula()
    momentum()
    direct()
    classical()
