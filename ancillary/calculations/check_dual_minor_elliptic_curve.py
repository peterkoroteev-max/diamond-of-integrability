"""Independent exact tests of both omitted-column identities over a generic elliptic curve.

Usage: python3 check_dual_minor_elliptic_curve.py 2,1,0
Requires python-flint. A partition is checked for all spectral parameters
by three theta evaluations. Both the one-box and two-box evaluations are computed directly. No Fourier truncation or parameter sampling occurs.
"""

from functools import cache
from collections import Counter, defaultdict
from itertools import permutations
from argparse import ArgumentParser
from ers_rank_three_field import F, C


def addv(v, w, c=1):
    return (v[0] + c * w[0], v[1] + c * w[1])


def vprod(*terms):
    d = Counter()
    for f, e in terms:
        for p, m in f:
            d[p] += e * m
    return tuple(sorted((v, n) for v, n in d.items() if n))


def th(a, b):
    return (((a, b), 1),)


@cache
def b(n):
    if n == 0:
        return ()
    return vprod((b(n - 1), 1), (th(n - 1, 1), 1), (th(n, 0), -1))


@cache
def f(n):
    if n == 0:
        return ()
    return vprod((f(n - 1), 1), (th(n, 1), 1), (th(n - 1, 2), -1))


@cache
def wave(mu):
    L, a, B = mu
    out = defaultdict(Counter)
    for h in range(a, L + 1):
        for l in range(B, a + 1):
            branch = vprod(
                (b(L - h), 1),
                (b(h - a), 1),
                (b(a - l), 1),
                (b(l - B), 1),
                (b(L - a), -1),
                (b(a - B), -1),
                (b(h - l), -1),
                (f(h - l), 1),
                (f(L - B), 1),
                (f(L - l), -1),
                (f(h - B), -1),
            )
            for j in range(h - l + 1):
                out[(sum(mu) - h - l, l + j, h - j)][
                    vprod((branch, 1), (b(j), 1), (b(h - l - j), 1))
                ] += 1
    return out


def alternate(mu, cols, u):
    out = defaultdict(Counter)
    for ss in permutations(cols):
        sg = (-1) ** sum(a < b for i, a in enumerate(ss) for b in ss[i + 1 :])
        for al, cs in wave(mu).items():
            row = tuple(a + h for a, h in zip(al, ss))
            if not (row[0] > row[1] > row[2]):
                continue
            vs = [addv((a, h), u, -1) for a, h in zip(al, ss)]
            if (0, 0) in vs:
                continue
            d = tuple((v, 1) for v in vs)
            for f, c in cs.items():
                out[row][vprod((f, 1), (d, 1))] += sg * c
    return out


class Curve:
    # Y^2=4X^3+D X^2+E X+b^2, Q=(0,b), t=(1,c).
    def __init__(self):
        self.y, self.w, self.d = map(F, C.gens()[:3])
        self.e = self.w**2 - self.y**2 - 4 - self.d
        self.xq = F(0)
        self.xt = F(1)

    @cache
    def point(self, i, j):
        if (i, j) == (1, 0):
            return self.xq, self.y
        if (i, j) == (0, 1):
            return self.xt, self.w
        if i < 0 or (i == 0 and j < 0):
            x, y = self.point(-i, -j)
            return x, -y
        if i > 0 and j:
            l = (i, j - 1 if j > 0 else j + 1)
            r = (0, 1 if j > 0 else -1)
        elif i:
            l, r = (i - 1, 0), (1, 0)
        else:
            l, r = (0, j - 1), (0, 1)
        x, y = self.point(*l)
        xx, yy = self.point(*r)
        if l == r:
            m = (12 * x * x + 2 * self.d * x + self.e) / (4 * y)
        else:
            assert xx - x
            m = (yy - y) / (2 * (xx - x))
        X = m * m - self.d / 4 - x - xx
        return X, -y - 2 * m * (X - x)

    @cache
    def net(self, i, j):
        # With marked points u,v, evaluate sigma(iu+jv) divided by
        # sigma(u)^(i^2-ij) sigma(v)^(j^2-ij) sigma(u+v)^ij.
        # The sigma addition law gives the recursion below. Both marked
        # x-coordinates may be taken to 0,1 by translation and scaling
        # on a dense open chart. Scalar factors match within each group.

        if i < 0 or (i == 0 and j < 0):
            return -self.net(-i, -j)
        if (i, j) == (0, 0):
            return F(0)
        if (i, j) in ((0, 1), (1, 0), (1, 1)):
            return F(1)
        if (i, j) == (2, 0):
            return -self.y
        if (i, j) == (0, 2):
            return -self.w
        if (i, j) == (1, -1):
            return self.xt - self.xq
        if i >= 2:
            a, b = i - 1, j
            c, d = i - 2, j
            xp = self.xq
        elif j > 0:
            a, b = i, j - 1
            c, d = i, j - 2
            xp = self.xt
        else:
            a, b = i, j + 1
            c, d = i, j + 2
            xp = self.xt
        denom = self.net(c, d)
        assert denom
        return (xp - self.point(a, b)[0]) * self.net(a, b) ** 2 / denom


def verify(mu, curve, strip=1):
    u = tuple((a, 2 - i) for i, a in enumerate(mu))
    checks = 0
    actual = 0
    for i, vi in enumerate(u):
        subset = {i} if strip == 1 else set(range(3)) - {i}
        v = vi if strip == 1 else addv(vi, (0, 1))
        L = alternate(mu, (3, 1, 0) if strip == 1 else (3, 2, 0), v)
        nu = tuple(a + int(j in subset) for j, a in enumerate(mu))
        if all(nu[j] >= nu[j + 1] for j in range(2)):
            coeff = ()
            for j in subset:
                a, bj = addv(u[j], v, -1)
                coeff = vprod((coeff, 1), (th(a, bj + 1), 1), (th(a + 1, bj), -1))
                for h in range(j):
                    if h in subset:
                        continue
                    p, q = addv(u[h], u[j], -1)
                    coeff = vprod(
                        (coeff, 1),
                        (th(p - 1, q + 1), 1),
                        (th(p, q - 1), 1),
                        (th(p, q), -1),
                        (th(p - 1, q), -1),
                    )
            for row, cs in alternate(nu, (2, 1, 0), v).items():
                for f, c in cs.items():
                    L[row][vprod((f, 1), (coeff, 1))] -= c
        for row, cs in L.items():
            # Canonicalize signs from sigma(-v)=-sigma(v). Split off
            # the half character and the three quadratic sigma factors.
            groups = defaultdict(Counter)
            for ff, c in cs.items():
                if not c:
                    continue
                w = (sum(n for _, n in ff),) + tuple(
                    sum(n * k for (i, j), n in ff for k in [q(i, j)])
                    for q in (
                        lambda i, j: i,
                        lambda i, j: j,
                        lambda i, j: i * i,
                        lambda i, j: i * j,
                        lambda i, j: j * j,
                    )
                )
                d = Counter()
                for (a, h), n in ff:
                    if a < 0 or (a == 0 and h < 0):
                        a, h = -a, -h
                        c *= -1 if n % 2 else 1
                    assert (a, h) != (0, 0)
                    d[a, h] += n
                groups[w][tuple(sorted((v, n) for v, n in d.items() if n))] += c
            for cs in groups.values():
                terms = [(dict(f), c) for f, c in cs.items() if c]
                if not terms:
                    continue
                actual += 1
                # Remove every common theta divisor before evaluating.
                vs = {v for t, c in terms for v in t}
                low = {v: min(t.get(v, 0) for t, c in terms) for v in vs}
                total = F(0)
                for t, c in terms:
                    coeff = F(c)
                    for v in vs:
                        n = t.get(v, 0) - low[v]
                        if n:
                            coeff *= curve.net(*v) ** n
                    total += coeff
                assert total.d and not total, (mu, i, row)
            checks += 1
    print(
        mu,
        "strip",
        strip,
        "spectral-root/alternant-row comparisons",
        checks,
        "nontrivial elliptic sums",
        actual,
        flush=True,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("shapes", nargs="*")
    args = p.parse_args()
    C0 = Curve()
    for s in args.shapes or ["1,0,0", "2,1,0"]:
        mu = tuple(map(int, s.split(",")))
        assert len(mu) == 3 and mu[0] >= mu[1] >= mu[2] >= 0
        for r0 in (1, 2):
            verify(mu, C0, r0)
