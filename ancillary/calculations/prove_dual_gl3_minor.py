"""Prove the GL(3) omitted-column identity by exact elliptic interpolation.

No dependencies beyond Python 3.9+, no parameter samples, and no truncation.
Run from any directory. Use --verbose to print all elliptic interpolation nodes.
Six independent multiplicative characters represent Q,t,X,V_i,R,S in that
order. A theta product is stored as its signed multiplicities on argument
vectors, together with one Laurent monomial.  First use the short-theta
inversion rule. Clear common divisors before each elliptic interpolation.

The manuscript gives the rank-two projection, the branching factors, and
the analytic specialization at walls. This script proves the remaining
single scalar identity uniformly in all the partition labels.
"""

from collections import Counter, defaultdict

from functools import cache

verbose = False
N = 6
Z = (0,) * N


def plus(a, b, k=1):
    return tuple(x + k * y for x, y in zip(a, b))


def neg(a):
    return tuple(-x for x in a)


q, t, x, v, r, s = [tuple(int(j == i) for j in range(N)) for i in range(N)]
g = plus(t, q, -1)


def M(*V):
    a = Z
    for v0, n in V:
        a = plus(a, v0, n)
    return a


class E(dict):
    def __add__(a, b):
        d = Counter(a)
        d.update(b)
        return E({k: n for k, n in d.items() if n})

    def __neg__(a):
        return E({k: -n for k, n in a.items()})

    def __sub__(a, b):
        return a + (-b)

    def __mul__(a, b):
        d = defaultdict(int)
        for (u, f), c in a.items():
            for (v, h), n in b.items():
                F = Counter(dict(f))
                F.update(dict(h))
                d[plus(u, v), tuple(sorted((k, n) for k, n in F.items() if n))] += c * n
        return E({k: n for k, n in d.items() if n})

    def __pow__(a, i):
        if i == 0:
            return one
        assert len(a) == 1
        (u, f), c = next(iter(a.items()))
        assert abs(c) == 1
        return E({(M((u, i)), tuple((k, i * n) for k, n in f)): c if i % 2 else 1})

    def __truediv__(a, b):
        return a * (b**-1)


zero = E()
one = E({(Z, ()): 1})


def mo(v):
    return E({(v, ()): 1})


def th(v):
    if v == Z:
        return zero
    if v < Z:
        return -mo(v) * th(neg(v))
    return E({(Z, ((v, 1),)): 1})


def prod(A):
    res = one
    for a in A:
        res = res * a
    return res


def p(A, k):  # A=Q^(a-b)
    if k < 0:
        return zero
    return prod(
        th(plus(t, q, j))
        * th(plus(A, q, -j))
        / (th(M((q, j + 1))) * th(plus(plus(g, A), q, -j)))
        for j in range(k)
    )


def G(A, k):
    if k == 0:
        return one
    # b_{m+1-k} b_k/b_m = p(m,k)*b_{m+1-k}/b_{m-k}
    # cancel theta(s Q^{m+1-k}) immediately
    return (
        mo(M((q, k)))
        * p(A, k)
        * th(g)
        * th(plus(A, q, 1 - 2 * k))
        / (th(plus(A, q, 1 - k)) * th(plus(g, q, k)))
    )


def tails(h, l, a, b, p0):
    # a,b are log vectors for Q^a,Q^b; z=1/v
    m = plus(a, b, -1)

    def F(p0):
        return (
            th(M((v, -1), (t, h), (a, 1), (q, l - p0)))
            * th(M((v, -1), (t, l), (b, 1), (q, p0 - l)))
            * p(m, p0 - l)
        )

    @cache
    def L(k):
        return F(k) - sum(
            (L(i) * G(plus(m, q, h + l - 1 - 2 * i), k - i) for i in range(l, k)), zero
        )

    return L(p0)


def cr(U, j, V):
    u = U[j]
    f = mo(M((g, j + 1))) * prod(
        th(plus(u, z, -1)) / th(M((g, 1), (u, 1), (z, -1))) for z in V
    )
    h = plus(U[0], U[1], -1)
    return f * (th(plus(g, h)) / th(h) if j == 0 else th(plus(q, h)) / th(plus(t, h)))


def c_ratio(i, j, V):
    U = [plus(t, x), Z]
    c = one
    for h in [0] * i + [1] * j:
        c = c * cr(U, h, V)
        U[h] = plus(U[h], q, -1)
    return c


def universal():
    V = [v, r, s]
    U = [plus(t, x), Z]
    # |mu|-A-B expressed electronically: prod(V)/(t^3 x)
    u0 = M((v, 1), (r, 1), (s, 1), (t, -3), (x, -1))

    def leg(cols, shift=False):
        res = zero
        VV = [plus(v, q), r, s] if shift else V
        K = (
            prod(th(M((v, 1), (y, -1), (g, -1))) / th(plus(v, y, -1)) for y in [r, s])
            * prod(th(plus(v, y, -1)) / th(M((v, 1), (g, -1), (y, -1))) for y in U)
            if shift
            else one
        )
        for k, h0 in enumerate(cols):
            h, l = cols[:k] + cols[k + 1 :]
            d = h + l - 1
            for P in range(l, h):
                i, j = d - P, P
                a, b = plus(x, q, -i), M((q, -j))
                first = th(M((v, -1), (t, h0), (u0, 1), (q, d + int(shift))))
                term = first * tails(h, l, a, b, P) * c_ratio(i, j, VV) * K
                res = res + (-term if k % 2 else term)
        return res

    return leg((3, 1, 0)) - leg((2, 1, 0), True) * th(t) / th(q)


def canon(D):
    if not D:
        return ()
    FF = [dict(f) for (u, f) in D]
    a0 = set().union(*(f.keys() for f in FF))
    low = {v: min(f.get(v, 0) for f in FF) for v in a0}
    lo = tuple(min(u[j] for u, f in D) for j in range(6))
    b = tuple(
        sorted(
            (
                plus(u, lo, -1),
                tuple(
                    sorted(
                        (v, ff.get(v, 0) - low[v]) for v in a0 if ff.get(v, 0) != low[v]
                    )
                ),
                n,
            )
            for ((u, f), n), ff in zip(D.items(), FF)
        )
    )
    return b


def sub(v, k, pt):
    h = list(v)
    h[k] = 0
    return plus(tuple(h), pt, v[k])


def candidate(F, k):
    def power(t):
        return sum(n * v[k] ** 2 for v, n in t[1])

    ds = {power(t) for t in F}
    assert len(ds) == 1, ds

    # independent check of complete elliptic multiplier
    def indx(t):
        u, f, n = t
        return (
            tuple(sum(e * v[k] * v[i] for v, e in f) for i in range(6)),
            sum(e * v[k] for v, e in f) + 2 * u[k],
        )

    assert len({indx(t) for t in F}) == 1
    d = ds.pop()
    roots = Counter()
    for _, f, _ in F:
        zeros = set()
        for v, n in f:
            if abs(v[k]) != 1:
                continue
            p = list(v)
            p[k] = 0
            zeros.add(tuple(-s * v[k] for s in p))
        for r in zeros:
            roots[r] += 1
    return d, roots


def evaluate(F, k, pt):
    D = Counter()
    for u0, f, c in F:
        u = sub(u0, k, pt)
        ff = Counter()
        for v, n in f:
            a = sub(v, k, pt)
            if a == Z:
                break
            if a < Z:
                u = plus(u, a, n)
                a = neg(a)
                if n % 2:
                    c = -c
            ff[a] += n
        else:
            D[u, tuple(sorted(ff.items()))] += c
    return canon({k: n for k, n in D.items() if n})


stats = Counter()
branches = Counter()


@cache
def prove(F, inds):
    stats[len(inds)] += 1
    if not F:
        return
    assert len(F) > 1
    if len(inds) == 2:
        raise AssertionError("a nonzero two-variable expression survived")
    # rank-by-rank prune poles, choose the variable with lowest inexpensive degree.
    opts = []
    for k in inds:
        if k in (0, 1):
            continue
        d, roots = candidate(F, k)
        avail = sorted(roots, key=lambda p: (-roots[p], sum(abs(j) for j in p), p))
        # need d+1. Try d exact when Abel product excludes an extra zero.
        if len(avail) < d + 1:
            for n in range(0, d + 3):
                for sign in [1, -1]:
                    pp = list(Z)
                    pp[0] = n * sign
                    pp = tuple(pp)
                    if pp not in roots and pp not in avail:
                        avail.append(pp)
        A = avail[:d]
        assert len(set(A)) == d
        if d:
            # unique Abel product from elliptic multiplier M in var k
            f = F[0][1]
            target = tuple(
                0 if i == k else -sum(e * v[k] * v[i] for v, e in f) for i in range(6)
            )
            s = tuple(sum(p[j] for p in A) for j in range(6))
            if s == target:
                A = avail[: d + 1]
                assert len(A) == d + 1
        else:
            A = avail[:1]
        opts.append((sum((len(F) - roots[p]) ** 2 for p in A), d, k, A))
    _, d, k, A = min(opts)
    assert len(set(A)) == len(A) and all(p[k] == 0 for p in A)
    if verbose:
        print("degree", d, "variable", k, "evaluations", A)
    branches[len(inds)] += len(A)
    for p in A:
        R = evaluate(F, k, p)
        prove(R, tuple(j for j in inds if j != k))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    verbose = parser.parse_args().verbose
    terms = universal()
    assert len(terms) == 16
    F = canon(terms)
    assert tuple(candidate(F, k)[0] for k in range(6)) == (48, 43, 14, 7, 6, 6)
    prove(F, tuple(range(6)))
    assert tuple(branches[i] for i in (6, 5, 4)) == (7, 28, 13)
    print(
        "GL(3) one-box identity proved: 16 theta products; "
        "7, 28, 13 elliptic evaluations at successive levels; "
        "all leaves cancel as signed products."
    )
