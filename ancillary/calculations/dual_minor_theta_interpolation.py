"""Exact elliptic interpolation, with an optional universal two-point curve termination.
Pass a dictionary of Laurent theta products (prove_dual_gl3_minor.E) to verify,
or the tuple returned by canon to rec. Exponent vectors specify multiplicative
characters. After removing common factors, each summand is holomorphic in the
selected elliptic variable. Distinct nodes are independent monomials in the
remaining points, so they are distinct modulo periods on a dense open set.
A degree-d section is zero at d+1 such points, or at d points if the Abel
product excludes that divisor. Substitution uses no elliptic degeneration.

If two variables survive, use python-flint with the generic Weierstrass curve
from check_dual_minor_elliptic_curve.py. The curve and its two marked points
vary, so this is a symbolic identity on the moduli space. No parameter samples
or stored output from a prior verification are needed.
"""

from collections import Counter
from functools import cache
from math import gcd
from functools import reduce

STATS = Counter()


def canon(d):
    d = {k: n for k, n in d.items() if n}
    if not d:
        return ()
    m = len(next(iter(d))[0])
    pool = set().union(*(dict(fs) for u, fs in d))
    fsd = [dict(f) for _, f in d]
    hmin = {v: min(f.get(v, 0) for f in fsd) for v in pool}
    hmin = {v: k for v, k in hmin.items() if k}
    cu = tuple(min(u[j] for u, _ in d) for j in range(m))
    cc = reduce(gcd, d.values())
    out = []
    for ((u, fs), c), f in zip(d.items(), fsd):
        for v, n in hmin.items():
            f[v] = f.get(v, 0) - n
        out.append(
            (
                tuple(a - b for a, b in zip(u, cu)),
                tuple(sorted((v, k) for v, k in f.items() if k)),
                c // cc,
            )
        )
    out.sort()
    if out[0][2] < 0:
        out = [(u, f, -c) for u, f, c in out]
    return tuple(out)


def properties(T, ix):
    m = len(T[0][0])
    ds = set()
    roots = Counter()
    for u, f, c in T:
        ds.add(
            (
                sum(k * v[ix] ** 2 for v, k in f),
                tuple(sum(k * v[ix] * v[j] for v, k in f) for j in range(m)),
                sum(k * v[ix] for v, k in f) + 2 * u[ix],
            )
        )
        rs = set()
        for v, e in f:
            if abs(v[ix]) == 1:
                rs.add(tuple(0 if j == ix else -v[ix] * b for j, b in enumerate(v)))
        roots.update(rs)
    if len(ds) != 1:
        raise ValueError(("unbalanced", ix, ds))
    d, g, s = ds.pop()
    return d, tuple(0 if j == ix else -a for j, a in enumerate(g)), roots


def sub(T, ix, pt):
    N = len(pt)
    Z = (0,) * N

    @cache
    def sv(v):
        return tuple((0 if j == ix else v[j]) + v[ix] * pt[j] for j in range(N))

    d = Counter()
    for u, f, c in T:
        u = list(sv(u))
        fs = Counter()
        for v, e in f:
            w = sv(v)
            if w == Z:
                break
            if w < Z:
                for j, b in enumerate(w):
                    u[j] += b * e
                w = tuple(-a for a in w)
                if e % 2:
                    c = -c
            fs[w] += e
        else:
            d[tuple(u), tuple(sorted(fs.items()))] += c
    return canon(d)


@cache
def curve():
    from check_dual_minor_elliptic_curve import Curve

    return Curve()


@cache
def net(i, j):
    if (i, j) == (0, 0):
        raise ValueError("Zero elliptic-net argument after normalization.")
    result = curve().net(i, j)
    if not result.d or not result.n:
        raise ValueError("Singular elliptic-net evaluation on the generic marked curve.")
    return result


def leaf(T, inds):
    assert len(inds) <= 2
    from check_dual_minor_elliptic_curve import F

    weight = set()
    S = F(0)
    for u, fs, c in T:
        d = sum(n for v, n in fs)
        lin = tuple(2 * u[i] + sum(n * v[i] for v, n in fs) for i in inds)
        g = tuple(sum(n * v[i] * v[j] for v, n in fs) for i in inds for j in inds)
        weight.add((d, lin, g))
        term = F(c)
        for v, n in fs:
            i = v[inds[0]] if len(inds) > 0 else 0
            j = v[inds[1]] if len(inds) > 1 else 0
            assert i or j
            term *= net(i, j) ** n
        S += term
    # For multiplicative theta versus sigma, the common factors are its
    # normalization, the linear character (including the Laurent monomial),
    # and exponentials quadratic in elliptic logarithms. Equal Gram matrices
    # also cancel the three sigma factors used by the elliptic net.
    if len(weight) != 1:
        raise ValueError(("leaf nonhomogeneous", weight))
    if not S.d or S:
        raise AssertionError(("nonzero leaf", T, inds))


def choices(T, inds, idx):
    d, abel, rt = properties(T, idx)
    m = len(T[0][0])
    ref = [j for j in inds if j != idx]
    # candidates with low resulting degree or many immediate termwise cancellations
    enough = d + 1
    for k in range(enough + 1):
        for a in (-1, 1):
            p = [0] * m
            p[ref[0]] = a * k
            rt.setdefault(tuple(p), 0)
        if len(rt) >= enough:
            break
    pts = sorted(rt, key=lambda p: (-rt[p], sum(a * a for a in p), p))
    ds = pts[:d]
    if d == 0 or tuple(map(sum, zip(*ds))) == abel:
        ds = pts[: d + 1]
    if len(set(ds)) != len(ds) or any(p[idx] for p in ds):
        raise ValueError("Repeated or dependent interpolation point.")
    if not (len(ds) > d or (d and len(ds) == d and tuple(map(sum, zip(*ds))) != abel)):
        raise ValueError("Too few zeros for elliptic interpolation.")
    score = sum((len(T) - rt[p]) ** 2 for p in ds)
    return score, d, idx, ds


@cache
def rec(T, inds):
    STATS[len(inds), "nodes"] += 1
    if not T:
        return True
    dimension = len(T[0][0])
    active = {
        i
        for i in range(dimension)
        if any(u[i] or any(v[i] for v, _ in f) for u, f, _ in T)
    }
    if not active.issubset(inds):
        raise ValueError("Unaccounted elliptic character in interpolation.")
    inds = tuple(i for i in inds if i in active)
    if len(T) == 1:
        raise AssertionError(("nonzero single product", T))
    if len(inds) <= 2:
        STATS[len(inds), "curve"] += 1
        leaf(T, inds)
        return True
    _, _, k, ds = min(choices(T, inds, k) for k in inds)
    STATS[len(inds), "points"] += len(ds)
    for p in ds:
        rec(sub(T, k, p), tuple(i for i in inds if i != k))
    return True


def verify(E, inds=None):
    T = canon(E)
    if not T:
        return True
    return rec(T, tuple(range(len(T[0][0]))) if inds is None else tuple(inds))
