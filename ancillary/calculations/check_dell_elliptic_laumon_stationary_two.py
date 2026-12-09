"""Certify stationary existence in rank two without expanding the momentum parameter.
The formal identity checked is independent of the actual elliptic function:
only the simple pole of h(v)=Theta(beta*v)/Theta(v) at v=1 is used.
For every other tangent monomial v record all Taylor coefficients of h(v e^z)
as algebraically independent symbols. The log is used only for the rotation
coordinate kappa=e^z. Ratios are exact Laurent polynomials in these symbols.
To omit a common factor, divide all winding-k raw terms by beta^{-2k}.
The normalization is computed by multiplying whole fixed-point factors before
extracting the principal part, so omitted positive jets never affect a product.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from math import comb
from check_ers_shiraishi_second_winding import table
from check_ers_laumon_bulk_scalar import bulk


def choose(n, k):
    if n >= 0:
        return comb(n, k) if k <= n else 0
    return (-1) ** k * comb(k - n - 1, k)


def key(v):
    return tuple(sorted((i, n) for i, n in v.items() if n))


def merge(*vs):
    D = Counter()
    for v in vs:
        D.update(dict(v))
    return key(D)


def laumon(m, k):
    return [
        key(Counter({(i, l, s, h): n for i, l, s, h, n in row})) for row in table(m, k)
    ]


def adhm(k, fr):
    rows = []
    for row in bulk(k, fr):
        D = Counter()
        for ((l, t, ia), h), n in row.items():
            if t == 0 and n:
                assert n < 0
                D[-ia, l, 0, h] -= n
        rows.append(key(D))
    return rows


@cache
def normalized(kind, m, k):
    if not k:
        return {(): 1}
    num = Counter(laumon(m, k) if kind == "wave" else laumon(0, k))
    for j in range(1, k + 1):
        raw = laumon(0, j) if kind == "wave" else adhm(j, m)
        for row in raw:
            for tail, n in normalized(kind, m, k - j).items():
                num[merge(row, tail)] -= n
    return {T: n for T, n in num.items() if n}


def products(A, B, K):
    C = defaultdict(Fraction)
    for (k, u), n in A.items():
        for (j, v), m in B.items():
            if j + k <= K:
                C[k + j, merge(u, v)] += n * m
    return {s: a for s, a in C.items() if a}


def reduced_terms(row):
    f = 0
    L = Fraction(1)
    D = Counter()
    for (i, l, s, h), n in row:
        v = (i, l, s)
        if not any(v):
            assert h
            f -= n
            L *= Fraction(h) ** (-n)
        D[(*v, 0)] += n
    return f, L, key(D)


@cache
def rel(v, h, n, K):
    # Formal Taylor series of the regular unit after extracting its leading term.
    # For v=(0,0,0) the series represents z h(e^z), with its leading pole removed.
    R = {(0, ()): 1}
    power = {(0, ()): 1}
    T = {
        (j, key({(*v, j): 1, (*v, 0): -1})): Fraction(h) ** j
        for j in range(1, K + 1)
        if h
    }
    for j in range(1, K + 1):
        power = products(power, T, K)
        w = choose(n, j)
        for k, m in power.items():
            R[k] = R.get(k, 0) + w * m
    return R


def verify(kind, m, k):
    out = defaultdict(Fraction)
    for row, n in normalized(kind, m, k).items():
        f, L, D = reduced_terms(row)
        if f >= 0:
            continue
        assert f >= -k
        K = -f - 1
        J = {(0, D): n * L}
        for (i, l, s, h), multiplicity in row:
            if h and K:
                J = products(J, rel((i, l, s), h, multiplicity, K), K)
        for (j, V), w in J.items():
            out[j + f, V] += w
    bad = {key: v for key, v in out.items() if v}
    assert not bad, (kind, m, k, len(bad), list(bad.items())[:2])
    return len(out)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--winding", type=int, default=2)
    K = p.parse_args().winding
    for k in range(1, K + 1):
        assert all(
            i or not s or l % s or -l // s <= k
            for row in table(None, k)
            for i, l, s, h, n in row
        ), "additional exceptional row length"
        for m in [None, *range(k + 1)]:
            verify("wave", m, k)
        for fr in (0, 1):
            verify("bulk", fr, k)
        print(
            "All stationary pole coefficients vanish at winding %d, including both bulk framings."
            % k,
            flush=True,
        )
