"""Jacobi weight, pole divisors and exact winding-two valence certificate.

Angles are ordered (log a, log Q, log beta, log x) in a common period.
Each finite product is a multiset {(linear form, rotation exponent): multiplicity}
of odd theta factors theta_1/eta^3. Signs of entire summands do not affect
their divisor bounds. J is the theta-cleared KS current before evaluation
at a spectral zero. Test its determinant at Z=1 and Z=Q relative to mode 0.
The optional Fourier step uses the independent exact pencil mode calculation.
Requires SymPy and, for the Fourier step, python-flint.
"""

from collections import Counter
from functools import lru_cache as C
from itertools import product
import argparse, subprocess, sys
from pathlib import Path
from check_ers_shiraishi_second_winding import table

# variables (a,Q,beta,x); each factor of odd normalized theta encoded as (linear form, kappa-exponent). i, ..., pole sign
N = (0, 0, 0, 0)
B = (0, 0, 1, 0)
Q = (0, 1, 0, 0)
A = (1, 0, 0, 0)
X = (0, 0, 0, 1)


def plus(*a):
    return tuple(map(sum, zip(*a)))


def mul(i, a):
    return tuple(i * j for j in a)


def canon(v):
    return v if next((i for i in v if i), 0) >= 0 else mul(-1, v)


def add(a, b):
    z = a.copy()
    z.update(b)
    return z


def h(v, rot, n):
    return Counter({(plus(v, B), rot): n, (v, rot): -n})


def F(z, v):
    return Counter({(plus(z, v), 0): 1}) + Counter({(plus(z, A, mul(-1, v)), 0): 1})


@C(None)
def raw(k, m, sgn, x):  # m=None stable independent x, else finite m
    out = []
    for row in table(m, k):
        e = Counter()
        for i, j, s, r, n in row:
            e.update(h(plus(mul(sgn * i, A), mul(j, Q), mul(s, x)), r, n))
        # A regulator must transform before extracting its stationary value.
        # For [p^k] after the long row has been removed, all terms have
        # Gram polynomial 4k B(B-L-eps), including the degree-zero balance.
        assert sum(e.values()) == 0
        for j, i in product(range(5), repeat=2):
            number = sum(n * (v + (r,))[i] * (v + (r,))[j] for (v, r), n in e.items())
            expected = (
                4 * k if i == j == 2 else -2 * k if {i, j} in ({1, 2}, {2, 4}) else 0
            )
            assert number == expected, ("regulated Gram", k, m, number, expected)
        out.append(e)
    return out


@C(None)
def g(k, m, sgn, x):
    if k == 0:
        return [Counter()]
    if m == 0:
        return []
    out = list(raw(k, m, sgn, x))
    for l in range(1, k + 1):
        for r in raw(l, 0, sgn, N):
            for d in g(k - l, m, sgn, x):
                out.append(add(r, d))
    return out


@C(None)
def fm(m, k):  # finite genuine coefficient at positive m; reflect if negative
    if k < 0 or k + m < 0:
        return []
    if m < 0:
        s = -1
        k += m
        m = -m
    else:
        s = 1
    c = Counter()
    for j in range(1, m + 1):
        c.update(h(mul(-j, Q), 0, 1))
        c.update(h(plus(mul(-j, Q), mul(s, A)), 0, 1))
    return [add(c, i) for i in g(k, m, s, N)]


def sh(m, j, k):
    if m is not None:
        return fm(m - j, k)
    c = Counter()
    steps = range(1, 1 - j) if j < 0 else range(1 - j, 1)
    for l in steps:
        v = plus(mul(-1, X), mul(-l, Q))
        c.update(h(v, 0, 1 if j < 0 else -1))
        c.update(h(plus(A, v), 0, 1 if j < 0 else -1))
    return [add(c, i) for i in g(k, None, 1, plus(X, mul(-j, Q)))]


def J(m, k, z):
    out = []
    for j in range(-k - 1, k + 2):
        b = k - j * (j - 1) // 2
        if b < 0:
            continue
        ft = F(z, plus(X if m is None else mul(m, Q), mul(-j, B)))
        if (N, 0) in ft:
            continue
        out.extend(add(ft, i) for i in sh(m, j, b))
    return out


def div_of_term(t):
    t = {a: n for a, n in t.items() if n}
    # order of the pole in rotation
    ord = sum(n for (v, r), n in t.items() if v == N)
    assert all(r != 0 for (v, r), n in t.items() if v == N)
    if ord > 0:
        return None
    ordinary = Counter()
    for (v, r), n in t.items():
        if v != N:
            ordinary[canon(v)] += n
    # worst pole for finite term using -ord derivatives. A denominator can acquire that many extra poles.
    # If rotating denominator absent, no increase possible, only decrease of numerator zeros summed up to rotating zeros (and cannot below sum of fixed positive factors)
    for v in ordinary:
        if ord == 0:
            continue
        pos = sum(max(n, 0) for (w, r), n in t.items() if r and canon(w) == v)
        neg = any(n < 0 for (w, r), n in t.items() if r and canon(w) == v)
        ordinary[v] -= -ord if neg else min(pos, -ord)
    return ordinary


def gram(t):
    return tuple(
        tuple(sum(v[i] * v[j] * n for (v, r), n in t.items()) for i in range(4))
        for j in range(4)
    )


def gcd(t):
    gg = gram(t[0])
    assert gg == gram(t[-1]), (gg, gram(t[-1]))
    d = Counter()
    for tri in t:
        if gram(tri) != gg:
            raise Exception("wrong index!", tri, gram(tri), gg)
        s = div_of_term(tri)
        if s is None:
            continue
        for v, n in s.items():
            d[v] = max(d[v], -n)
    d = {v: n for v, n in d.items() if n}
    G = [list(row) for row in gg]
    for j, i in product(range(4), repeat=2):
        G[j][i] += sum(v[i] * v[j] * n for v, n in d.items())
    return d, G


def run(m, which=Q, winding=2):
    H = []
    for l in range(winding + 1):
        for z, y in [(N, which), (which, N)]:
            for t in J(m, l, z):
                for s in J(0, winding - l, y):
                    H.append(add(t, s))
    d, G = gcd(H)
    # constant phase of q, p irrelevant. gram in odd theta gamma sqrt. Weight normalized ϑ/η³ = -1. d weight from denominators and four F factors
    D = sum(d.values())
    w = -D - 4
    import sympy as S

    M = S.Matrix(G)
    inds = [i for i in range(4) if M[i, i]]
    M = M.extract(inds, inds)
    # reduce basis greedily through elementary integer unimodular transformations
    n = len(inds)
    C = S.eye(n)
    while True:
        V = C.T * M * C
        possible = min(
            (
                (V[i, i] + 2 * k * V[j, i] + k * k * V[j, j] - V[i, i], i, j, k)
                for i in range(n)
                for j in range(n)
                if i != j
                for k in (1, -1, 2, -2)
            ),
            default=(0, 0, 0, 0),
        )
        if possible[0] >= 0:
            break
        _, i, j, k = possible
        C[:, i] += k * C[:, j]
    tr = int((C.T * M * C).trace())
    out = (len(H), D, w, tr, (w + tr) // 12)
    print(
        f"mode {m if m is not None else 'stable'}: summands, degree, weight, trace, bound = {out}"
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fourier",
        action="store_true",
        help="also run the exact rational-function Fourier certificate",
    )
    parser.add_argument(
        "--winding",
        type=int,
        default=2,
        help="winding for the modular bounds; Fourier verification here is special to winding two",
    )
    args = parser.parse_args()
    if args.winding < 1:
        parser.error("winding must be positive")
    if args.winding != 2:
        if args.fourier:
            parser.error("use the general winding verifier for other Fourier orders")
        for m in [*range(-args.winding, 0), *range(1, args.winding + 1), None]:
            run(m, winding=args.winding)
        sys.exit(0)
    rows = [
        (-2, (2, 0, -4, 6, 0)),
        (-1, (14, 8, -12, 28, 1)),
        (1, (140, 24, -28, 85, 4)),
        (2, (216, 30, -34, 143, 9)),
        (None, (224, 42, -46, 138, 7)),
    ]
    for m, expected in rows:
        assert run(m, Q) == expected
    if args.fourier:
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(
                    Path(__file__).with_name(
                        "check_dell_mixed_elliptic_coefficients.py"
                    )
                ),
                "9",
                "2",
            ],
            check=True,
        )
