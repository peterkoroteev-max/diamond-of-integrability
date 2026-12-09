"""Compare the fundamental eRS and bulk Wilson energies through two instantons.
Run from the manuscript directory. Only the Python standard library is needed.
The spectral calculation projects the two theta derivatives onto Macdonald
eigenvectors. The bulk calculation sums all colored diagrams with <=2 boxes.
Its triples (v,c0,c1) represent eps**v * (c0+c1*eps+...), eps=q2_HSZ-1.
At degree two checking the first two Laurent coefficients suffices, since
multiplication by the fundamental insertion difference raises the order once.
"""

from fractions import Fraction as F
from itertools import combinations, permutations
from math import prod
from collections import Counter


def elem(xs, r):
    return sum(prod(sub) for sub in combinations(xs, r))


def solve(A, b):
    B = [list(row) + [value] for row, value in zip(A, b)]
    n = len(B)
    for k in range(n):
        j = next(j for j in range(k, n) if B[j][k])
        B[k], B[j] = B[j], B[k]
        d = B[k][k]
        B[k] = [x / d for x in B[k]]
        for i in range(n):
            if i != k and B[i][k]:
                d = B[i][k]
                B[i] = [x - d * y for x, y in zip(B[i], B[k])]
    return [row[-1] for row in B]


def m(x, weight):
    return sum(prod(y**k for y, k in zip(x, a)) for a in set(permutations(weight)))


def action(x, r, f, Q, t, order):
    out = 0
    for I in combinations(range(len(x)), r):
        cross = [x[i] / x[j] for i in I for j in range(len(x)) if j not in I]
        coeff = t ** (r * (r - 1) // 2) * prod((1 - t * v) / (1 - v) for v in cross)
        if order == 1:
            coeff *= sum((1 - t) * v + (1 - 1 / t) / v for v in cross)
        out += coeff * f(tuple(y * Q if i in I else y for i, y in enumerate(x)))
    return out


def weight_rows(total, bound):
    # GL(3) Laurent weights in ascending dominance order, min >= -bound.
    all_weights = [
        (a, b, total - a - b)
        for a in range(-bound, total + 2 * bound + 1)
        for b in range(-bound, a + 1)
        if -bound <= total - a - b <= b
    ]
    return sorted(all_weights)


def points(rank):
    small = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
    return [
        tuple(map(F, (small[j], small[j + 1], small[j + 3]))) for j in range(rank + 2)
    ]


def e1_trig_basis(Q, t, weights, xs):
    A = [[m(x, w) for w in weights] for x in xs[: len(weights)]]
    columns = []
    for w in weights:
        values = [action(x, 1, lambda y: m(y, w), Q, t, 0) for x in xs]
        col = solve(A, values[: len(weights)])
        assert all(
            sum(c * m(x, k) for c, k in zip(col, weights)) == v
            for x, v in zip(xs, values)
        )
        columns.append(col)
    mac = []
    for j in range(len(weights)):
        assert not any(columns[j][j + 1 :])
        coeff = [F(0)] * len(weights)
        coeff[j] = F(1)
        for i in reversed(range(j)):
            coeff[i] = sum(columns[k][i] * coeff[k] for k in range(i + 1, j + 1)) / (
                columns[j][j] - columns[i][i]
            )
        mac.append(coeff)
    return mac


Q = F(1, 2)
t = F(1, 3)


def spectral2(lam):
    n = len(lam)
    s = tuple(Q**k * t ** (n - i - 1) for i, k in enumerate(lam))
    weights = weight_rows(sum(lam), 2)
    xs = [
        tuple(map(F, (j + 2, 2 * j + 9, j * j + 4 * j + 17)))
        for j in range(len(weights) + 2)
    ]
    mac = e1_trig_basis(Q, t, weights, xs)
    j = weights.index(lam)

    def poly(k, x):
        return sum(c * m(x, w) for c, w in zip(mac[k], weights) if c)

    A = [[poly(k, x) for k in range(len(weights))] for x in xs[: len(weights)]]

    def project(f):
        b = [f(x) for x in xs]
        c = solve(A, b[: len(weights)])
        assert all(
            sum(a * poly(k, x) for k, a in enumerate(c)) == v for x, v in zip(xs, b)
        )
        return c

    c1 = project(lambda x: action(x, 1, lambda y: poly(j, y), Q, t, 1))
    f1 = [
        (
            a / (sum(s) - sum(Q**k * t ** (n - i - 1) for i, k in enumerate(w)))
            if k != j
            else F(0)
        )
        for k, (a, w) in enumerate(zip(c1, weights))
    ]

    def act2(x):
        total = 0
        for i, v in enumerate(x):
            ratios = [v / y for l, y in enumerate(x) if l != i]
            co = prod((1 - t * z) / (1 - z) for z in ratios)
            ps = [(1 - t) * z + (1 - 1 / t) / z for z in ratios]
            a = sum((1 + z + 1 / z) * k for z, k in zip(ratios, ps)) + sum(
                h * k for h, k in combinations(ps, 2)
            )
            total += (
                co * a * poly(j, tuple(y * Q if l == i else y for l, y in enumerate(x)))
            )
        return total + action(
            x, 1, lambda y: sum(v * poly(k, y) for k, v in enumerate(f1) if v), Q, t, 1
        )

    c2 = project(act2)
    print("particle", lam, s, c1[j], c2[j], flush=True)
    return s, [sum(s), c1[j], c2[j]]


def tangent(s, diag):
    # The character in the positive box convention is
    # W V* + q1 q2 W* V - (1-q1)(1-q2) V V*.
    q = 1 / Q
    # Box weights in V are s_i q1^column q2^row, with zero-based indices.
    V = [(s[i] * q**column, row) for i, column, row in diag]
    T = Counter()
    for a, powv in V:
        for b in s:
            T[b / a, -powv] += 1
            T[q * a / b, powv + 1] += 1
        for b, poww in V:
            v = a / b
            u = powv - poww
            T[v, u] -= 1
            T[q * v, u] += 1
            T[v, u + 1] += 1
            T[q * v, u + 1] -= 1
    assert all(m >= 0 for m in T.values()), T
    return [v for v, mult in T.items() for i in range(mult)], V


def mult(a, b):
    return a[0] + b[0], a[1] * b[1], a[1] * b[2] + a[2] * b[1]


def div(a, b):
    return a[0] - b[0], a[1] / b[1], a[2] / b[1] - a[1] * b[2] / b[1] ** 2


def linear(z, m, u):  # triple for z(1+eps)^m - u
    if z != u:
        return 0, z - u, m * z
    assert m != 0, (z, m, u)
    return 1, z * m, z * m * (m - 1) / 2


def average(s):
    # Multiplication of the tangent factors (y-mu)/(y-1), with the
    # determinant prefactor mu^(-rank/2), is the hyperbolic-sine measure.
    # W-e1 is -(1-q1)(1-q2)V for the fundamental insertion.
    mu = 1 / t
    q = 1 / Q
    n = len(s)
    Z1 = [F(0), F(0)]
    K1 = [F(0), F(0)]
    K2 = [F(0), F(0)]  # Z1 eps^-1 & 0; K1 eps^0 & 1; K2 eps^-1 & 0
    for d in (1, 2):
        if d == 1:
            parts = [[(i, 0, 0)] for i in range(n)]
        else:
            parts = [
                [(i, 0, 0), (i, c, r)] for i in range(n) for c, r in [(1, 0), (0, 1)]
            ] + [[(i, 0, 0), (j, 0, 0)] for i, j in combinations(range(n), 2)]
        for diag in parts:
            weights, V = tangent(s, diag)
            wt = (0, mu ** (-len(weights) // 2), F(0))
            for z, mv in weights:
                a = linear(z, mv, mu) if not (z == mu and mv == 0) else None
                if a is None:
                    wt = None
                    break
                wt = mult(wt, div(a, linear(z, mv, F(1))))
            if wt is None:
                continue

            def record(a, tr, start):
                k, l, nl = tr
                assert k >= start, (diag, k, start, tr)
                if k == start:
                    a[0] += l
                    a[1] += nl
                if k == start + 1:
                    a[1] += l

            insertion = (
                1,
                (1 - q) * sum(zz for zz, k in V),
                (1 - q) * sum(zz * k for zz, k in V),
            )
            if d == 1:
                record(Z1, wt, -1)
                record(K1, mult(wt, insertion), 0)
            else:
                record(K2, mult(wt, insertion), -1)
    assert K2[0] == Z1[0] * K1[0], (K2, Z1, K1)
    W = [sum(s), K1[0], K2[1] - Z1[0] * K1[1] - Z1[1] * K1[0]]
    return W


# Fundamental eRS is W divided by W at N=1 (also computed by localization).
if __name__ == "__main__":
    A = average((F(1),))
    for la in [(2, 0, 0), (1, 1, 0)]:
        s, E = spectral2(la)
        W = average(s)
        Wnorm = [
            W[0],
            W[1] - A[1] * W[0],
            W[2] - A[1] * W[1] + (A[1] ** 2 - A[2]) * W[0],
        ]
        print(
            "A=", A, "W=", W, "normalized=", Wnorm, "coincide?", E == Wnorm, flush=True
        )

        assert E == Wnorm
    assert A == [F(1), F(-2, 3), F(-8, 3)]
