"""Compare the two-particle elliptic Wilson spectral line with the KS energy.
The Wilson side uses ordinary ADHM fixed points and auxiliary partitions.
The KS side uses the marked Laumon calculation check_dell_elliptic_laumon_two.
Two spectral evaluations remove the unknown scalar normalization of the line.
All arithmetic is exact, finite bulk rotation first and stationarity last.
We use stationary auxiliary shifts: the normalized bulk expectation for
each fixed set of spectral arguments is checked regular before the limit.
Analytic rotation-dependent auxiliary shifts then have the same limit.
With --generic the first spectral evaluation is an indeterminate, so the
test checks equality of meromorphic sections up to a scalar at each order.
"""

from collections import Counter
from fractions import Fraction
from itertools import product
from argparse import ArgumentParser
from check_ers_wilson_full_line import colors, partitions
from check_dell_elliptic_laumon_two import run, binom


def line(Q, t, s, z, K, W):
    q = 1 / Q
    u = t / Q
    v = 1 / t
    beta = 1 / u
    zero = Q * 0
    one = zero + 1

    def Z(E=K):
        return [[zero for _ in range(W + 1)] for _ in range(E + 1)]

    def unit():
        c = Z()
        c[0][0] = one
        return c

    def add(A, B, n=1):
        return [[x + y * n for x, y in zip(r, c)] for r, c in zip(A, B)]

    def mul(A, B):
        C = Z()
        for i, j in product(range(K + 1), range(W + 1)):
            if not A[i][j]:
                continue
            for k, l in product(range(K + 1 - i), range(W + 1 - j)):
                if B[k][l]:
                    C[i + k][j + l] += A[i][j] * B[k][l]
        return C

    def inv(A):
        C = Z()
        for i, j in product(range(K + 1), range(W + 1)):
            C[i][j] = (
                int(i == j == 0)
                - sum(
                    A[k][l] * C[i - k][j - l]
                    for k in range(i + 1)
                    for l in range(j + 1)
                    if k + l and A[k][l] and C[i - k][j - l]
                )
            ) / A[0][0]
        return C

    def th(M, h):
        C = Z(K + 1)
        for j in range(-W - 2, W + 3):
            d = j * (j - 1) // 2
            if d > W:
                continue
            for i in range(K + 2):
                if b := binom(j * h, i):
                    C[i][d] += (-1 if j % 2 else 1) * M**j * b
        return C

    def fold(weights):
        A = unit()
        off = 0
        for M, h, n in weights:
            if not n:
                continue
            B = th(M, h)
            v0 = int(not B[0][0])
            assert B[v0][0], (n, h)
            B = B[v0 : v0 + K + 1]
            off += v0 * n
            if n < 0:
                B = inv(B)
            for _ in range(abs(n)):
                A = mul(A, B)
        return off, A

    def characters(P):
        # Tuple powers (s1,s2,q,u) and q2 exponent. Keep exponents to use
        # exactly the same dictionary over rational and symbolic coefficient fields.

        def plus(a, b):
            return tuple(i + j for i, j in zip(a, b))

        def neg(a):
            return tuple(-i for i in a)

        Q1 = (0, 0, 1, 0)
        S0 = [(1, 0, 0, 0), (0, 1, 0, 0)]
        boxes = [
            (plus(S0[i], (0, 0, j, 0)), h)
            for i in range(2)
            for h, row in enumerate(P[i])
            for j in range(row)
        ]
        T = Counter()
        Y = Counter({(b, 0): 1 for b in S0})
        for a, i in boxes:
            Y[a, i] -= 1
            Y[plus(Q1, a), i] += 1
            Y[a, i + 1] += 1
            Y[plus(Q1, a), i + 1] -= 1
            for b in S0:
                T[plus(b, neg(a)), -i] += 1
                T[plus(Q1, plus(a, neg(b))), 1 + i] += 1
            for b, j in boxes:
                c = plus(a, neg(b))
                k = i - j
                T[c, k] -= 1
                T[plus(c, Q1), k] += 1
                T[c, k + 1] += 1
                T[plus(c, Q1), k + 1] -= 1
        assert all(n >= 0 for n in T.values())
        return T, Y

    def mon(k):
        i, j, l, h = k
        return s[0] ** i * s[1] ** j * q**l * u**h

    bulk = [Z() for _ in range(K + 1)]
    raw = {}
    for k in range(K + 1):
        for aux in partitions(k):
            C = Counter({(0, 0): 1})
            for i, row in enumerate(aux):
                for j in range(row):
                    C[i, j] -= 1
                    C[i + 1, j] += 1
                    C[i, j + 1] += 1
                    C[i + 1, j + 1] -= 1
            raw[aux] = [Z() for _ in range(K + 1 - k)]
            for d in range(K + 1 - k):
                for P in colors(2, d):
                    T, Y = characters(P)
                    factors = []
                    for (m, h), e in T.items():
                        if e:
                            factors.extend([(beta * mon(m), h, e), (mon(m), h, -e)])
                    pole, A = fold(factors)
                    off = d + pole
                    assert off >= 0
                    A = [[w * u ** (2 * d) for w in row] for row in A]
                    if not k:
                        bulk[d] = add(bulk[d], (Z()[:off] + A)[: K + 1])
                    factors = [
                        (z * mon(m) * u**i * v**j, h, e * n)
                        for (m, h), e in Y.items()
                        for (i, j), n in C.items()
                        if e * n
                    ]
                    val, B = fold(factors)
                    assert val == 0
                    raw[aux][d] = add(raw[aux][d], (Z()[:off] + mul(A, B))[: K + 1])
    out = [[zero for w in range(W + 1)] for d in range(K + 1)]
    for aux, rawA in raw.items():
        scaled = []
        k = sum(aux)
        for d, A in enumerate(rawA):
            for j in range(1, d + 1):
                A = add(A, mul(bulk[j], scaled[d - j]), -1)
            scaled.append(A)
            assert not any(any(row) for row in A[:d]), ("NS pole", aux, d)
            for w in range(W + 1):
                out[k + d][w] += A[d][w]
    # The auxiliary partition count is a position- and z-independent unit
    # and cancels in our projective comparison, as does the triple-product
    # scalar common to all evaluations of the degree-two section.
    return out


def verify(Q, t, s, z1, z2, K, W):
    E = run(Q, t, s, K, W)
    zero = 0 * Q

    def current(z):
        dint = s[0] * s[1]
        A = [[zero for _ in range(W + 1)] for _ in range(K + 1)]
        for n in range(-W - 2, W + 3):
            w = n * (n - 1)
            if w <= W:
                A[0][w] += dint**n * z ** (2 * n)
            for d, j in product(range(K + 1), range(W + 1)):
                w = n * n + j
                if w <= W:
                    A[d][w] -= E[d, j] * dint**n * z ** (2 * n + 1)
        return A

    left, right = line(Q, t, s, z1, K, W), line(Q, t, s, z2, K, W)
    A, B = current(z1), current(z2)
    for d, w in product(range(K + 1), range(W + 1)):
        res = sum(
            left[i][j] * B[d - i][w - j] - right[i][j] * A[d - i][w - j]
            for i in range(d + 1)
            for j in range(w + 1)
        )
        if res:
            raise ValueError((d, w, str(res)))
    print(
        f"Projective elliptic Wilson line equals the KS current at both spectral evaluations through p^{K} omega^{W}.",
        flush=True,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--p", type=int, default=2)
    p.add_argument("--omega", type=int, default=1)
    p.add_argument("--generic", action="store_true")
    v = p.parse_args()
    if v.generic:
        from ers_rank_three_field import F, C

        a, _, Q, beta, z1 = map(F, C.gens())
        t = Q / beta
        s = (a, F(1))
        z2 = F(11)
    else:
        Q, t, a, z1, z2 = map(Fraction, (2, 3, 5, 7, 11))
        s = (a, Fraction(1))
    verify(Q, t, s, z1, z2, v.p, v.omega)
