"""Compare generic rank-two eRS energies with the full fundamental Wilson line.
Requires python-flint. All comparisons are polynomial identities in the
indeterminates s1/s2, Q and t, unless --sample is set. The bulk sum is
normalized at finite second rotation, before taking its stationary term.
Run with --degree 7 to reproduce the certificate in the manuscript.
"""

import argparse
from collections import Counter
from functools import cache
from itertools import product
from math import prod
from time import monotonic
from check_ers_wilson_full_line import colors

arg = argparse.ArgumentParser(description=__doc__)
arg.add_argument("--degree", type=int, default=3)
arg.add_argument("--sample", action="store_true")
arg.add_argument(
    "--mass",
    type=int,
    help="A numerical t slice; keep the framing and Q indeterminate.",
)
opts = arg.parse_args()
K = opts.degree
if opts.sample:
    from fractions import Fraction as F

    a, q, t = map(F, (5, 2, 3))
else:
    from ers_rank_three_field import F, C

    a, _, q, t, _ = map(F, C.gens())
if opts.mass:
    t = F(opts.mass)
u = t / q
start = monotonic()


def status(msg):
    print(f"{msg} ({monotonic()-start:.1f} seconds)", flush=True)


def jacobi():
    # y=X2/X1, (y,v=p/y) the positive cyclic variables. Multiply the
    # gauged spectral equation by theta_p(y). The Jacobi summand indexed
    # by j has cyclic degree (j(j+1)/2,j(j-1)/2).
    W = {(0, 0): F(1)}
    E = [a + 1]
    js = []
    for j in range(-K - 1, K + 2):
        dy, dv = j * (j + 1) // 2, j * (j - 1) // 2
        if max(dy, dv) <= K and j:
            js.append((dy, dv, j, (-1) ** abs(j)))

    def value(i, l):
        return W.get((i, l), F(0))

    for y, v in sorted(product(range(K + 1), repeat=2), key=sum):
        if not (y or v):
            continue
        D = F(0)
        for dy, dv, j, sgn in js + [(0, 0, 0, 1)]:
            yc, vc = y - dy, v - dv
            if min(yc, vc) < 0:
                continue
            if j:
                z = q ** (vc - yc)
                D += sgn * (a * z * t**-j + t**j / z - E[0]) * value(yc, vc)
            for h in range(1, min(yc, vc, len(E) - 1) + 1):
                D -= sgn * E[h] * value(yc - h, vc - h)
        if y == v:
            E.append(D)
            W[y, v] = F(0)
        else:
            z = q ** (v - y)
            W[y, v] = D / (E[0] - a * z - 1 / z)
    return E


def mul(A, B, n):
    return [sum((A[j] * B[k - j] for j in range(k + 1)), F(0)) for k in range(n + 1)]


def div(A, B, n):
    assert B[0]
    T = []
    for k in range(n + 1):
        T.append((A[k] - sum((B[j] * T[k - j] for j in range(1, k + 1)), F(0))) / B[0])
    return T


@cache
def binom(k, n):
    if n == 0:
        return 1
    return binom(k, n - 1) * (k - n + 1) // n


@cache
def base(A, Q):
    return a**A * q**Q


@cache
def factor(A, Q, R, n):
    # e = q2 - 1; tangent monomial Y = a^A Q^Q (1+e)^R.
    # u=t/Q is generic, including for a fixed nonzero rational mass slice.
    M = base(A, Q)
    z = [M * binom(R, i) for i in range(n + 2)]
    N = list(z)
    N[0] -= u
    D = list(z)
    D[0] -= 1
    nd = int(not N[0])
    dd = int(not (A or Q))
    if nd and not R:
        return 0, [F(0)] * (n + 1)
    if dd:
        assert R
    return nd - dd, div(N[nd:], D[dd:], n)


def tangent(parts):
    V = [
        (1 - i, -c, r)
        for i, lam in enumerate(parts)
        for r, w in enumerate(lam)
        for c in range(w)
    ]
    T = Counter()
    for A, Q, R in V:
        for B in (0, 1):
            T[B - A, -Q, -R] += 1
            T[A - B, Q - 1, R + 1] += 1
        for B, P, S in V:
            z, k, j = A - B, Q - P, R - S
            T[z, k, j] -= 1
            T[z, k - 1, j] += 1
            T[z, k, j + 1] += 1
            T[z, k - 1, j + 1] -= 1
    assert all(n >= 0 for n in T.values()) and sum(T.values()) == 4 * len(V)
    return V, T


def bulk():
    # Store [e^j] e^d times the degree d summand. Only K-1 jets
    # of a tangent weight are required since the insertion difference
    # (1-Q^-1)e V is divisible by e. The raw denominator is needed
    # only through p^(K-1) and it multiplies an insertion difference.
    nil = lambda: [F(0)] * K
    Z = [nil() for i in range(K)]
    Z[0][0] = F(1)
    B = [[F(0)] * (K + 1) for i in range(K + 1)]
    for d in range(1, K + 1):
        for part in colors(2, d):
            V, T = tangent(part)
            pole = sum(m for (A, Q, R), m in T.items() if (A, Q) == (0, 0))
            assert pole <= d
            n = K - 1 - d + pole
            if n < 0:
                continue
            weight = [u ** (-2 * d)] + [F(0)] * n
            val = 0
            for key, m in T.items():
                if not m:
                    continue
                v, R = factor(*key, n)
                val += v * m
                for i in range(m):
                    weight = mul(weight, R, n)
            offset = d + val
            if d < K:
                for j, item in enumerate(weight):
                    if j + offset < K:
                        Z[d][j + offset] += item
            ins = [
                (1 - 1 / q) * sum(base(A, Q) * binom(R, i) for A, Q, R in V)
                for i in range(n + 1)
            ]
            raw = mul(weight, ins, n)
            for j, item in enumerate(raw):
                if 1 + j + offset <= K:
                    B[d][1 + j + offset] += item
        status(f"bulk p^{d}")
    # Formal division at finite rotation. Every lower negative Laurent
    # coefficient of the bulk-normalized insertion must vanish separately.
    out = [a + 1]
    for d in range(1, K + 1):
        for h in range(1, d):
            z = mul(Z[h], B[d - h][1:], K - 1)
            for j, c in enumerate(z):
                B[d][j + 1] -= c
        assert all(not z for z in B[d][:d]), ("stationary pole", d)
        out.append(B[d][d])
    return out


def auxiliary():
    # Universal line/bulk factor in the fundamental exterior degree.
    A = [F(1)] + [F(0)] * K
    B = list(A)
    for n in range(1, K + 1):
        for v, arr in ((1, A), (1 / q, A), (u, B), (1 / t, B)):
            for j in range(K, n - 1, -1):
                arr[j] -= v * arr[j - n]
    return div(A, B, K)


if __name__ == "__main__":
    E = jacobi()
    status("spectral recurrence")
    for j, e in enumerate(E):
        if not opts.sample:
            print(
                f"  energy[{j}] numerator, denominator term counts {e.stats()}",
                flush=True,
            )
    # Check the new simple framing pole at each order against the closed
    # single-row formula independently of the Wilson moment computation.
    if not opts.sample:
        generators = list(C.gens())
        for l, e in enumerate(E[1:], 1):
            pole = (a - q**l).n
            quotient, remainder = divmod(e.d, pole)
            assert not remainder
            sub = list(generators)
            sub[0] = generators[2] ** l
            numerator = e.n.compose(*sub)
            denominator = quotient.compose(*sub)
            assert denominator
            res = F(numerator, denominator)
            product_ratio = prod(
                (1 - t * q**j) * (1 - q ** (j + 1) / t) for j in range(l)
            )
            product_ratio /= prod((1 - q**j) ** 2 for j in range(1, l))
            assert not (res - product_ratio**2 / (1 - q**-l)), ("new pole", l)
        status("closed framing residues")
    W = bulk()
    L = mul(W, auxiliary(), K)
    for j, (e, h) in enumerate(zip(E, L)):
        assert not (e - h), ("disagreement", j)
        if opts.sample:
            print(j, e)
    status(
        f"All stationary poles cancel, all full-line coefficients agree through p^{K}."
    )
