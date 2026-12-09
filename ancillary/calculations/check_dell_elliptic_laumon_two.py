"""Compare theta-weighted affine Laumon localization with the rank-two KS pencil.

We work in Y=x1/x2, V=p/Y with the reversed homogeneous Shiraishi flag.
Euler factors are Theta_omega(beta M)/Theta_omega(M), beta=Q/t. Strip the leading character with shift
weights (s2,s1/t). Divide by the position-constant series at finite
kappa before taking its stationary value. Formal arithmetic is exact.
"""

from argparse import ArgumentParser
from functools import cache
from itertools import product
from fractions import Fraction
from math import comb
from check_ers_shiraishi_wave import factors
from check_ers_wilson_full_line import colors


def binom(h, i):
    if h >= 0:
        return comb(h, i) if i <= h else 0
    return (-1) ** i * comb(i - h - 1, i)


def run(q, t, s, K, W):
    beta = q / t
    zero = q * 0
    one = zero + 1

    def trunc(arr, E=K):
        return [
            [
                arr[e][w] if e < len(arr) and w < len(arr[e]) else zero
                for w in range(W + 1)
            ]
            for e in range(E + 1)
        ]

    def unit(v=one):
        return trunc([[v]])

    def mul(A, B):
        out = unit(zero)
        for i, j in product(range(K + 1), range(W + 1)):
            if not A[i][j]:
                continue
            for h, k in product(range(K + 1 - i), range(W + 1 - j)):
                if B[h][k]:
                    out[i + h][j + k] += A[i][j] * B[h][k]
        return out

    def div(A, B):
        C = unit(zero)
        for i, j in product(range(K + 1), range(W + 1)):
            c = A[i][j]
            for h in range(i + 1):
                for k in range(j + 1):
                    if (h or k) and B[h][k] and C[i - h][j - k]:
                        c -= B[h][k] * C[i - h][j - k]
            C[i][j] = c / B[0][0]
        return C

    def th(v, h):
        A = trunc([], K + 1)
        for l in range(-W - 2, W + 3):
            k = l * (l - 1) // 2
            if k > W:
                continue
            c = (-1 if l % 2 else 1) * v**l
            for e in range(K + 2):
                bi = binom(h * l, e)
                if bi:
                    A[e][k] += c * bi
        return A

    @cache
    def euler(i, j, l, h):
        M = s[j] / s[i] * q**l
        B = th(M, h)
        A = th(beta * M, h)
        a = int(not A[0][0])
        b = int(not B[0][0])
        if a and not any(any(k for k in row) for row in A):
            return 0, unit(zero)
        assert A[a][0] and B[b][0]
        return a - b, div(trunc(A[a:]), trunc(B[b:]))

    @cache
    def pair(i, j, L, M):
        val = 0
        A = unit()
        for x, h in factors(L, M, j - i, 2, SymbolExponent(1)):
            v, B = euler(i, j, x.e, h)
            val += v
            A = mul(A, B)
        return val, A

    ds = sorted(product(range(K + 1), repeat=2), key=lambda d: (sum(d), d))
    raw = {d: unit(zero) for d in ds}
    for d in range(2 * K + 1):
        for L in colors(2, d):
            a = sum(L[0][::2]) + sum(L[1][1::2])
            b = d - a
            if max(a, b) > K:
                continue
            v = 0
            A = unit(beta ** (-d))
            for i, j in product(range(2), repeat=2):
                k, B = pair(i, j, L[i], L[j])
                v += k
                A = mul(A, B)
            off = min(a, b) + v
            assert off >= 0
            for e, w in product(range(off, K + 1), range(W + 1)):
                raw[a, b][e][w] += A[e - off][w]
    quot = {}
    f = {}
    for d in ds:
        A = trunc(raw[d])
        h = min(d)
        for j in range(1, h + 1):
            B = mul(raw[j, j], quot[d[0] - j, d[1] - j])
            A = [[i - j for i, j in zip(a, b)] for a, b in zip(A, B)]
        assert not any(any(row) for row in A[:h]), ("stationary pole", d)
        quot[d] = A
        f[d] = A[h]

    def left(d, w, r):
        # Multiply D_r on the left by theta_p(Y); scalar energies commute.
        v = zero
        a, b = d
        for i in range(-W - 2, W + 3):
            j = r - i
            k = i * (i - 1) // 2 + j * (j - 1) // 2
            if k > w:
                continue
            for l in range(-K - 1, K + 2):
                h = l * (l - 1) // 2
                e = (a - h - l, b - h)
                if e not in f or not f[e][w - k]:
                    continue
                v += (
                    (-1 if l % 2 else 1)
                    * s[1] ** i
                    * s[0] ** j
                    * t ** ((i - j) * l)
                    * q ** ((e[0] - e[1]) * (i - j))
                    * f[e][w - k]
                )
        return v

    E = {}
    base = {(d, w): left(d, w, 0) for d in ds for w in range(W + 1)}
    for d in ds:
        for w in range(W + 1):
            r = left(d, w, 1)
            for a in range(min(d) + 1):
                for b in range(w + 1):
                    if (a, b) in E:
                        r -= E[a, b] * base[(d[0] - a, d[1] - a), w - b]
            if d[0] == d[1]:
                E[d[0], w] = r  # base[(0,0),0]=1
            elif r:
                raise ValueError(f"residual Y^{d[0]} V^{d[1]} omega^{w}: {r}")
    return E


class SymbolExponent:
    """Track the Q exponent emitted by Shiraishi's factors()."""

    def __init__(self, e):
        self.e = e

    def __pow__(self, e):
        return type(self)(self.e * e)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--box", type=int, default=3)
    p.add_argument("--omega", type=int, default=2)
    p.add_argument("--generic", action="store_true")
    args = p.parse_args()
    if args.generic:
        from ers_rank_three_field import F, C

        a, _, q, b, _ = map(F, C.gens())
        t = q / b
        s = (a, F(1))
    else:
        q, t, a = map(Fraction, (2, 3, 5))
        s = (a, Fraction(1))
    E = run(q, t, s, args.box, args.omega)
    print(f"All modes in [0,{args.box}]^2 through omega^{args.omega} agree.")
    if not args.generic:
        for k, v in E.items():
            print(k, v)
