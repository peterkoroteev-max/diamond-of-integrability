"""Compute the energy polynomial from the separated framing orbits, for arbitrary rank.

Independent comparison with all particle operators is done in the cyclic chamber.
Standard library for parameter choices; --generic uses python-flint over the
field in (s1/s3, s2/s3, Q, t) for three particles.
"""

from argparse import ArgumentParser
from fractions import Fraction
from itertools import combinations
from math import prod
from functools import cache
from time import monotonic

from check_ers_wilson_full_line import chamber, line


def coeffs(roots):
    """Ascending coefficients of the monic polynomial with the given roots."""
    p = [1]
    for x in roots:
        p = [-p[0] * x, *(a - b * x for a, b in zip(p, p[1:])), p[-1]]
    return p


def separated(s, q, t, K, verbose=False):
    """Compute normalized orbit series up to p^K; eliminate the spectral polynomial.

    Use N-1 compatibility equations for interpolation and check the last.
    Each p^k only needs modes -k<=n<=K-k.
    """
    N = len(s)
    u = t / q
    # chi[0] is evaluated as a product, to avoid expression swell in the field.
    chi = [
        tuple(
            (-1) ** r * sum(prod(I) for I in combinations(s, r)) for r in range(N + 1)
        )
    ]
    b = tuple(1 / z for z in s)
    orbits = [{(0, 0): 1} for _ in s]
    # Lagrange basis with value zero at w=0, using the first N-1 nodes.
    basis = []
    for i, z in enumerate(b[:-1]):
        other = tuple(v for j, v in enumerate(b[:-1]) if j != i)
        denom = z * prod((z - v for v in other), start=1)
        basis.append([0] + [v / denom for v in coeffs(other)])

    @cache
    def value(a, k, n, j):
        w = b[a] * q**n * u**j
        if k == 0:
            return prod(1 - z * w for z in s)
        ans = 0
        for c in reversed(chi[k]):
            ans = ans * w + c
        return ans

    def residual(a, k, n):
        total = 0
        for j in range(-K - 1, K + 2):
            l = j * (j - 1) // 2
            if l > k:
                continue
            for h in range(min(len(chi) - 1, k - l) + 1):
                x = orbits[a].get((k - l - h, n - j), 0)
                if x:
                    total += (-1 if j % 2 else 1) * x * value(a, h, n, j)
        return total

    def solve(a, k, n):
        z = value(a, 0, n, 0)
        if not z:
            raise ValueError(f"resonant orbit a={a}, n={n}")
        orbits[a][k, n] = -residual(a, k, n) / z

    for k in range(K + 1):
        if k:
            R = []
            for a in range(N):
                for n in range(-k, 0):
                    solve(a, k, n)
                R.append(-residual(a, k, 0))
            p = [sum(f[j] * R[i] for i, f in enumerate(basis)) for j in range(N)]
            chi.append(tuple(p) + (0,))
            assert all(not (value(a, k, 0, 0) - R[a]) for a in range(N)), (
                "orbit compatibility",
                k,
            )
        for a in range(N):
            for n in range(1, K - k + 1):
                solve(a, k, n)
        if verbose:
            print("orbit compatibility at", k, flush=True)
    return {r: [(-1) ** r * h[r] for h in chi] for r in range(1, N)}


def run(s, q, t, k, with_line=False):
    start = monotonic()
    e = separated(s, q, t, k, True)
    print(
        f"N={len(s)}, order {k} separated values recovered ({monotonic()-start:.2f}s)",
        flush=True,
    )
    d = chamber(s, q, t, k)
    for r in e:
        for j in range(k + 1):
            assert not (e[r][j] - d[r][j]), (s, r, j)
    if with_line:
        assert e == line(s, q, t, k)
        print("All full-line coefficients agree at finite order.", flush=True)
    print(
        f"Every noncentral energy agrees through p^{k} ({monotonic()-start:.2f}s).",
        flush=True,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--rank", type=int, default=3)
    p.add_argument("--degree", type=int, default=4)
    p.add_argument("--generic", action="store_true")
    p.add_argument("--second", action="store_true", help="use a second regular point")
    p.add_argument(
        "--line",
        action="store_true",
        help="also sum the ordinary and auxiliary Wilson partitions at this rational framing",
    )
    args = p.parse_args()
    if args.generic and args.line:
        p.error("--line is available only with rational parameter choices")
    if args.degree < 0:
        p.error("degree must be nonnegative")
    if args.generic:
        if args.rank != 3:
            p.error("the generic run uses three framings up to common scaling")
        from ers_rank_three_field import F, C

        a, b, q, t, _ = map(F, C.gens())
        run((a, b, F(1)), q, t, args.degree)
    else:
        base = (5, 11, 29, 83, 241, 727)
        if not 2 <= args.rank <= len(base):
            p.error("sample rank must be between 2 and 6")
        s = tuple(Fraction(a) for a in base[: args.rank])
        q, t = Fraction(1, 2), Fraction(1, 3)
        if args.second:
            s = (17 * s[0],) + s[1:-1] + (s[-1] / 17,)
            q, t = Fraction(2, 3), Fraction(3, 5)
        run(s, q, t, args.degree, args.line)
