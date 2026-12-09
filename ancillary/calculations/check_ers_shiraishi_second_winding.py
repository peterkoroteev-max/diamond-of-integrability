"""Certify the complete rank-two Laumon equation modulo p^3.

By default run two parameter specializations (with arbitrary framing and
relative exponent) in SymPy. With --wolfram WOLFRAMKERNEL, run additionally
the generic verification in the four-indeterminate rational function field.
The Nekrasov Pochhammer strings are reduced by their exact affine endpoints.
"""

# Derive the stable table with exact affine endpoints (slope in m, intercept).
from collections import Counter, defaultdict
from itertools import product
from functools import lru_cache
from math import prod
from fractions import Fraction as F
from check_wilson_fundamental_normalization import partitions
from sympy import QQ
from sympy.polys.fields import field


def shapes(m, k):
    # m=None represents the stable m >= k range. At finite m, all boxes
    # outside the leading row total <=2k, by vertical pairing.
    for other in range(2 * k + 1):
        for n in range(other + 1):
            for tail in partitions(n):
                j = 2 * k - other
                if j > k:
                    continue
                head = (int(m is None), j + (m or 0))
                if m is not None and tail and tail[0] > head[1]:
                    continue
                for B in partitions(other - n):
                    A = ((head,) if head != (0, 0) else ()) + tuple(
                        (0, u) for u in tail
                    )
                    B = tuple((0, u) for u in B)
                    if sum(v for u, v in A[1::2] + B[::2]) == k:
                        yield A, B


def intervals(P):
    E = Counter()
    for i, j in product(range(2), repeat=2):
        la, mu = P[i], P[j]
        for side, (l, n) in enumerate([(la, mu), (mu, la)]):
            for J, L in enumerate(l):
                T = l[J + 1] if J + 1 < len(l) else (0, 0)
                for I in range(J + 1):
                    H = n[I] if I < len(n) else (0, 0)
                    if side == 0:
                        if (J - I - (j - i)) % 2:
                            continue
                        first = (T[0] - H[0], T[1] - H[1])
                        stop = (L[0] - H[0], L[1] - H[1])
                        kap = J - I
                    else:
                        if (J - I + (j - i) + 1) % 2:
                            continue
                        first = (H[0] - L[0], H[1] - L[1])
                        stop = (H[0] - T[0], H[1] - T[1])
                        kap = I - J - 1
                    E[i - j, kap, *first] += 1
                    E[i - j, kap, *stop] -= 1
    return E


@lru_cache(None)
def table(m, k):
    c = (1, 0) if m is None else (0, m)
    base = intervals((((c,) if c != (0, 0) else ()), ()))
    out = []
    for P in shapes(m, k):
        E = intervals(P)
        E.subtract(base)
        starts = defaultdict(dict)
        for (a, kap, slope, v), n in E.items():
            if n:
                starts[a, kap, slope][v] = n
        # Each interval end cancels with starts of the SAME slope after
        # division by c_m(kappa). This eliminates the infinite m strings.
        terms = []
        for (a, kap, slope), M in starts.items():
            running = 0
            for v in range(min(M), max(M) + 1):
                running += M.get(v, 0)
                if running:
                    terms.append((a, v, slope, kap, running))
            assert running == 0
        out.append(terms)
    return out


def zerocoeff(m, k, a, q, b, X):
    total = {}
    for terms in table(m, k):
        L = b ** (-2 * k)
        f = 0
        d1 = 0
        d2 = 0
        for i, j, s, h, n in terms:
            M = a**i * q**j * X**s
            if M == 1:
                assert h
                L *= ((b - 1) / h) ** n
                D = (1 + b) / (2 * (b - 1))
                d1 += n * h * D
                d2 += n * h * h * (F(1, 12) - D**2 / 2)
                f -= n
            else:
                N, A = 1 - b * M, 1 - M
                L *= (N / A) ** n
                D = M / A - b * M / N
                d1 += n * h * D
                d2 += n * h * h * (M / A**2 - b * M / N**2) / 2
        assert f >= -k
        for j, v in enumerate((L, L * d1, L * (d2 + d1**2 / 2))):
            total[f + j] = total.get(f + j, 0) + v
    return total


def trial(K, a, q, b, x):
    t = q / b

    def h(v):
        return (1 - b * v) / (1 - v)

    def R(v, A):
        return h(1 / v) * h(A / v) / b

    def A(j, y):
        return a * t**j / y + t ** (-j) * y - a - 1

    @lru_cache(None)
    def raw(m, k, A):
        return zerocoeff(m, k, A, q, b, x)

    @lru_cache(None)
    def gvals(m, A):
        raw0 = raw(0, 1, A)

        def diff(k, j):
            return raw(m, k, A).get(j, 0) - raw(0, k, A).get(j, 0)

        assert diff(1, -1) == 0 and diff(2, -2) == 0
        assert diff(2, -1) - raw0.get(-1, 0) * diff(1, 0) == 0
        return [
            1,
            diff(1, 0),
            diff(2, 0) - raw0.get(-1, 0) * diff(1, 1) - raw0.get(0, 0) * diff(1, 0),
        ]

    @lru_cache(None)
    def f(m, k, a):
        if k < 0:
            return 0
        if m < 0:
            return f(-m, k + m, 1 / a)
        c = prod(R(q**j, a) for j in range(1, m + 1))
        return c * gvals(m, a)[k]

    e = [a + 1]
    for k in (1, 2):
        for m in (0, *[j for j in range(-k, 4) if j]):
            v = q**m
            residual = A(0, v) * f(m, k, a) - A(-1, v / q) * f(m - 1, k, a)
            residual += A(-2, v / q**2) * f(m - 2, k - 1, a) - A(1, q * v) * f(
                m + 1, k - 1, a
            )
            residual -= sum(
                e[j]
                * (
                    f(m, k - j, a)
                    - f(m - 1, k - j, a)
                    + f(m - 2, k - 1 - j, a)
                    - f(m + 1, k - 1 - j, a)
                )
                for j in range(1, len(e))
            )
            if m == 0:
                e.append(residual)
            else:
                assert residual == 0, (k, m, residual)

    def shift(z, power):
        c = q**power
        if not hasattr(z, "denom"):
            return z

        def poly(p):
            return sum(
                K(v) * prod(g**h for g, h in zip(K.gens, exp)) * c ** exp[-1]
                for exp, v in p.items()
            )

        return poly(z.numer) / poly(z.denom)

    _, g1, g2 = gvals(None, a)
    rr = R(x, a)
    lo = R(x / q, a)
    up = R(q * x, a)
    assert (
        A(0, x) * (g2 - shift(g2, -1))
        + A(-2, x / q**2) * shift(g1, -2) / (rr * lo)
        - A(1, q * x) * up * shift(g1, 1)
        - e[1] * (g1 - shift(g1, -1) / rr + 1 / (rr * lo) - up)
        - e[2] * (1 - 1 / rr)
        == 0
    )


def verify_wolfram(kernel):
    import subprocess, tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as work:
        f = Path(work) / "shapes.wl"
        rows = []
        for m in [None, *range(9)]:
            for k in [1, 2]:
                v = (
                    str(table(m, k))
                    .replace("[", "{")
                    .replace("]", "}")
                    .replace("(", "{")
                    .replace(")", "}")
                )
                rows.append(f'rows[{m if m is not None else "All"},{k}]={v};')
        f.write_text("\n".join(rows))
        companion = Path(__file__).resolve().with_suffix(".wl")
        res = subprocess.run(
            [kernel, "-noinit", "-noprompt", "-script", str(companion)],
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        print(res.stdout, end="")
        if res.returncode or "generic two-instanton wave verified" not in res.stdout:
            raise RuntimeError("generic rational function certificate failed")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wolfram", metavar="WOLFRAMKERNEL", help="also verify at generic Q,t"
    )
    args = parser.parse_args()
    print(
        "Stable tail shape counts:", *[len(table(None, k)) for k in [1, 2]], flush=True
    )
    K, a, x = field("a,x", QQ)
    for q, t in [(F(1, 2), F(1, 3)), (F(2, 3), F(3, 5))]:
        trial(K, a, q, q / t, x)
        print(
            "rank two, Q =",
            q,
            "t =",
            t,
            ": complete generic-framing p^2 wave verified.",
            flush=True,
        )
    if args.wolfram:
        verify_wolfram(args.wolfram)
