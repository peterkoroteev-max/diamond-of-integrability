"""Check the original omitted-column equation on marked elliptic curves over F_p.

Build the wave by the interlacing product. Apply each determinant by its row
permutations and independently build the proposed vertical-strip sum. At each
of the n spectral roots retain every strictly decreasing alternating exponent.
The test therefore checks the entire alternating polynomial on the sampled
fiber, with no expansion in the elliptic parameter. Separately checks symmetry
of every input wave used. This finite-field regression is independent of the
row null relation used to prove the arbitrary-rank identity.
"""

from argparse import ArgumentParser
from collections import defaultdict
from functools import cache
from itertools import combinations, permutations, product

from check_dual_four_tail_two_box import FiniteCurve

# Keep each common theta/sigma and sigma-net normalization as a formal
# character. Multiplication adds the indices. These indices retain the factor
# counts, linear powers, and all three quadratic moments of the two points.
ZERO = (0,) * 6
ONE = (ZERO, 1)


def add(a, b, n=1):
    return tuple(x + n * y for x, y in zip(a, b))


def run(shape, strips, p):
    curve = FiniteCurve(p)

    @cache
    def th(a, b):
        c = curve.net(a, b)
        if (a or b) and not c:
            raise ValueError("A required theta value vanished on this fiber")
        return (1, a, b, a * a, a * b, b * b), c

    def times(a, b):
        return add(a[0], b[0]), a[1] * b[1] % p

    def ratio(a, b):
        return add(a[0], b[0], -1), a[1] * curve.inv(b[1]) % p

    def bump(d, key, n):
        v = (d.get(key, 0) + n) % p
        if v:
            d[key] = v
        elif key in d:
            del d[key]

    @cache
    def f(k, h):
        if h == 0:
            return ONE
        assert h > 0
        return times(f(k, h - 1), ratio(th(h, k), th(h - 1, k + 1)))

    @cache
    def wave(mu):
        if len(mu) == 1:
            return {mu: {ZERO: 1}}
        k = len(mu) - 1
        out = defaultdict(dict)
        for nu in product(*(range(mu[i + 1], mu[i] + 1) for i in range(k))):
            c = ONE
            for i in range(k):
                for j in range(i, k):
                    c = times(
                        c,
                        ratio(
                            times(f(j - i, nu[i] - nu[j]), f(j - i, mu[i] - mu[j + 1])),
                            times(f(j - i, mu[i] - nu[j]), f(j - i, nu[i] - mu[j + 1])),
                        ),
                    )
            head = sum(mu) - sum(nu)
            for m, terms in wave(nu).items():
                r = out[(head,) + m]
                for k0, v0 in terms.items():
                    bump(r, add(k0, c[0]), v0 * c[1])
        assert out[mu] == {ZERO: 1}, ("leading", mu)
        for m, terms in out.items():
            for i in range(k):
                sw = m[:i] + (m[i + 1], m[i]) + m[i + 2 :]
                assert terms == out.get(sw, {}), ("symmetry", mu, m, i)
        return out

    @cache
    def signed_perms(cols):
        return [
            (hs, (-1) ** sum(x < y for i, x in enumerate(hs) for y in hs[i + 1 :]))
            for hs in permutations(cols)
        ]

    @cache
    def alt(mu, cols, w):
        out = defaultdict(dict)
        for m, terms in wave(mu).items():
            for hs, sg in signed_perms(cols):
                row = tuple(a + b for a, b in zip(m, hs))
                if not all(a > b for a, b in zip(row, row[1:])):
                    continue
                g = ONE
                for a, h in zip(m, hs):
                    g = times(g, th(a - w[0], h - w[1]))
                    if not g[1]:
                        break
                if not g[1]:
                    continue
                k, c = g
                for k0, c0 in terms.items():
                    bump(out[row], add(k, k0), sg * c * c0)
        return out

    n = len(shape)
    levels = tuple(range(n - 1, -1, -1))
    U = tuple(zip(shape, levels))
    if n < 2 or any(a < b for a, b in zip(shape, shape[1:])) or shape[-1] < 0:
        raise ValueError("Shape must be a partition")
    for i in range(n):
        for j in range(i):
            assert th(shape[i] - shape[j], j - i)[1]
    for r in strips:
        if not 0 < r < n:
            raise ValueError("Strip size must be between 1 and n-1")
        assert th(0, r)[1]
        cols = tuple(j for j in range(n, -1, -1) if j != n - r)
        comparisons = 0
        for pivot, w in enumerate(U):
            actual = alt(shape, cols, w)
            lifted = defaultdict(dict)
            for I in combinations(range(n), r):
                if pivot not in I:
                    continue
                nu = tuple(a + int(i in I) for i, a in enumerate(shape))
                if any(a < b for a, b in zip(nu, nu[1:])):
                    continue
                C = ONE
                for j in I:
                    a, b = U[j][0] - w[0], U[j][1] - w[1]
                    C = times(C, ratio(th(a, b + 1), th(a + 1, b)))
                    for i in range(j):
                        if i in I:
                            continue
                        a, b = shape[i] - shape[j], j - i
                        C = times(
                            C,
                            ratio(
                                times(th(a - 1, b + 1), th(a, b - 1)),
                                times(th(a, b), th(a - 1, b)),
                            ),
                        )
                if not C[1]:
                    continue
                for row, ts in alt(nu, levels, w).items():
                    for g, val in ts.items():
                        bump(lifted[row], add(C[0], g), C[1] * val)
            for row in actual.keys() | lifted.keys():
                assert actual.get(row, {}) == lifted.get(row, {}), (
                    shape,
                    r,
                    pivot,
                    row,
                    p,
                )
                comparisons += 1
        print(
            f"N={n}, mu={shape}, strip={r}, F_{p}: {comparisons} alternating row/root comparisons",
            flush=True,
        )
    print(
        "input wave symmetry passed;",
        wave.cache_info().currsize,
        "distinct branching waves",
        flush=True,
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("shape", nargs="?", default="2,1,1,0,0")
    parser.add_argument(
        "--strips", help="comma-separated sizes; default tests every interior strip"
    )
    parser.add_argument("--prime", type=int, default=1000003)
    args = parser.parse_args()
    shape = tuple(map(int, args.shape.split(",")))
    strips = (
        tuple(map(int, args.strips.split(","))) if args.strips else range(1, len(shape))
    )
    run(shape, strips, args.prime)
