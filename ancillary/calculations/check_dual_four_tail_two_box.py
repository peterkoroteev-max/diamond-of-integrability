"""Check the four-particle two-box identity (2.19) by four elliptic evaluations.

Default: exact rational function arithmetic on a generic marked Weierstrass
curve (requires python-flint). --prime uses a specified finite-field fiber
and makes no generic-parameter claim. There is no Fourier truncation.
Run with Python 3.9+, e.g. check_dual_four_tail_two_box.py 1,0,0,0
or check_dual_four_tail_two_box.py --width 3 (all 20 determinant-normalized
partitions of width at most three). A quick finite-field example is
check_dual_four_tail_two_box.py --prime 1000003 3,2,1,0.

The only particle waves used are the proven four-particle branching waves.
We build the two sides separately as sums of signed products of theta
values at integer combinations of Q and t. On each side we collect every
strictly decreasing exponent of the alternating output. Equality at
z=1/u_i for i=1,...,4 implies the identity in z when the evaluation
points are distinct and t^2 is nontrivial on the elliptic curve. The generic
curve is Y^2=4X^3+dX^2+(c^2-b^2-4-d)X+b^2 with Q=(0,b), t=(1,c).
The symbols b,c,d are algebraically independent. Translation and scaling
place two generic marked abscissas at 0 and 1. Hence this calculation
applies to a dense open set of all two-marked elliptic curves. A common
determinant shift extends any verified shape to all its translates.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations, combinations_with_replacement, permutations, product
from math import isqrt


def theta(v):
    return ((v, 1),)


def prod(*powers):
    d = Counter()
    for term, exponent in powers:
        for v, n in term:
            d[v] += n * exponent
    return tuple(sorted((v, n) for v, n in d.items() if n))


@cache
def f(k, d):
    if not d:
        return ()
    assert d > 0
    return prod((f(k, d - 1), 1), (theta((d, k)), 1), (theta((d - 1, k + 1)), -1))


@cache
def wave(mu):
    if len(mu) == 1:
        return {mu: {(): 1}}
    l = len(mu) - 1
    out = defaultdict(Counter)
    for nu in product(*(range(mu[i + 1], mu[i] + 1) for i in range(l))):
        factors = []
        for i in range(l):
            for j in range(i, l):
                factors.extend(
                    (
                        (f(j - i, nu[i] - nu[j]), 1),
                        (f(j - i, mu[i] - mu[j + 1]), 1),
                        (f(j - i, mu[i] - nu[j]), -1),
                        (f(j - i, nu[i] - mu[j + 1]), -1),
                    )
                )
        c = prod(*factors)
        for tail, cs in wave(nu).items():
            coord = (sum(mu) - sum(nu),) + tail
            for ff, val in cs.items():
                out[coord][prod((c, 1), (ff, 1))] += val
    return out


@cache
def alternate(mu, columns, u):
    out = defaultdict(Counter)
    for exps in permutations(columns):
        sg = (-1) ** sum(a < b for i, a in enumerate(exps) for b in exps[i + 1 :])
        for e, cs in wave(mu).items():
            row = tuple(a + b for a, b in zip(e, exps))
            if any(a <= b for a, b in zip(row, row[1:])):
                continue
            vec = tuple((a - u[0], b - u[1]) for a, b in zip(e, exps))
            if (0, 0) in vec:
                continue
            fs = tuple((v, 1) for v in vec)
            for ff, val in cs.items():
                out[row][prod((ff, 1), (fs, 1))] += sg * val
    return out


def grouped(cs):
    # Theta(z) is sigma in an additive lift times a common normalization
    # and an exponential of a linear plus quadratic form. Net polynomials
    # divide sigma(aQ+bt) by powers of sigma(Q),sigma(t),sigma(Q+t).
    # Matching (1,a,b,a^2,ab,b^2) keeps every removed factor constant on
    # a group of terms; consequently groupwise zero is sufficient.
    out = defaultdict(Counter)
    for fs, c in cs.items():
        if not c:
            continue
        gauge = [0] * 6
        normalized = Counter()
        for (a, b), n in fs:
            assert a or b
            for i, j in enumerate((1, a, b, a * a, a * b, b * b)):
                gauge[i] += n * j
            if a < 0 or (a == 0 and b < 0):
                a, b = -a, -b
                c *= (-1) ** (n % 2)
            normalized[a, b] += n
        out[tuple(gauge)][
            tuple(sorted((v, n) for v, n in normalized.items() if n))
        ] += c
    for group in out.values():
        terms = [(dict(fs), c) for fs, c in group.items() if c]
        if terms:
            yield terms


class FiniteCurve:
    # Same normalized sigma net as the generic curve. Use odd prime p,
    # E : y^2 = 4x^3 + d*x^2 + e*x + b^2, Q=(0,b), t=(1,c).
    def __init__(self, p, b=3, c=7, d=11):
        assert p > 3 and all(
            p % i for i in range(2, isqrt(p) + 1)
        ), "prime > 3 required"
        self.p, self.b, self.c, self.d = p, b % p, c % p, d % p
        self.e = e = (c * c - b * b - 4 - d) % p
        assert (
            d * d * e * e
            - 16 * e**3
            - 4 * d**3 * b * b
            - 432 * b**4
            + 72 * d * e * b * b
        ) % p

    def inv(self, a):
        if not a % self.p:
            raise ValueError(
                "Marked points collide or meet a denominator on this fiber"
            )
        return pow(a, -1, self.p)

    @cache
    def point(self, i, j):
        if (i, j) == (1, 0):
            return 0, self.b
        if (i, j) == (0, 1):
            return 1, self.c
        if i < 0 or (not i and j < 0):
            x, y = self.point(-i, -j)
            return x, -y % self.p
        if i > 0 and j:
            s = 1 if j > 0 else -1
            a, b = (i, j - s), (0, s)
        elif i:
            a, b = (i - 1, 0), (1, 0)
        else:
            a, b = (0, j - 1), (0, 1)
        x, y = self.point(*a)
        xx, yy = self.point(*b)
        m = (
            (12 * x * x + 2 * self.d * x + self.e) * self.inv(4 * y)
            if a == b
            else (yy - y) * self.inv(2 * (xx - x))
        )
        X = (m * m - self.d * self.inv(4) - x - xx) % self.p
        return X, (-y - 2 * m * (X - x)) % self.p

    @cache
    def net(self, i, j):
        if i < 0 or (not i and j < 0):
            return -self.net(-i, -j) % self.p
        if (i, j) == (0, 0):
            return 0
        if (i, j) in ((1, 0), (0, 1), (1, 1), (1, -1)):
            return 1
        if (i, j) == (2, 0):
            return -self.b % self.p
        if (i, j) == (0, 2):
            return -self.c % self.p
        if i >= 2:
            a, b = (i - 1, j), (i - 2, j)
            xp = 0
        else:
            s = 1 if j > 0 else -1
            a, b = (i, j - s), (i, j - 2 * s)
            xp = 1
        return (
            (xp - self.point(*a)[0])
            * self.net(*a) ** 2
            * self.inv(self.net(*b))
            % self.p
        )


def verify(mu, curve, prime):
    assert len(mu) == 4 and mu[-1] >= 0 and tuple(sorted(mu, reverse=True)) == mu
    u = tuple((a, 3 - i) for i, a in enumerate(mu))
    for i in range(4):
        for j in range(i):
            assert curve.net(
                u[i][0] - u[j][0], u[i][1] - u[j][1]
            ), "colliding spectral roots"
    assert curve.net(0, 2), "evaluation divisor has the wrong Abel class"
    rows = sums = 0
    for pivot, v in enumerate(u):
        # G_nu = ordinary alternant applied to P_nu, divided by its
        # spectral section. At a root of the original section the shifted
        # section for a surviving admissible pair has no zero. Dividing
        # the proposed coefficient by it produces precisely the two
        # theta(t*u_j/u_pivot)/theta(Q*u_j/u_pivot) factors below.
        # Do not mutate cached alternating outputs.
        dif = defaultdict(
            Counter, {m: c.copy() for m, c in alternate(mu, (4, 3, 1, 0), v).items()}
        )
        for I in combinations(range(4), 2):
            if pivot not in I:
                continue
            nu = tuple(a + int(i in I) for i, a in enumerate(mu))
            if any(a < b for a, b in zip(nu, nu[1:])):
                continue
            fs = []
            for j in I:
                a, h = u[j][0] - v[0], u[j][1] - v[1]
                fs.extend(((theta((a, h + 1)), 1), (theta((a + 1, h)), -1)))
                for i in range(j):
                    if i in I:
                        continue
                    a, h = u[i][0] - u[j][0], u[i][1] - u[j][1]
                    fs.extend(
                        (
                            (theta((a - 1, h + 1)), 1),
                            (theta((a, h - 1)), 1),
                            (theta((a, h)), -1),
                            (theta((a - 1, h)), -1),
                        )
                    )
            assert all((0, 0) not in dict(g) for g, n in fs if n < 0)
            if any((0, 0) in dict(g) for g, n in fs if n > 0):
                continue
            coef = prod(*fs)
            for m, cs in alternate(nu, (3, 2, 1, 0), v).items():
                for ff, c in cs.items():
                    dif[m][prod((ff, 1), (coef, 1))] -= c
        for m, cs in dif.items():
            rows += 1
            for terms in grouped(cs):
                sums += 1
                vs = {v for fs, c in terms for v in fs}
                lowest = {v: min(fs.get(v, 0) for fs, c in terms) for v in vs}
                values = {v: curve.net(*v) for v in vs}
                assert all(values.values()), "singular marked elliptic fiber"
                if not prime:
                    assert all(h.d for h in values.values())

                # Factor the sparse polynomial before substituting generic
                # division polynomials. This keeps common, high-degree
                # factors out of sums which already vanish.
                def evaluate(ts):
                    if prime:
                        return sum(c * product_mod(fs, prime) for fs, c in ts) % prime
                    if len(ts) == 1:
                        ff, c = ts[0]
                        val = c
                        for w, n in ff.items():
                            val *= values[w] ** n
                        return val
                    common = {w: min(fs.get(w, 0) for fs, _ in ts) for w in ts[0][0]}
                    common = {w: n for w, n in common.items() if n}
                    if common:
                        val = evaluate(
                            [
                                (
                                    {
                                        w: n - common.get(w, 0)
                                        for w, n in fs.items()
                                        if n > common.get(w, 0)
                                    },
                                    c,
                                )
                                for fs, c in ts
                            ]
                        )
                        if val:
                            for w, n in common.items():
                                val *= values[w] ** n
                        return val
                    count = Counter(w for fs, c in ts for w in fs)
                    if not count:
                        return sum(c for fs, c in ts)
                    w = max(count, key=count.get)
                    left = [(fs, c) for fs, c in ts if w in fs]
                    right = [(fs, c) for fs, c in ts if w not in fs]
                    return evaluate(left) + evaluate(right)

                def product_mod(fs, p):
                    val = 1
                    for w, n in fs.items():
                        val = val * pow(values[w], n, p) % p
                    return val

                total = evaluate(
                    [
                        (
                            {
                                w: fs.get(w, 0) - k
                                for w, k in lowest.items()
                                if fs.get(w, 0) > k
                            },
                            c,
                        )
                        for fs, c in terms
                    ]
                )
                if prime:
                    total %= prime
                elif not isinstance(total, int):
                    assert total.d
                assert not total, (mu, pivot, m)
    print(
        f"{mu}: {rows} spectral-root/alternant-row comparisons, {sums} nontrivial elliptic sums",
        flush=True,
    )
    return rows, sums


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("shapes", nargs="*")
    parser.add_argument("--prime", type=int)
    parser.add_argument(
        "--width",
        type=int,
        help="include all partitions with last part zero and first part at most this width",
    )
    args = parser.parse_args()
    if args.prime:
        curve = FiniteCurve(args.prime)
        print(
            f"Marked elliptic curve over F_{args.prime}, Q=(0,3), t=(1,7), d=11",
            flush=True,
        )
    else:
        try:
            from check_dual_minor_elliptic_curve import Curve
        except ModuleNotFoundError as error:
            if error.name != "flint":
                raise
            parser.error(
                "generic-mode checks require python-flint; the --prime checks use the standard library"
            )
        curve = Curve()
        print(
            "Generic marked elliptic curve; symbolic arithmetic in the three curve parameters",
            flush=True,
        )
    shapes = []
    if args.width is not None:
        if args.width < 0:
            parser.error("width must be nonnegative")
        shapes += [
            x[::-1] + (0,)
            for x in combinations_with_replacement(range(args.width + 1), 3)
        ]
    for shape in args.shapes or ([] if shapes else ["0,0,0,0", "1,0,0,0"]):
        mu = tuple(map(int, shape.split(",")))
        if len(mu) != 4 or mu[-1] < 0 or tuple(sorted(mu, reverse=True)) != mu:
            parser.error(
                f"expected four weakly decreasing nonnegative parts, got {shape}"
            )
        if mu not in shapes:
            shapes.append(mu)
    nrows = nsums = 0
    for mu in shapes:
        a, b = verify(mu, curve, args.prime)
        nrows += a
        nsums += b
    print(
        f"Passed {len(shapes)} partitions, {nrows} comparisons, {nsums} nontrivial sums",
        flush=True,
    )
