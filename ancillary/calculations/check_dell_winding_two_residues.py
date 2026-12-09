"""Check exact momentum-elliptic principal parts of the rank-two winding equation.

The spectral determinant eliminates the energy. Use H(z)=beta^(-1/2)
theta(beta z)/theta(z) with H(z)H(1/(beta z))=1. A term is a
Laurent monomial in shifted H's, whose exponents are (a,Q,beta,x,kappa).
"""

from collections import Counter, defaultdict
from fractions import Fraction as Fr
from functools import cache
from itertools import product
from math import comb
from check_ers_shiraishi_second_winding import table

EMPTY = ()


def key(c):
    return tuple(sorted((v, n) for v, n in c.items() if n))


def canon(vec):
    a, q, b, x, k = vec
    if (a, q, b, x, k) < (-a, -q, -b - 1, -x, -k):
        return (-a, -q, -b - 1, -x, -k), -1
    return vec, 1


def mon(*args):
    c = Counter()
    for *v, n in args:
        v, e = canon(tuple(v))
        c[v] += e * n
    return key(c)


def times(*m):
    c = Counter()
    for x in m:
        c.update(dict(x))
    return key(c)


def negmon(m):
    return tuple((v, -n) for v, n in m)


def pw(M):
    return Counter({M: 1})


def mult(A, B):
    r = Counter()
    for a, x in A.items():
        for b, y in B.items():
            r[times(a, b)] += x * y
    return Counter({m: n for m, n in r.items() if n})


def linear(*args):
    r = Counter()
    for i, A in args:
        for m, v in A.items():
            r[m] += i * v
    return Counter({m: n for m, n in r.items() if n})


def seq(k):
    return [(j, 1) for j in range(k)] if k >= 0 else [(j, -1) for j in range(k, 0)]


def D(j, l):
    return mon(
        *[(0, 0, jj, 1, 0, n) for jj, n in seq(l - j)],
        *[(1, 0, jj, -1, 0, n) for jj, n in seq(j + l)]
    )


def R(aa, j, m, s=1):
    return mon((0, -j, 0, -m, 0, s), (aa, -j, 0, -m, 0, s))


def raw(m, k, s, shift=0):
    r = Counter()
    for row in table(m, k):
        r[mon(*[(s * i, l - shift * x, 0, x, v, n) for i, l, x, v, n in row])] += 1
    return r


@cache
def G(m, k, s=1, j=0):
    if k == 0:
        return pw(EMPTY)
    if m == 0:
        return Counter()
    return linear(
        (1, raw(m, k, s, j)),
        *[(-1, mult(raw(0, i, s), G(m, k - i, s, j))) for i in range(1, k + 1)]
    )


def whole(k=2):
    res = Counter()
    # The formal m tail, stable for m >= k at degree k.
    for j, l in product(range(-k, k + 2), repeat=2):
        h = lambda n: n * (n - 1) // 2
        k2 = k - h(j) - h(l) - max(0, l)
        if k2 < 0:
            continue
        pref = times(
            D(j, l),
            *[R(1, -d, 1, -1) for d in range(j)],
            *[R(1, d, 1) for d in range(1, 1 - j)],
            *[R(-1 if l > 0 else 1, d, 0) for d in range(1, abs(l) + 1)]
        )
        for i in range(k2 + 1):
            A = mult(
                pw(pref), mult(G(None, i, 1, j), G(abs(l), k2 - i, -1 if l > 0 else 1))
            )
            res = linear((1, res), ((-1) ** ((j + l) % 2), A))
    return res


def roots(M):
    out = set()
    for mon in M:
        for (a, q, b, x, k), n in mon:
            if x:
                assert abs(x) == 1, "all position poles must be represented"
                out.add((Fr(-a, x), Fr(-q, x), Fr(-(b + (n < 0)), x)))
    return sorted(out)


def bin(n, r):
    return (
        comb(n, r) if 0 <= r <= n else (-1) ** r * comb(-n + r - 1, r) if n < 0 else 0
    )


def jet(A, root, order=0):
    # Evaluate [eta^0] at kappa=exp(eta*d), x=root*exp(d);
    # taking [d^z] afterwards equals the Laurent expansion in x of the
    # stationary coefficient (order of expansion eta first).
    out = Counter()
    worst = 0
    for term, coeff in A.items():
        fs = Counter()
        for (a, q, b, x, k), n in term:
            v = (a + x * root[0], q + x * root[1], b + x * root[2])
            inv = (-v[0], -v[1], -v[2] - 1)
            if v < inv:
                v, n, x, k = inv, -n, -x, -k
            fs[v, x, k] += n
        fs = [(v, s, k, n) for (v, s, k), n in fs.items() if n]
        w = sum(n for v, s, k, n in fs if not any(v))
        worst = max(worst, w)
        if w < 0 - order:
            continue
        needed = w + order
        eta0 = -sum(n for v, s, k, n in fs if not any(v) and not s)
        # For h(M e^z)^n, factor H(M)^n / z^{n[at1]}.
        # remaining H Taylor symbols are ratios over the leading value.
        base = Counter()
        for v, s, k, n in fs:
            base[v, 0] += n
        cur = {(0, 0, key(base)): Fr(coeff)}
        for v, s, k, n in fs:
            special = not any(v)
            tx = []
            for r in range(needed + 1):
                # expansion [z^r](1+y1 z+y2 z²+...)^n
                for D in _powers(r, n):
                    inds, coef = D
                    e = r - (n if special else 0)
                    if s:
                        if not k:
                            eta = [(0, Fr(s) ** e)]
                        else:
                            eta = [
                                (l, bin(e, l) * Fr(s) ** (e - l) * Fr(k) ** l)
                                for l in range(max(0, -eta0) + 1)
                            ]
                    elif k:
                        eta = [(r if special else e, Fr(k) ** e)]
                    else:
                        if special:
                            raise ValueError("unregulated singular factor")
                        eta = [(0, 1)] if r == 0 else []
                    for l, c in eta:
                        if c:
                            tx.append(
                                (r, l, key(Counter((v, i) for i in inds)), c * coef)
                            )
            nxt = defaultdict(Fr)
            for (r, l, m), coef in cur.items():
                for h, j, dd, vv in tx:
                    if r + h <= needed and l + j <= -eta0:
                        nxt[r + h, l + j, times(m, dd)] += coef * vv
            cur = {item: z for item, z in nxt.items() if z}
        for (r, l, pol), z in cur.items():
            if l == -eta0 and r - w <= order:
                out[r - w, pol] += z
    return worst, {k: z for k, z in out.items() if z}


@cache
def _powers(r, n):
    if r == 0:
        return [((), 1)]

    def parts(r, a=1):
        if r == 0:
            yield ()
        for i in range(a, r + 1):
            for t in parts(r - i, i):
                yield (i,) + t

    ans = []
    for p in parts(r):
        z = bin(n, len(p))
        counts = Counter(p)
        d = len(p)
        for m in counts.values():
            z *= comb(d, m)
            d -= m
        if z:
            ans.append((p, z))
    return ans


def canon3(vec):
    inv = tuple(-k - (i == len(vec) - 1) for i, k in enumerate(vec))
    return (vec, 1) if vec >= inv else (inv, -1)


def roots2(P):
    out = set()
    for m in P:
        for (v, i), n in m:
            t = v[0]
            if t:
                assert abs(t) == 1, "all framing poles must be represented"
                for pole in (0, -1) if i else ((0,) if n > 0 else (-1,)):
                    out.add(
                        tuple(
                            Fr(-s + (j == len(v) - 2) * pole, t)
                            for j, s in enumerate(v[1:])
                        )
                    )
    return sorted(out)


def spmul(R, S, H):
    ans = Counter()
    for (i, f), z in R.items():
        for (j, g), w in S.items():
            if i + j <= H:
                ans[i + j, times(f, g)] += z * w
    return Counter({k: z for k, z in ans.items() if z})


def splus(*A):
    return linear(*A)


def apower(ar, p, cap):
    base = {(0, EMPTY): 1}
    if p < 0:
        assert ar[0, EMPTY] == 1
        diff = dict(ar)
        del diff[0, EMPTY]
        term = {(0, EMPTY): 1}
        for i in range(1, cap + 1):
            term = spmul(term, diff, cap)
            base = splus((1, base), (bin(p, i), term))
    else:
        for i in range(p):
            base = spmul(base, ar, cap)
    return base


def unikey(m):
    ans = defaultdict(Counter)
    for (v, j), n in m:
        ans[v][j] += n
    return ans


def jet2(P, root, order):
    out = Counter()
    for m, c in P.items():
        fs = []
        ord0 = 0
        base = Counter()
        for v, ii in unikey(m).items():
            s = v[0]
            vc = tuple(l + s * b for l, b in zip(v[1:], root))
            if not s:
                for j, n in ii.items():
                    base[vc, j] += n
                continue
            v0, sg = canon3(vc)
            is0 = not any(v0)
            n0 = ii[0]
            signedord = -is0 * sg
            deg = signedord * n0 - sum(i * n for i, n in ii.items())
            c *= Fr(s) ** deg * Fr(sg) ** (signedord * n0)
            ord0 += deg
            base[v0, 0] += sg * n0
            fs.append((v0, s, sg, signedord, n0, ii))
        if ord0 > order:
            continue
        lim = order - ord0
        cur = {(0, key(base)): Fr(c)}
        for v0, s, sg, l0, n0, ii in fs:
            S = {
                (k, key(Counter((v0, j) for j in p))): z * (sg * s) ** k
                for k in range(lim + 1)
                for p, z in _powers(k, sg)
            }
            n = ii[0] - sum(val for j, val in ii.items() if j)
            cur = spmul(cur, apower(S, n, lim), lim)
            for j, number in ii.items():
                if j:
                    R = {
                        (r, f): c * bin(l0 + r, j)
                        for (r, f), c in S.items()
                        if bin(l0 + r, j)
                    }
                    cur = spmul(cur, apower(R, number, lim), lim)
        for (d, f), c in cur.items():
            if c:
                out[d + ord0, f] += c
    return {k: z for k, z in out.items() if z}


class Weierstrass:
    """Rational arithmetic in two generic elliptic points via Fay addition."""

    def __init__(self, numeric=False):
        if numeric:
            self.d, self.yb, self.yq, self.D, self.L = map(Fr, (2, 5, 11, 7, 3))
            self.K = Fr
        else:
            from ers_rank_three_field import C, F

            self.d, self.yb, self.yq, self.D, self.L = map(F, C.gens())
            self.K = F
        self.E = (self.yq**2 - self.yb**2 - 4 * self.d**3 - self.D * self.d**2) / self.d

    @cache
    def s(self, v, w):
        x, y = self.P(v)
        X, Y = self.P(w)
        if v == w:
            return (12 * x * x + 2 * self.D * x + self.E) / (4 * y)
        assert v != tuple(-i for i in w)
        return (y - Y) / (2 * (x - X))

    @cache
    def P(self, v):
        r, l = map(int, v)
        assert r or l
        if (r, l) == (0, 1):
            return self.K(0), self.yb
        if (r, l) == (1, 0):
            return self.d, self.yq
        if r < 0 or (r == 0 and l < 0):
            x, y = self.P((-r, -l))
            return x, -y
        if r > 1 and not l:
            A, B = (r - 1, 0), (1, 0)
        elif l > 0:
            A, B = (r, l - 1), (0, 1)
        else:
            A, B = (r, l + 1), (0, -1)
        x, y = self.P(A)
        X, Y = self.P(B)
        ss = self.s(A, B)
        z = ss**2 - self.D / 4 - x - X
        return z, -y - 2 * ss * (z - x)

    @cache
    def kr(self, v):
        r, l = map(int, v)
        if (r, l) == (1, 0):
            return self.K(1)
        if (r, l) == (0, 1):
            return -self.yb
        assert r > 0 or l > 0
        if l < 0:
            v2 = (r, l + 1)
            return (
                self.kr(v2)
                * (-self.s(v, (0, 1)) - self.s(v2, (0, 1)))
                / self.kr((0, 1))
            )
        if l > 0:
            A, B = (r, l - 1), (0, 1)
        else:
            A, B = (r - 1, l), (1, 0)
        return self.kr(A) * self.kr(B) / (-self.s(A, B) - self.s(v, (0, 1)))

    @cache
    def _logjet(self, v, n):
        # n-th derivative of log analytic part, n>=1.
        if not any(v):
            if n == 1:
                return self.L
            from math import factorial

            return (
                factorial(n - 2) * self._wpcoef(n - 2)
                - self._xder((0, 1), n - 2)
                - (self.D / 12 if n == 2 else 0)
            )
        if n == 1:
            return self.L + self.s(v, (0, 1))
        return self._xder(v, n - 2) - self._xder((v[0], v[1] + 1), n - 2)

    @cache
    def _xder(self, v, n):
        x, y = self.P(v)
        if n == 0:
            return x
        if n == 1:
            return y
        return (
            6
            * sum(
                comb(n - 2, i) * self._xder(v, i) * self._xder(v, n - 2 - i)
                for i in range(n - 1)
            )
            + self.D * self._xder(v, n - 2)
            + (self.E / 2 if n == 2 else 0)
        )

    @cache
    def _wpcoef(self, n):
        if n < 2 or n % 2:
            return self.K(0)
        if n == 2:
            return (self.D**2 / 12 - self.E) / 20
        if n == 4:
            return (-self.yb**2 + self.D * self.E / 12 - self.D**3 / 216) / 28
        return (
            6
            * sum(self._wpcoef(i) * self._wpcoef(n - 2 - i) for i in range(n - 1))
            / (n * (n - 1) - 12)
        )

    @cache
    def value(self, v, j):
        from math import factorial

        if not j:
            return self.kr(v) if any(v) else self.K(1)
        # value(v,j)/value(v,0) is Taylor jet normalized by leading.
        return (
            sum(
                self._logjet(v, i)
                * (self.value(v, j - i) if j > i else 1)
                / factorial(i - 1)
                for i in range(1, j + 1)
            )
            / j
        )

    def check(self, P):
        ans = self.K(0)
        w = set()
        for f, z in P.items():
            coeff = self.K(z.numerator) / z.denominator
            w.add(
                tuple(
                    sum(
                        (
                            v[0]
                            if j == 0 and k == 0
                            else (2 * v[1] + 1 if j == 0 and k == 1 else 0)
                        )
                        * n
                        for (v, j), n in f
                    )
                    for k in range(2)
                )
            )
            for (v, j), n in f:
                z = self.value(v, j)
                assert n >= 0 or bool(z), "division by zero"
                coeff *= z**n
            ans += coeff
        assert len(w) <= 1, w
        assert not hasattr(ans, "d") or ans.d, "undefined rational function"
        return not ans


def test_two(R, root=(), numerical=False, verbose=False):
    from collections import defaultdict

    O = Weierstrass(numerical)
    pts = roots2(R)
    assert all(
        sum(v[0] * n for (v, j), n in mon if j == 0) == 0 for mon in R
    ), "not elliptic in a"

    def eval(r, o):
        D = defaultdict(dict)
        for (w, f), z in jet2(R, r, o).items():
            D[w][f] = z
        for w, poly in D.items():
            if verbose:
                print("testing", r, w, len(poly), flush=True)
            assert O.check(poly), ("fail", root, r, w, len(poly))

    for r in pts:
        eval(r, -1)
    # evaluate constant at a=1, comparing regularized finite parts
    eval((0, 0), 0)
    return len(pts)


def boundary(m, k):
    def weight(i):
        s = -1 if i < 0 else 1
        return times(*[R(s, d, 0) for d in range(1, abs(i) + 1)])

    res = Counter()
    for j, l in product(range(-k, k + 2), repeat=2):
        hh = lambda i: i * (i - 1) // 2
        k2 = k - hh(j) - hh(l) - max(0, j - m) - max(0, l)
        if k2 < 0:
            continue
        Dm = mon(*[(a, q + s * m, b, 0, kap, n) for (a, q, b, s, kap), n in D(j, l)])
        pref = times(Dm, weight(m - j), weight(-l), negmon(weight(m)))
        for i in range(k2 + 1):
            A = mult(
                pw(pref),
                mult(
                    G(abs(m - j), i, -1 if j > m else 1),
                    G(abs(l), k2 - i, -1 if l > 0 else 1),
                ),
            )
            res = linear((1, res), ((-1) ** ((j + l) % 2), A))
    return res


def certify(k=2, verbose=False, boundaries_only=False):
    A = whole(k)
    assert all(
        sum(v[3] * n for v, n in f) == 0 and sum(v[0] * n for v, n in f) == 0 for f in A
    )
    pts = roots(A)
    print("stable determinant terms", len(A), "potential poles", len(pts), flush=True)
    if not boundaries_only:
        # Check each Laurent coefficient separately, retain the constant
        # at Q to fix the remaining constant elliptic function.
        for xx, order in [(vv, -1) for vv in pts] + [((0, 1, 0), 0)]:
            worst, rr = jet(A, xx, order)
            for power in {j for j, m in rr}:
                P = {m: z for (j, m), z in rr.items() if j == power}
                test_two(P, (xx, power), False, verbose)
                if verbose:
                    print("certified x coefficient", xx, power, len(P), flush=True)
        print("all stable modes passed", flush=True)
    for m in (range(1, k+1) if boundaries_only else [*range(-k, 0), *range(1, k + 1)]):
        U = boundary(m, k)
        worst, rr = jet(U, (0, 0, 0), 0)
        if m > 0:
            # The whole stable expression has already been proved identically
            # zero. At exceptional degrees compare its finite part, after
            # taking the stationary limit first, with the actual finite
            # diagrams. This is a comparison of formal jets before Fay.
            continued = jet(A, (0, m, 0), 0)[1]
            actual = {f: z for (j, f), z in rr.items() if j == 0}
            stable = {f: z for (j, f), z in continued.items() if j == 0}
            assert not linear((1, actual), (-1, stable)), ("boundary mismatch", m)
            print("actual boundary agrees with stable finite part", m,
                  "terms", len(U), "jets", len(actual), flush=True)
            continue
        for power in {j for j, f in rr}:
            P = {f: z for (j, f), z in rr.items() if j == power}
            test_two(P, (m, power), False, verbose)
        print("actual boundary mode", m, "passed; terms", len(U), flush=True)


if __name__ == "__main__":
    from argparse import ArgumentParser

    p = ArgumentParser(description=__doc__)
    p.add_argument("--degree", type=int, default=2, help="positive position winding")
    p.add_argument("--boundaries-only", action="store_true", help="only compare actual positive short rows with the stable finite parts; does not prove the stable identity")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    if args.degree < 1: p.error("degree must be positive")
    certify(args.degree, args.verbose, args.boundaries_only)
