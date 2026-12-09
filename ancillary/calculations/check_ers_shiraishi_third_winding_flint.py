"""Certify the full two-particle Laumon eigenfunction equation modulo p**4.
Run with python-flint (tested with 0.9.0) and SymPy installed. The four
variables a, q=Q, b=Q/t and x=Q**m are indeterminates. Finite boundary
polynomials and the rational tail are checked over the integers.
"""

from flint import fmpz_mpoly_ctx
from functools import cache
from math import prod
from check_ers_shiraishi_second_winding import table
from check_ers_shiraishi_third_winding import verify_reduction

verify_reduction()
C = fmpz_mpoly_ctx.get(["a", "q", "b", "x"])
one = C.constant(1)
zero = C.constant(0)


class F:
    # Reduced quotients of integer multivariate polynomials. Cross-cancel before
    # multiplication; in addition only the gcd of the denominators can cancel.
    __slots__ = ("n", "d")

    def __init__(self, n, d=1):
        self.n = C.constant(n) if isinstance(n, int) else n
        self.d = C.constant(d) if isinstance(d, int) else d

    def __add__(self, y):
        if not isinstance(y, F):
            y = F(y)
        if not y.n:
            return self
        if not self.n:
            return y
        N, D = self.n, self.d
        M, E = y.n, y.d
        if D == E:
            R = N + M
            if not R:
                return F(0)
            g = R.gcd(D)
            return F(R // g, D // g)
        g = D.gcd(E)
        d = D // g
        e = E // g
        A = N * e + M * d
        if not A:
            return F(0)
        if g.is_one():
            return F(A, d * E)
        h = A.gcd(g)
        return F(A // h, d * (E // h))

    __radd__ = __add__

    def __neg__(self):
        return F(-self.n, self.d)

    def __sub__(self, y):
        return self + (-y)

    def __rsub__(self, y):
        return -self + y

    def __mul__(self, y):
        if not isinstance(y, F):
            y = F(y)
        if not self.n or not y.n:
            return F(0)
        N, D = self.n, self.d
        M, E = y.n, y.d
        g = N.gcd(E) if not E.is_one() else one
        h = M.gcd(D) if not D.is_one() else one
        return F((N // g) * (M // h), (D // h) * (E // g))

    __rmul__ = __mul__

    def __pow__(self, n):
        if not n:
            return F(1)
        if n < 0:
            return F(self.d ** (-n), self.n ** (-n))
        return F(self.n**n, self.d**n)

    def __truediv__(self, y):
        return self * (y**-1 if isinstance(y, F) else F(1, y))

    def __rtruediv__(self, y):
        return self**-1 * y

    def stats(self):
        return len(self.n), len(self.d)

    def shift(self, j):
        def conv(P):
            T = P.to_dict()
            e = min((key[1] - j * key[3] for key in T), default=0)
            return (
                C.from_dict(
                    {(u, v - j * z - e, w, z): c for (u, v, w, z), c in T.items()}
                ),
                e,
            )

        P, e = conv(self.n)
        Q, f = conv(self.d)
        q = C.gen(1)
        return F(P * q ** max(0, e - f), Q * q ** max(0, f - e))


a, q, b, x = map(F, C.gens())


@cache
def var(i, l, s):
    return a**i * q**l * x**s


@cache
def h(i, l, s, d):
    # Unit, first three logarithmic coefficients and valuation of h(M exp(d v)).
    M = var(i, l, s)
    if i == l == s == 0:
        assert d
        U = (1 + b) / (2 * (b - 1))
        return (
            (b - 1) / d,
            d * U,
            d * d * (F(1, 12) - U**2 / 2),
            d**3 * (U**3 / 3 - U / 12),
            -1,
        )
    U = b * M
    V = M
    return (
        (1 - U) / (1 - V),
        d * (V / (1 - V) - U / (1 - U)),
        d * d * (V / (1 - V) ** 2 - U / (1 - U) ** 2) / 2,
        d**3 * (V * (1 + V) / (1 - V) ** 3 - U * (1 + U) / (1 - U) ** 3) / 6,
        0,
    )


@cache
def raw(m, k, sign):
    # Coefficients of v**(-k), ..., v**(3-k) of the raw finite-rotation sum.
    vals = [F(0) for _ in range(4)]
    for row in table(m, k):
        L = b ** (-2 * k)
        D, E, J = [F(0) for _ in range(3)]
        f = 0
        for i, l, s, d, n in row:
            w, d1, d2, d3, v = h(i * sign, l, s, d)
            L *= w**n
            f += v * n
            D += n * d1
            E += n * d2
            J += n * d3
        assert f >= -k
        for j in range(-k, 4 - k):
            z = j - f
            if z == 0:
                r = 1
            elif z == 1:
                r = D
            elif z == 2:
                r = E + D**2 / 2
            elif z == 3:
                r = J + D * E + D**3 / 6
            else:
                continue
            vals[k + j] += L * r
    return vals


@cache
def G(m, k, s, j):
    if k == 0:
        return F(int(j == 0))
    if m == 0 or j < -k or j > 3 - k:
        return F(0)
    w = raw(m, k, s)[k + j] - raw(0, k, s)[k + j]
    for l in range(1, k):
        for v in range(-l, min(j, 3 - l) + 1):
            w -= raw(0, l, s)[l + v] * G(m, k - l, s, j - v)
    return w


@cache
def regular(m, k, s):
    for l in range(1, k + 1):
        for d in range(-l, 0):
            assert G(m, l, s, d).n.is_zero(), ("stationary pole", m, l, s, d)
    return True


@cache
def rr(v, s):
    Z = q**v
    return (1 - b / Z) / (1 - 1 / Z) * (1 - b * a**s / Z) / (1 - a**s / Z) / b


@cache
def ff(m, k, s=1):
    if k < 0:
        return F(0)
    if m < 0:
        return ff(-m, k + m, -s)
    regular(m, k, s)
    return G(m, k, s, 0) * prod((rr(i, s) for i in range(1, m + 1)), start=F(1))


def aa(j, z):
    return a * (b / q) ** j / z + (q / b) ** j * z


def hh(j):
    return j * (j - 1) // 2


ens = [a + 1]
for k in (1, 2, 3):
    S = F(0)
    for j in range(-2, 4):
        d = k - hh(j)
        if d >= 0:
            S += (-1 if j % 2 else 1) * (
                aa(j, q ** (-j)) * ff(-j, d)
                - sum(
                    (ens[l] * ff(-j, d - l) for l in range(min(d, k - 1) + 1)),
                    start=F(0),
                )
            )
    ens.append(S)
    for m in range(-k, 4):
        if not m:
            continue
        T = F(0)
        for j in range(-2, 4):
            d = k - hh(j)
            if d >= 0:
                T += (-1 if j % 2 else 1) * (
                    aa(j, q ** (m - j)) * ff(m - j, d)
                    - sum((ens[l] * ff(m - j, d - l) for l in range(d + 1)), start=F(0))
                )
        assert T.n.is_zero(), ("boundary", k, m)
    print("verified energy and finite modes at degree", k, flush=True)
regular(None, 3, 1)
gs = [G(None, k, 1, 0) for k in range(4)]
print(
    "verified all negative powers of log(kappa) in the stable normalized wave",
    flush=True,
)


def r(z):
    return (1 - b / z) / (1 - 1 / z) * (1 - b * a / z) / (1 - a / z) / b


S = F(0)
for j in range(-2, 4):
    d = 3 - hh(j)
    rel = (
        prod((r(x * q**i) for i in range(1, 1 - j)), start=F(1))
        if j < 0
        else 1 / prod((r(x / q**i) for i in range(j)), start=F(1))
    )
    S += (
        (-1 if j % 2 else 1)
        * rel
        * (
            aa(j, x / q**j) * gs[d].shift(j)
            - sum((ens[l] * gs[d - l].shift(j) for l in range(d + 1)), start=F(0))
        )
    )
    print("j", j, S.stats(), flush=True)
assert S.n.is_zero()
print("Full generic three-instanton wave verified.", flush=True)
