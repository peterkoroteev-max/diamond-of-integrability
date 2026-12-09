"""Exact higher momentum coefficients of the two-particle DELL equation.

The first argument is the truncation in the momentum elliptic parameter.
The second is the position winding (2 or 3). The fixed-point interval,
normalization and pencil checks are shared with the linear-momentum
driver. For instance, to verify winding two through omega cubed run
python check_dell_mixed_elliptic_coefficients.py 3 2.

For h(v)=Theta(beta v)/Theta(v), the coefficient of omega^n in the
logarithm after removing h at omega=0 is
sum_{d|n} (1-beta^d)(v^d-beta^{-d}v^{-d})/d.
All rotation derivatives in the stationary finite part follow from
this formula. The KS modes below are the full lattice sums through
the chosen momentum degree.
"""

import sys
from functools import cache
from math import factorial
import check_dell_second_mixed_identity as M
from ers_rank_three_field import C, F

W = int(sys.argv[1])
M.limit = int(sys.argv[2])


class S:
    def __init__(self, n):
        if isinstance(n, tuple):
            self.c = n
        else:
            self.c = (n if isinstance(n, F) else F(n),) + tuple(F(0) for i in range(W))

    @classmethod
    def cast(cls, v):
        return v if isinstance(v, S) else cls(v)

    def __add__(self, y):
        y = S.cast(y)
        return S(tuple(u + v for u, v in zip(self.c, y.c)))

    __radd__ = __add__

    def __neg__(self):
        return S(tuple(-u for u in self.c))

    def __sub__(self, y):
        return self + -S.cast(y)

    def __rsub__(self, y):
        return -self + y

    def __mul__(self, y):
        y = S.cast(y)
        return S(
            tuple(
                sum((self.c[j] * y.c[i - j] for j in range(i + 1)), F(0))
                for i in range(W + 1)
            )
        )

    __rmul__ = __mul__

    def __pow__(self, n):
        if n == 0:
            return S(1)
        if n > 0:
            if n == 1:
                return self
            h = self ** (n // 2)
            r = h * h
            return r * self if n % 2 else r
        if not self.c[0]:
            raise ZeroDivisionError
        inv = [1 / self.c[0]]
        for i in range(1, W + 1):
            inv.append(
                -inv[0] * sum((self.c[j] * inv[i - j] for j in range(1, i + 1)), F(0))
            )
        return S(tuple(inv)) ** (-n)

    def __truediv__(self, y):
        return self * S.cast(y) ** -1

    def __rtruediv__(self, y):
        return self**-1 * y

    @property
    def f(self):
        return self.c[0]

    @property
    def d(self):
        return any(map(bool, self.c[1:]))


a, _, Q, t, x = map(S, C.gens())
beta = Q / t
w = S((F(0), F(1)) + tuple(F(0) for i in range(W - 1)))
q0 = S(0)


@cache
def coeff(i, j, s, n):
    U = a**i * Q**j * x**s
    ans = q0
    for ell in range(1, W + 1):
        for d in range(1, ell + 1):
            if ell % d == 0:
                ans += (
                    (w**ell)
                    * (1 - beta**d)
                    * d**n
                    * (U**d - (-1) ** n / (beta * U) ** d)
                    / d
                )
    return ans


def exp(j):
    return sum((j**l / factorial(l) for l in range(W + 1)), S(0))


def hf(Mo):
    unit = (1 - beta * Mo) / (1 - Mo)
    corr = S(0)
    for l in range(1, W + 1):
        for d in range(1, l + 1):
            if l % d == 0:
                corr += w**l * (1 - beta**d) * (Mo**d - 1 / (beta * Mo) ** d) / d
    return unit * exp(corr)


@cache
def factor(i, l, s, v):
    U = a**i * Q**l * x**s
    corr = tuple(coeff(i, l, s, j) * v**j / factorial(j) for j in range(4))
    if (i, l, s) == (0, 0, 0):
        d = (1 + beta) / (2 * (beta - 1))
        return (
            (beta - 1) / v * exp(corr[0]),
            v * d + corr[1],
            v * v * (1 / S(12) - d**2 / 2) + corr[2],
            v**3 * (d**3 / 3 - d / 12) + corr[3],
            -1,
        )
    H = beta * U
    return (
        (1 - H) / (1 - U) * exp(corr[0]),
        v * (U / (1 - U) - H / (1 - H)) + corr[1],
        v * v * (U / (1 - U) ** 2 - H / (1 - H) ** 2) / 2 + corr[2],
        v**3 * (U * (1 + U) / (1 - U) ** 3 - H * (1 + H) / (1 - H) ** 3) / 6 + corr[3],
        0,
    )


def B(j, z):
    v = z * t ** (-j)
    return sum(
        (w ** (i * i) * (v * v / a) ** i for i in range(-W, W + 1) if i * i <= W), q0
    )


def fund(j, z):
    v = z * t**j
    return sum(
        (
            w ** (i * (i - 1)) * v**i * (a / v) ** (1 - i)
            for i in range(-W, W + 2)
            if i * (i - 1) <= W
        ),
        q0,
    )


def sh(y, j):
    def conv(P):
        T = P.to_dict()
        d = min((e[2] - j * e[4] for e in T), default=0)
        return (
            C.from_dict(
                {(u, v, l - j * i - d, b, i): n for (u, v, l, b, i), n in T.items()}
            ),
            d,
        )

    def f(z):
        n, dn = conv(z.n)
        d, dd = conv(z.d)
        return F(n * C.gen(2) ** max(dn - dd, 0), d * C.gen(2) ** max(dd - dn, 0))

    return S(tuple(f(z) for z in y.c))


def check(label, z):
    assert not any(map(bool, z.c)), label
    print(label, "vanishes through momentum degree", W, flush=True)


M.J = S
M.Z = S(0)
M.O = S(1)
M.a = a
M.Q = Q
M.t = t
M.beta = beta
M.h = hf
M.B = B
M.fund = fund
M.e0 = fund(0, S(1)) / B(0, S(1))
M.factor = factor
M.check = check
M.shift = sh
M.x = x
M.run()
