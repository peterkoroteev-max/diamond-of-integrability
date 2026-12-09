"""First position winding of the normalized two-color elliptic Laumon sum.

Check the constant and linear momentum-elliptic coefficients simultaneously
for every chamber mode as rational identities in independent Q,t,a,x.
Needs python-flint (uses the existing reduced rational-function module).
"""

from ers_rank_three_field import C, F


class J:
    __slots__ = ("f", "d")

    def __init__(self, f, d=0):
        self.f = f if isinstance(f, F) else F(f)
        self.d = d if isinstance(d, F) else F(d)

    @staticmethod
    def cast(v):
        return v if isinstance(v, J) else J(v)

    def __add__(self, y):
        y = J.cast(y)
        return J(self.f + y.f, self.d + y.d)

    __radd__ = __add__

    def __neg__(self):
        return J(-self.f, -self.d)

    def __sub__(self, y):
        return self + (-J.cast(y))

    def __rsub__(self, y):
        return -self + y

    def __mul__(self, y):
        y = J.cast(y)
        return J(self.f * y.f, self.f * y.d + self.d * y.f)

    __rmul__ = __mul__

    def __pow__(self, k):
        if not k:
            return J(1)
        if k < 0 and not self.f:
            raise ZeroDivisionError
        return J(self.f**k, k * self.f ** (k - 1) * self.d)

    def __truediv__(self, y):
        return self * (J.cast(y) ** -1)

    def __rtruediv__(self, y):
        return self**-1 * y


a, _, Q, t, x = map(J, C.gens())
w = J(0, 1)
beta = Q / t


def h(v):
    return (1 - beta * v) / (1 - v) * (1 + w * (1 - beta) * (v - 1 / (beta * v)))


def d(v):
    return (1 - beta) * v / ((1 - v) * (1 - beta * v)) + w * (1 - beta) * (
        v + 1 / (beta * v)
    )


L = (1 - beta) * (1 + w * (1 - beta) * (1 - 1 / beta))


def R(x):
    return h(1 / x) * h(a / x) / beta


def g(x):
    return (
        h(1 / Q)
        / beta**2
        * (
            h(a) * h(1 / (Q * x)) * h(x / a)
            + h(a / (Q * x)) * h(x) * h(1 / a)
            - h(1 / Q) * h(1 / a) * h(a)
            + L * h(a) * h(1 / (a * Q)) * (d(a / x) - d(a))
            + L * h(a / Q) * h(1 / a) * (d(1 / x) - d(a / Q))
        )
    )


def B(j, x):
    z = x * t ** (-j)
    return 1 + w * (z**2 / a + a / z**2)


e0 = (1 + a) / B(0, J(1))


def K(j, x):
    z = x * t ** (-j)
    return z + a / z - e0 * B(j, x)


bm = h(1 / Q) * h(1 / (a * Q)) / beta
e1 = -(K(-1, 1 / Q) * bm + K(1, Q) * R(Q)) / B(0, J(1))


def check(label, expr):
    assert not expr.f, (label, "w^0", expr.f.stats())
    assert not expr.d, (label, "w^1", expr.d.stats())
    print(label, "vanishes through momentum degree one", flush=True)


if __name__ == "__main__":
    check("zero winding all modes", K(0, x) * R(x) - K(-1, x / Q))
    check("winding one bottom mode", K(0, 1 / Q) * bm - K(1, J(1)))
    check(
        "winding one first positive mode",
        K(0, Q) * R(Q) * g(Q)
        - K(1, Q**2) * R(Q**2) * R(Q)
        - e1 * (B(0, Q) * R(Q) - B(-1, J(1))),
    )
    check(
        "winding one unrestricted mode",
        K(0, x) * (g(x) - g(x / Q))
        - K(1, Q * x) * R(Q * x)
        + K(-2, x / Q**2) / (R(x) * R(x / Q))
        - e1 * (B(0, x) - B(-1, x / Q) / R(x)),
    )
