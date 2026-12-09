"""Reduced rational functions in independent framing, shift, coupling and position.
Exact polynomial arithmetic uses python-flint; no symbolic substitutions are
passed off as generic identities.
"""

from flint import fmpz_mpoly_ctx

C = fmpz_mpoly_ctx.get(["a", "b", "q", "beta", "x"])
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

    def __bool__(self):
        return bool(self.n)

    def stats(self):
        return len(self.n), len(self.d)
