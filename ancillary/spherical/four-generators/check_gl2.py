#!/usr/bin/env python3
"""Exact rank-two spherical DAHA checks in the position representation.

Run with Python 3 and SymPy. Use rational functions in Q,t,X1,X2 and,
for the elliptic equations, a symbolic function h. Test each shift of
the crossed product separately. Only the final reduction puts p = 0.
"""
from collections import defaultdict

from sympy import Function, S, cancel, symbols

Q, t, X1, X2 = symbols("Q t X1 X2")
K = (1 + t) * (1 + Q / t)


class Operator:
    """Finite sum of left coefficients times T1^i T2^j, Ti Xi = Q Xi Ti."""

    def __init__(self, terms):
        self.terms = {}
        for shift, coeff in terms.items():
            reduced = cancel(coeff)
            if reduced != 0:
                self.terms[shift] = reduced

    @staticmethod
    def coerce(value):
        return value if isinstance(value, Operator) else Operator({(0, 0): value})

    def __add__(self, other):
        result = defaultdict(lambda: S.Zero, self.terms)
        for shift, coeff in self.coerce(other).terms.items():
            result[shift] += coeff
        return Operator(result)

    __radd__ = __add__

    def __neg__(self):
        return Operator({shift: -c for shift, c in self.terms.items()})

    def __sub__(self, other):
        return self + (-self.coerce(other))

    def __rsub__(self, other):
        return self.coerce(other) - self

    def __mul__(self, other):
        right = self.coerce(other)
        result = defaultdict(lambda: S.Zero)
        for (i, j), left_coeff in self.terms.items():
            translation = {X1: Q**i * X1, X2: Q**j * X2}
            for (k, ell), right_coeff in right.terms.items():
                result[i + k, j + ell] += left_coeff * right_coeff.xreplace(translation)
        return Operator(result)

    def __rmul__(self, other):
        return self.coerce(other) * self

    def __truediv__(self, scalar):
        return self * (S.One / scalar)


def comm(left, right):
    return left * right - right * left


def check(name, lhs, rhs):
    discrepancy = (lhs - rhs).terms
    if discrepancy:
        raise AssertionError(f"{name} failed at shifts {discrepancy}")
    print(f"PASS  {name}")


def presentation(a, c, U, V, R):
    """The five-generator presentation, used also on the inverse axes."""
    check("a U = U a", a * U, U * a)
    check("c V = V c", c * V, V * c)
    check("c U = Q U c", c * U, Q * U * c)
    check("R U = Q U R", R * U, Q * U * R)
    check("V a = Q a V", V * a, Q * a * V)
    check("V R = Q R V", V * R, Q * R * V)
    check("V U = Q^2 U V", V * U, Q**2 * U * V)
    check("c a = a c + (Q-1) R", c * a, a * c + (Q - 1) * R)
    check("R a = Q a R + (1-Q) U c", R * a, Q * a * R + (1 - Q) * U * c)
    check("c R = Q R c + (1-Q) a V", c * R, Q * R * c + (1 - Q) * a * V)
    check("R^2 = Q a R c - Q U c^2 - Q a^2 V + K U V",
          R * R, Q * a * R * c - Q * U * c * c - Q * a * a * V + K * U * V)


def elliptic_mixed_laws(a, c, U, V, ordinary_R):
    """Treat h(z) = Theta_p(t z)/Theta_p(z) as an arbitrary function."""
    h = Function("h")
    h1, h2 = h(X1 / X2), h(X2 / X1)
    G = Operator({(1, 0): h1, (0, 1): h2})
    R = comm(G, a) / (Q - 1)
    F1 = h1 * h(X2 / (Q * X1))
    F2 = h2 * h(X1 / (Q * X2))
    w1, w2 = (X2 - Q * X1) * F1, (X1 - Q * X2) * F2
    rhs_linear = (w1 + w2) * V / t
    rhs_quadratic = (X1 * w1 + X2 * w2) * V / t

    print("\nElliptic Ruijsenaars mixed laws, h arbitrary")
    check("R = sum_i Xi h(Xi/Xj) Ti", R, Operator({(1, 0): X1 * h1, (0, 1): X2 * h2}))
    check("R a - Q a R = (1-Q) U G", R * a - Q * a * R, (1 - Q) * U * G)
    check("G R - Q R G = t^-1 sum_i (Xj-Q Xi) Fi V",
          G * R - Q * R * G, rhs_linear)
    check("R^2 - Q a R G + Q U G^2 = t^-1 sum_i Xi (Xj-Q Xi) Fi V",
          R * R - Q * a * R * G + Q * U * G * G, rhs_quadratic)

    def at_zero(op):
        return Operator({shift: coeff.replace(h, lambda z: (1 - t * z) / (1 - z))
                         for shift, coeff in op.terms.items()})

    print("\np = 0, h(z) = (1-t z)/(1-z)")
    check("G reduces to c", at_zero(G), c)
    check("R reduces to the ordinary mixed generator", at_zero(R), ordinary_R)
    check("t^-1 sum_i (Xj-Q Xi) Fi V = (1-Q) a V",
          at_zero(rhs_linear), (1 - Q) * a * V)
    check("t^-1 sum_i Xi (Xj-Q Xi) Fi V = (K U - Q a^2) V",
          at_zero(rhs_quadratic), (K * U - Q * a * a) * V)


def main():
    one = Operator.coerce(1)
    a = Operator.coerce(X1 + X2)
    b = Operator.coerce(1 / X1 + 1 / X2)
    U = Operator.coerce(X1 * X2)
    Ui = Operator.coerce(1 / (X1 * X2))
    f1 = (t * X1 - X2) / (X1 - X2)
    f2 = (t * X2 - X1) / (X2 - X1)
    c = Operator({(1, 0): f1, (0, 1): f2})
    d = Operator({(-1, 0): f2 / t, (0, -1): f1 / t})
    V = Operator({(1, 1): t})
    Vi = Operator({(-1, -1): 1 / t})
    R = comm(c, a) / (Q - 1)
    S_mixed = comm(d, a) / (1 / Q - 1)
    T_mixed = comm(c, b) / (1 / Q - 1)
    Rminus = comm(d, b) / (Q - 1)

    print("GL(2) spherical DAHA, exact position shifts, K = (1+t)(1+Q/t)")
    check("U U^-1 = 1", U * Ui, one)
    check("U^-1 U = 1", Ui * U, one)
    check("V V^-1 = 1", V * Vi, one)
    check("V^-1 V = 1", Vi * V, one)
    check("b U = a", b * U, a)
    check("d V = c", d * V, c)
    check("R = sum_i Xi fi Ti", R, Operator({(1, 0): X1 * f1, (0, 1): X2 * f2}))
    print("\nPositive axes")
    presentation(a, c, U, V, R)
    print("\nInverse axes with (a,c,U,V,R) replaced by (b,d,U^-1,V^-1,Rminus)")
    presentation(b, d, Ui, Vi, Rminus)

    print("\nRecovery of both determinants and their inverses from a,b,c,d")
    h = 1 - 1 / Q
    check("K U = (Q+1) a^2 - [R,S]/(1-1/Q)",
          K * U, (Q + 1) * a * a - comm(R, S_mixed) / h)
    check("K V = (Q+1) c^2 - [T,R]/(1-1/Q)",
          K * V, (Q + 1) * c * c - comm(T_mixed, R) / h)
    check("K U^-1 = (Q+1) b^2 - [Rminus,T]/(1-1/Q)",
          K * Ui, (Q + 1) * b * b - comm(Rminus, T_mixed) / h)
    check("K V^-1 = (Q+1) d^2 - [S,Rminus]/(1-1/Q)",
          K * Vi, (Q + 1) * d * d - comm(S_mixed, Rminus) / h)
    elliptic_mixed_laws(a, c, U, V, R)
    print("\nAll identities hold coefficientwise in the crossed product.")


if __name__ == "__main__":
    main()
