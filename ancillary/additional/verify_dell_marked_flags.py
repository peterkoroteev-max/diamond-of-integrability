"""Exact checks for the mixed Wronskian identity and the marked rank-two level.

Run with python3 and SymPy. The general-rank reconstruction is proved in
the TeX note. The finite tests here check its determinant signs and indexing.
"""

from fractions import Fraction

import sympy as sp


def check_mixed_minors():
    count = 0
    for n in range(2, 7):
        twists = list(range(2, n + 2))

        def minor(start, columns):
            # Row exponents start at zero in the frame based at 'start'.
            rows = [
                [
                    twists[a] ** j
                    * ((a + 2) ** (start + j + 1) + (start + j + 1) ** (a + 1))
                    for a in columns
                ]
                for j in range(len(columns))
            ]
            return sp.Matrix(rows).det()

        for b in range(n - 1):
            for r in range(1, n - b):
                a = n - r
                plus = list(range(a, n))
                common = plus[1:]
                mixed = [b] + common
                lhs = (twists[a] * minor(1, plus) * minor(0, mixed)
                       - twists[b] * minor(0, plus) * minor(1, mixed))
                rhs = minor(0, [b] + plus) * minor(1, common)
                assert lhs == rhs
                count += 1
    return count


def check_common_level():
    v, X = sp.symbols("v X")
    t = 2
    xi = [1, sp.Rational(-11, 5)]
    momenta = [3, sp.Rational(1, 3)]
    nodes = [sp.Integer(2), sp.Rational(1, 4)]
    evaluations = [sp.Integer(1), sp.Rational(-5, 11)]
    vandermonde = sp.Matrix([[1, 1], xi])
    pencil = vandermonde - v * sp.diag(1, t) * vandermonde * sp.diag(*momenta)
    assert sp.factor(pencil.det() / vandermonde.det()) == (v - 2) * (4 * v - 1) / 2
    assert all(1 / u == twist for u, twist in zip(evaluations, xi))

    marked = v - 3
    branches = sp.prod((v - b) * (v - t * b) for b in nodes)
    derivative = sp.diff(branches, v)
    p = sp.prod(v - u for u in evaluations)
    target = [
        -marked.subs(v, t*b) * derivative.subs(v, b)
        / (xi[0] * marked.subs(v, b) * derivative.subs(v, t*b))
        for b in nodes
    ]
    assert target == [Fraction(-1, 5), Fraction(25, 22)]
    source = [
        t**2 * g * p.subs(v, b) / p.subs(v, t*b)
        for g, b in zip(target, nodes)
    ]
    assert source == [Fraction(-36, 245), Fraction(775, 154)]

    def interpolation(multipliers):
        return sp.Matrix([
            [b**j * (1 - slope * t**j) for j in range(3)]
            for b, slope in zip(nodes, multipliers)
        ])

    abel = interpolation([g0 / (t**2 * gm) for g0, gm in zip(source, target)])
    assert abel.rank() == 2
    assert abel * sp.Matrix([sp.expand(p).coeff(v, j) for j in range(3)]) == sp.zeros(2, 1)
    rows = interpolation([X * g / t for g in source])
    coeffs = rows.row(0).cross(rows.row(1))
    numerator = sum(c * v**j for j, c in enumerate(coeffs))
    polys = [sp.Poly(numerator.subs(v, u), X) for u in evaluations]
    first = 2790 * X**2 + 3643 * X - 3773
    second = 10 * X**2 + 29 * X - 11
    for poly, expected in zip(polys, [first, second]):
        assert poly.monic() == sp.Poly(expected, X, domain=sp.QQ).monic()
    assert sp.resultant(first, second, X) == -3034859520
    wronskian = xi[1] * first * second.subs(X, X/t) - second * first.subs(X, X/t)
    factors = (X - 1) * (5 * X + 11) * (2790 * X**2 + 15087 * X - 7546)
    assert sp.cancel(wronskian / factors) == -sp.Rational(8, 5)


if __name__ == "__main__":
    identities = check_mixed_minors()
    check_common_level()
    print(f"{identities} mixed-minor identities and the exact marked rank-two comparison passed.")
