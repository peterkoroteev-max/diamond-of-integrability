"""Rational Bloch coefficients in the two rank-one factors.

Set x=Y2/Y1. Check the Hamiltonian before and after crossing, comparing
Taylor coefficients in x or 1/x to the action of the corresponding formal
coproduct. Keep the two independent exchange terms separate since the
monodromy multipliers are scalar in a given Bloch summand. Requires SymPy.
"""
from math import comb
import sympy as sp

x = sp.Symbol('x')
a, b, k = sp.Rational(2, 7), sp.Rational(-1, 9), sp.Rational(3, 8)
power = 3
max_mode = 9
height = 4


def potential(r):
    if r == 0:
        return x/(1-x)**2
    return sum(m*(x**m+x**(-m)) for m in range(1, r+1) if r % m == 0)


def H(A, B, f, r):
    action = k*(k-1)*potential(r)*f
    if r == 0:
        df = x*f.diff(x)
        action += -(A*A+B*B)*f/2+(A-B)*df-x*df.diff(x)
    return sp.cancel(action)


def coefficient_map(expr, sign):
    # Multiply by x^height to remove the finitely many negative powers.
    f = expr if sign == 1 else expr.subs(x, 1/x)
    series = sp.cancel(f*x**height).series(x, 0, max_mode+height+1).removeO().expand()
    return {j: series.coeff(x, j+height) for j in range(-height, max_mode+1)}


def formal_action(A, B, coeff, sign, j, r):
    if r == 0:
        momentum = -((A-sign*j)**2+(B+sign*j)**2)*coeff(j)/2
        interaction = sum(m*coeff(j-m) for m in range(1, j+1))
    else:
        momentum = 0
        interaction = sum(m*(coeff(j-m)+coeff(j+m)) for m in range(1, r+1)
                          if r % m == 0)
    return momentum+k*(k-1)*interaction


def check():
    f = 1/(1-x)**power
    reflected = f.subs(x, 1/x)
    count = 0
    for r in range(height+1):
        act = H(a, b, f, r)
        # T B has two components: an unreflected term and a term that
        # exchanges the exponents and reflects the rational coefficient.
        assert sp.cancel(act.subs(x, 1/x)-H(b, a, reflected, r)) == 0
        for sign, exchange in ((1, False), (-1, False), (-1, True)):
            result = act.subs(x, 1/x) if exchange else act
            A, B = (b, a) if exchange else (a, b)
            output = coefficient_map(result, sign)

            def coeff(j):
                if exchange or sign == 1:
                    return comb(j+power-1, power-1) if j >= 0 else 0
                return (-1)**power*comb(j-1, power-1) if j >= power else 0

            for j, actual in output.items():
                expected = formal_action(A, B, coeff, sign, j, r)
                assert actual == expected, (r, sign, exchange, j, actual, expected)
                count += 1
    print(f"Two Bloch characters, both chambers, pole order {power}: "
          f"{count} exact Laurent coefficients through elliptic order {height}.")


if __name__ == "__main__":
    check()
