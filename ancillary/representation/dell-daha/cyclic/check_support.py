"""Exact finite checks for the mixed cyclic relation. Run with Python 3 and SymPy.

The graph of an operator A records its target a(y) in Af(y) = f(a(y)).
Consequently the target of AB is b(a(y)). The orbit calculation uses one
homogeneous coinvariant frame. The row matching at a permutation of y
holds for every invertible frame.
"""
from fractions import Fraction
from itertools import permutations, product
from math import prod
from functools import lru_cache

import sympy as sp

M = 8                 # highest position degree for the t derivative
K = 5                 # highest momentum degree for the elliptic check
Q, T = 3, 2           # T is used only in the elliptic check


def triple_derivative():
    """Positive p degrees of d/dt [Theta_p(ts)/Theta_p(s)] at t=1."""
    s = sp.Symbol("s")
    theta = [1 - s] + [sp.Integer(0)] * M
    for n in range(1, M + 1):
        for a in (1, s, 1 / s):
            for m in range(M, n - 1, -1):
                theta[m] = sp.expand(theta[m] - a * theta[m - n])
    deriv = []
    for m in range(M + 1):
        num = s * theta[m].diff(s) - sum(theta[k] * deriv[m-k] for k in range(1, m+1))
        deriv.append(sp.cancel(num / theta[0]).expand())
        if m:
            assert sp.expand(deriv[m] - sum(s**(-d) - s**d for d in sp.divisors(m))) == 0
    return [None] + [f.as_coefficients_dict() for f in deriv[1:]]


def fourier_channels(n, powers, m):
    """Combine the ordered pairs after x_i -> tau_i^- and T_i -> y_i."""
    y, q = sp.symbols(f'y0:{n}'), sp.Symbol("Q")
    s = sp.Symbol('s')
    coeff = {}
    for i, j in permutations(range(n), 2):
        for term, c in powers.items():
            d = int(term.as_powers_dict()[s])
            shift = [0] * n
            shift[i], shift[j] = -d, d
            key = tuple(shift)
            coeff[key] = coeff.get(key, 0) + c * q**(-d) * y[i]
    assert len(coeff) == n * (n-1) * len(sp.divisors(m))
    for shift, value in coeff.items():
        d = max(shift)
        h, ell = shift.index(-d), shift.index(d)
        assert d in sp.divisors(m)
        assert sp.expand(value - (q**d * y[ell] - q**(-d) * y[h])) == 0
    return coeff


def compose(a, b):
    return tuple((a[i][0], a[i][1] + exponent) for i, exponent in b)


def check_graph(n, channels, m):
    """Rotate all potential graphs, checking uniqueness of the selected one."""
    pi = ((n-1, -1),) + tuple((i, 0) for i in range(n-1))
    inv = tuple((i, 0) for i in range(1, n)) + ((0, 1),)
    assert compose(pi, inv) == compose(inv, pi) == tuple((i, 0) for i in range(n))
    graphs = {tuple((i, shift[i]) for i in perm)
              for perm in permutations(range(n)) for shift in channels}
    assert len(graphs) == sp.factorial(n) * len(channels)
    old = ((1, m), (0, -m)) + tuple((i, 0) for i in range(2, n))
    new = ((n-1, -m-1),) + tuple((i, 0) for i in range(1, n-1)) + ((0, m+1),)
    preimages = [g for g in graphs if compose(compose(pi, g), inv) == new]
    assert preimages == [old] and new not in graphs


def coinvariant_frame(n):
    """A t=1 harmonic basis given by derivatives of the Vandermonde."""
    y = sp.symbols(f'y0:{n}')
    delta = prod(y[i] - y[j] for i in range(n) for j in range(i+1, n))
    basis = [delta.diff(*zip(y, alpha)) for alpha in product(*(range(n-i) for i in range(n)))]
    return sp.lambdify(y, basis, modules="math")


def check_orbit(n, m, frame):
    y = (Q**m * 5, 5) + (7, 11)[:n-2]
    u = (y[0] // Q**m, Q**m * y[1]) + y[2:]
    perms = list(permutations(range(n)))
    swap = (1, 0) + tuple(range(2, n))
    V = sp.Matrix([frame(*(u[i] for i in perm)) for perm in perms])
    row = sp.Matrix([frame(*y)]) * V.inv(method="DM")
    assert row == sp.eye(len(perms))[perms.index(swap), :]
    total = (u[1] - u[0]) * row[perms.index(swap)]
    a, b, q = sp.symbols("a b q")
    factor = sp.cancel((b-q**(-m)*a)/(a+b-q**(-m)*a-q**m*b))
    assert sp.cancel(factor + 1/(q**m - 1)) == 0
    assert total*factor.subs(q, Q) == -y[1] != 0


# Truncated omega series over the rationals.
one = (Fraction(1),) + (Fraction(0),) * K


def mul(a, b):
    return tuple(sum(a[i] * b[k-i] for i in range(k+1)) for k in range(K+1))


def times(factors):
    v = one
    for f in factors:
        v = mul(v, f)
    return v


def div(a, b):
    c = []
    for k in range(K+1):
        c.append((a[k] - sum(b[j] * c[k-j] for j in range(1, k+1))) / b[0])
    return tuple(c)


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


@lru_cache(None)
def theta(x, r=0):
    """omega^(r(r-1)/2) Theta_omega(omega^r x), directly from the series."""
    a = [Fraction(0)] * (K+1)
    for j in range(-K-abs(r)-2, K+abs(r)+3):
        d = j*(j-1)//2 + r*j + r*(r-1)//2
        if d <= K:
            a[d] += (-Fraction(x))**j
    return tuple(a)


def R(x):
    return div(mul(theta(T*x), theta(Q*x/T)), mul(theta(x), theta(Q*x)))


def check_elliptic(n):
    y = tuple(map(Fraction, [5, 7, 11, 13][:n]))
    u = y[-1] / y[0]
    A = times(R(z / y[0]) for z in y[1:-1])
    B = times(R(y[0] / z) for z in y[1:-1])

    def variation(v, i):
        others = v[:i] + v[i+1:]
        return sub(times(R(z / v[i]) for z in others), times(R(v[i] / z) for z in others))

    rotated = (y[-1]/Q,) + y[:-1]
    actual = sub(variation(rotated, 1), variation(y, 0))
    expected = sub(mul(A, sub(R(u/Q), R(u))), mul(B, sub(R(u/Q**2), R(u/Q))))
    assert actual == expected and any(actual[1:])

    # Evaluate after multiplying by the local vanishing theta factor.
    # The common monomial in theta(omega^r x) is removed in each factor.
    for r in range(-3, 4):
        v = Fraction(1, Q)
        assert not any(theta(Q*v, r))
        assert all(theta(v/Q**j, r)[0] for j in range(3))
        pole = mul(A, div(mul(theta(T*v, r), theta(Q*v/T, r)), theta(v, r)))
        assert pole[0] != 0


if __name__ == "__main__":
    powers = triple_derivative()
    print(f"Triple product at t=1: derivative verified in p degrees 1..{M}.")
    for rank in (2, 3, 4):
        basis = coinvariant_frame(rank)
        for order in range(1, M+1):
            shifts = fourier_channels(rank, powers[order], order)
            check_graph(rank, shifts, order)
            check_orbit(rank, order, basis)
        check_elliptic(rank)
        print(f"N={rank}: Fourier signs, orbit row and rotated distances 2..{M+1} verified.")
        print(f"     First-p identity graph modulo omega^{K+1} and seven nonzero pole tests verified.")
