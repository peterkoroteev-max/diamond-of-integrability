"""Exact tests for the DELL cyclic relations. Run with Python 3 and SymPy.

The first check constructs theta products from the bilateral sums. The second
uses a two-point triangular model of a translated spectral orbit. It retains
all N! orders at each point and tests residues before Hecke normal ordering.
"""
from itertools import combinations, permutations

import sympy as sp


P_MAX, OMEGA_MAX = 3, 5


def elementary(x, r):
    return sum(sp.prod(c) for c in combinations(x, r))


def add_product(a, b):
    """Truncated convolution in p, omega, and the Laurent variable z."""
    out = {}
    for (i, j, k), f in a.items():
        for (l, m, n), g in b.items():
            if i + l <= P_MAX and j + m <= OMEGA_MAX:
                power = (i + l, j + m, k + n)
                out[power] = out.get(power, 0) + f * g
    return {power: c for power, c in out.items() if c}


def check_log(y):
    # Roots y_i(1+d_i p), including negative theta powers. The z-independent
    # normalization of the current drops out of z d/dz log.
    n = len(y)
    current = {(0, 0, 0): sp.S.One}
    expected = current
    for d, a in enumerate(y, 1):
        theta = {}
        for j in range(-OMEGA_MAX, OMEGA_MAX + 2):
            w = j * (j - 1) // 2
            if w <= OMEGA_MAX:
                for i in range(P_MAX + 1):
                    theta[i, w, j] = (-a) ** j * sp.binomial(j, i) * d**i
        current = add_product(current, theta)
        expected = add_product(expected, {(0, 0, 0): 1, (0, 0, 1): -a,
                                          (1, 0, 1): -a * d})
    assert current[0, 0, 0] == 1
    # Divide z H' by H. The z support at omega^w is bounded below by -w,
    # so computing up to n+OMEGA_MAX-w suffices for every requested term.
    deriv = {}
    other = [(ijk, v) for ijk, v in current.items() if ijk != (0, 0, 0)]
    for w in range(OMEGA_MAX + 1):
        for i in range(P_MAX + 1):
            for j in range(-w, n + OMEGA_MAX - w + 1):
                v = j * current.get((i, w, j), 0)
                for (a, b, c), f in other:
                    g = deriv.get((i - a, w - b, j - c))
                    if g is not None:
                        v -= f * g
                if v:
                    deriv[i, w, j] = v
    # Exponentiate the positive logarithm after multiplication of its
    # d-th coefficient by 1-omega^d. Compare every bidegree separately.
    coeff = {(0, 0, 0): sp.S.One}
    for j in range(1, n + 1):
        for i in range(P_MAX + 1):
            for w in range(OMEGA_MAX + 1):
                v = sp.S.Zero
                for (a, b, c), f in coeff.items():
                    d = j - c
                    if d > 0:
                        v += f * (deriv.get((i - a, w - b, d), 0)
                                  - deriv.get((i - a, w - b - d, d), 0))
                if v:
                    coeff[i, w, j] = v / j
    assert coeff == expected
    print(f"N={n}  theta logarithm OK through p^{P_MAX}, omega^{OMEGA_MAX}")


def frame(y, t):
    def row(x):
        if len(x) == 2:
            return [1, x[0] - t * x[1]]
        a, b, c = x
        s = 1 + t + t*t
        u, v = elementary(x, 1)/s, elementary(x, 2)/s
        return [1, a - t*t*u, b - t*u, b*c - v, a*c - t*v,
                (a - t*b)*(a - t*c)*(b - t*c)]
    return sp.Matrix([row(x) for x in permutations(y)])


def check_residues(y):
    n = len(y)
    q, t = sp.Integer(3), sp.Integer(2)
    z, h = sp.symbols('z h')  # h is a formal shift amplitude
    u = (y[0]/q, y[1]*q, *y[2:])
    assert len(set(y) & set(u)) == n - 2

    def lift(f, x):
        v = (x[0]/q, x[1]*q, *x[2:])
        a, b = f(x), f(v)
        return sp.Matrix([[a, h*(a - b)], [0, b]])

    def residue(matrix, parameter):
        return matrix.inv().applyfunc(lambda f: sp.cancel(parameter*f).subs(z, 0))

    # Each denominator has its own coordinate pole. Slice transversely to
    # it. Translated factors are either units or keep the same pole.
    root, elem = sp.eye(2), sp.eye(2)
    for i in range(n):
        x = tuple(a + (z if i == j else 0) for j, a in enumerate(y))
        root *= residue(lift(lambda v: sp.prod(y[i] - b for b in v), x), z)
        r = i + 1
        alpha = lambda v: elementary(v, r) - elementary(y, r)
        assert (alpha(u) == 0) == (r == n)
        elem *= residue(lift(alpha, x), alpha(x))
    delta = sp.prod(a - b for a, b in combinations(y, 2))
    factor = (-1)**(n*(n+1)//2) * delta**2
    expected = sp.Matrix([[1, h], [0, 0]])
    assert (factor*root - expected).applyfunc(sp.cancel).is_zero_matrix
    assert (elem - expected).applyfunc(sp.cancel).is_zero_matrix

    # Pass from the symmetric two-point model to ordered columns. Compute
    # the inverse frame maps separately at the two ends of the shift.
    v, w = frame(y, t), frame(u, t)
    vi, wi = v.inv(), w.inv()
    m = v.rows
    zero = sp.zeros(m)
    kernel = sp.Matrix.hstack(root[0, 0]*v*vi, root[0, 1]*v*wi)*factor
    assert kernel[:, :m] == sp.eye(m) and kernel[:, m:] != zero
    for j in range(n):
        a = sp.diag(*(x[j] for x in permutations(y)))
        b = sp.diag(*(x[j] for x in permutations(u)))
        ma, mb = vi*a*v, wi*b*w
        middle = sp.BlockMatrix([[ma, h*(ma-mb)], [zero, mb]]).as_explicit()
        letter = sp.diag(v, w)*middle*sp.diag(vi, wi)
        assert (kernel*letter - a*kernel).applyfunc(sp.expand).is_zero_matrix
    print(f"N={n}  both residue normalizations OK, {2*m} ordered points,"
          f" {n} eigenrow identities, nonzero shift retained")


if __name__ == '__main__':
    for rank in (2, 3):
        labels = tuple(map(sp.Integer, (5, 11, 17)[:rank]))
        check_log(labels)
        check_residues(labels)
